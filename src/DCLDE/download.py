"""Download the audio of the chosen DCLDE subset from the public NOAA bucket (Phase 2, step 7).

Which files:
* Lime Kiln, Cape Elizabeth, Strait of Georgia and Tekteksen: every file with a kept annotation.
* Barkley Canyon: every file with a killer whale or other-biological (dolphin) annotation, plus 100
  random humpback-only files (seed 42). Barkley has 792 humpback-only files (46 GB) with about one
  humpback call each, far more than the per-deployment balance rule can use.
The list is saved to outputs/dclde/subset_files.csv; a later run for other deployments adds to it.

Every file is checked against the bucket's MD5 before it gets its final name, and files that are
already there are skipped, so the download can be stopped and restarted.

Run: .venv\\Scripts\\python -m src.DCLDE.download
"""
import base64
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from src import config
from src.DCLDE.rules import PROPOSED_SUBSET, apply_rules
from src.DCLDE.summary import load_annotations, load_deployments

BUCKET, ROOT = config.DCLDE_BUCKET.split("/", 1)
HW_ONLY_BARKLEY = 100
MANIFEST = config.DCLDE_OUT / "subset_files.csv"
WORKERS = 6
CHUNK = 1 << 20


def list_folder(prefix: str) -> pd.DataFrame:
    """Objects under a bucket prefix: name, size, md5Hash (public JSON API, no account needed)."""
    rows, token = [], None
    while True:
        q = {"prefix": prefix, "fields": "items(name,size,md5Hash),nextPageToken", "maxResults": 1000}
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        rows += page.get("items", [])
        token = page.get("nextPageToken")
        if not token:
            return pd.DataFrame(rows).rename(columns={"name": "object"})


def choose_files(subset=PROPOSED_SUBSET, seed: int = config.SEED) -> pd.DataFrame:
    dep = load_deployments().set_index("dataset")
    a = apply_rules(load_annotations())
    parts = []
    for d in subset:
        objs = list_folder(f"{ROOT}/{dep.loc[d, 'bucket_folder']}/")
        objs["file"] = objs.object.str.rsplit("/", n=1).str[-1]
        kept = a[(a.Dataset == d) & a.label.notna()]
        classes = kept.groupby("Soundfile").label.agg(lambda s: "+".join(sorted(set(s))))
        objs = objs[objs.file.isin(classes.index)].assign(dataset=d, classes=lambda o: o.file.map(classes))
        objs["priority"] = 1 - objs.classes.str.contains("KW").astype(int)  # killer whale files first
        if d == "BarkleyCanyon":
            hw_only = objs[objs.classes == "HW"]
            sample = hw_only.sample(n=min(HW_ONLY_BARKLEY, len(hw_only)), random_state=seed)
            objs = pd.concat([objs[objs.classes != "HW"], sample.assign(priority=2)])
        parts.append(objs)
    m = pd.concat(parts, ignore_index=True)
    m["size"] = m["size"].astype(int)
    m["dataset_gb"] = m.groupby("dataset")["size"].transform("sum") / 1e9
    m = m.sort_values(["dataset_gb", "priority", "file"])  # small deployments first
    return m[["dataset", "file", "classes", "priority", "size", "md5Hash", "object"]].reset_index(drop=True)


def _fetch(row, dest_dir) -> str:
    dest = dest_dir / row.dataset / row.file
    if dest.exists() and dest.stat().st_size == row.size:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    url = f"https://storage.googleapis.com/{BUCKET}/" + urllib.parse.quote(row.object)
    err = None
    for attempt in range(3):
        try:
            md5 = hashlib.md5()
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
                while chunk := r.read(CHUNK):
                    fh.write(chunk)
                    md5.update(chunk)
            if base64.b64encode(md5.digest()).decode() != row.md5Hash:
                raise OSError("MD5 mismatch")
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # network hiccup or bad file: retry
            err = e
            time.sleep(10 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    return f"FAILED ({err})"


def download(m: pd.DataFrame, dest_dir=config.DCLDE_AUDIO_DIR, workers: int = WORKERS) -> list:
    total, done, failed, t0 = m["size"].sum(), 0, [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(_fetch, row, dest_dir): row for row in m.itertuples()}
        for i, f in enumerate(as_completed(futures), 1):
            row, status = futures[f], f.result()
            if status.startswith("FAILED"):
                failed.append(f"{row.dataset}/{row.file}")
            else:
                done += row.size
            rate = done / max(time.time() - t0, 1) / 1e6
            print(f"[{i}/{len(m)}] {row.dataset}/{row.file} {status} | {done / 1e9:.1f} of {total / 1e9:.1f} GB "
                  f"| {rate:.0f} MB/s", flush=True)
    print(f"done in {(time.time() - t0) / 60:.0f} min; failed: {failed or 'none'}", flush=True)
    return failed


if __name__ == "__main__":
    subset = sys.argv[1:] or PROPOSED_SUBSET
    new = choose_files(subset)
    if MANIFEST.exists():  # keep the files of earlier downloads
        old = pd.read_csv(MANIFEST)
        new = pd.concat([old[~old.dataset.isin(subset)], new], ignore_index=True)
    new.to_csv(MANIFEST, index=False)
    new = new[new.dataset.isin(subset)]
    print(new.groupby("dataset").agg(files=("file", "size"), gb=("size", lambda s: round(s.sum() / 1e9, 2))))
    download(new)
