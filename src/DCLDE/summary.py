"""DCLDE 2027 (killer whales): per-deployment summary for choosing the first subset.

Mohammed asked for a summary of locations, dates, hydrophones, annotation counts and class
distribution before any audio is downloaded. Two inputs:
  * Annotations.csv: the collated annotation table from the NOAA/NCEI bucket (config.DCLDE_ANNOTATIONS)
  * src/DCLDE/deployments.csv: made by hand from the paper (Palmer et al. 2025: Table 1 and the
    provider sections) and the bucket listing of 2026-11-20. Where the paper contradicts itself,
    the provider text is used and the conflict is written in the notes column.

Outputs (outputs/dclde/): deployment_summary.csv and .md, kw_hour_overlap.csv

Run: .venv\\Scripts\\python -m src.DCLDE.summary
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

from src import config

CLASSES = ["KW", "HW", "UndBio", "AB"]
DEPLOYMENTS_CSV = Path(__file__).with_name("deployments.csv")


def load_annotations(path=config.DCLDE_ANNOTATIONS) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False).drop(columns=["Unnamed: 0"], errors="ignore")
    df["UTC"] = pd.to_datetime(df["UTC"], format="mixed")
    df["duration_s"] = df["FileEndSec"] - df["FileBeginSec"]
    # ONC included no uncertain killer whale calls (paper) but left KW_certain empty
    onc_kw = (df.Provider == "ONC") & (df.ClassSpecies == "KW") & df.KW_certain.isna()
    df.loc[onc_kw, "KW_certain"] = 1.0
    return df


def load_deployments(path=DEPLOYMENTS_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"depth_m": str})


def summarise(ann: pd.DataFrame, dep: pd.DataFrame) -> pd.DataFrame:
    """One row per deployment: hand-made metadata + what the annotation table says."""
    g = ann.groupby("Dataset")
    kw = ann[ann.ClassSpecies == "KW"]
    eco = pd.crosstab(kw.Dataset, kw.Ecotype)
    stats = pd.DataFrame({
        "first": g.UTC.min().dt.strftime("%Y-%m-%d"),
        "last": g.UTC.max().dt.strftime("%Y-%m-%d"),
        "files": g.Soundfile.nunique(),
        "annotations": g.size(),
    }).join(pd.crosstab(ann.Dataset, ann.ClassSpecies).reindex(columns=CLASSES, fill_value=0))
    stats["KW_uncertain"] = (kw.KW_certain == 0).groupby(kw.Dataset).sum().reindex(stats.index, fill_value=0)
    stats["ecotypes"] = eco.apply(
        lambda r: ", ".join(f"{k} {v}" for k, v in r[r > 0].sort_values(ascending=False).items()), axis=1
    ).reindex(stats.index).fillna("")
    stats["annotation_level"] = g.AnnotationLevel.agg(lambda s: "/".join(sorted(s.unique())))
    mismatch = sorted(set(stats.index) ^ set(dep.dataset))
    if mismatch:
        raise ValueError(f"deployment table and annotations disagree on: {mismatch}")
    return dep.merge(stats, left_on="dataset", right_index=True, how="left")  # keeps the provider order


def kw_hour_overlap(ann: pd.DataFrame) -> pd.DataFrame:
    """Deployment pairs with killer whale calls in the same UTC hour: possibly the same encounter
    on two hydrophones, so those two deployments are not independent."""
    kw = ann[ann.ClassSpecies == "KW"]
    hours = kw.groupby("Dataset").UTC.apply(lambda s: set(s.dt.floor("h")))
    rows = []
    for a, b in combinations(sorted(hours.index), 2):
        shared = hours[a] & hours[b]
        if shared:
            rows.append({"deployment_a": a, "deployment_b": b, "shared_kw_hours": len(shared),
                         "first": min(shared).strftime("%Y-%m-%d"), "last": max(shared).strftime("%Y-%m-%d")})
    cols = ["deployment_a", "deployment_b", "shared_kw_hours", "first", "last"]
    return pd.DataFrame(rows, columns=cols).sort_values("shared_kw_hours", ascending=False, ignore_index=True)


MD_COLUMNS = {"provider": "Provider", "dataset": "Deployment", "dates": "Annotated", "fs_khz": "Fs (kHz)",
              "recorder": "Recorder", "depth_m": "Depth (m)", "KW": "KW", "HW": "Humpback",
              "UndBio": "Other bio", "AB": "Abiotic", "kw_labels": "KW labels", "ecotypes": "Ecotypes",
              "audio_gb": "Audio (GB)"}


def _fmt(v) -> str:
    if pd.isna(v):
        return ""
    return f"{v:g}" if isinstance(v, float) else str(v)


def to_markdown(s: pd.DataFrame) -> str:
    t = s.assign(dates=s["first"].str[:7] + " to " + s["last"].str[:7])
    lines = ["| " + " | ".join(MD_COLUMNS.values()) + " |", "|" + " --- |" * len(MD_COLUMNS)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in MD_COLUMNS) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    config.DCLDE_OUT.mkdir(parents=True, exist_ok=True)
    ann = load_annotations()
    summary = summarise(ann, load_deployments())
    summary.to_csv(config.DCLDE_OUT / "deployment_summary.csv", index=False)
    (config.DCLDE_OUT / "deployment_summary.md").write_text(to_markdown(summary), encoding="utf-8")
    overlap = kw_hour_overlap(ann)
    overlap.to_csv(config.DCLDE_OUT / "kw_hour_overlap.csv", index=False)
    print(f"{len(ann):,} annotations, {ann.Soundfile.nunique():,} files, {len(summary)} deployments")
    print(summary[["provider", "dataset", "first", "last", "files", *CLASSES, "KW_uncertain", "ecotypes"]].to_string(index=False))
    print("\nDeployment pairs with killer whale calls in the same UTC hour:")
    print(overlap.to_string(index=False))
