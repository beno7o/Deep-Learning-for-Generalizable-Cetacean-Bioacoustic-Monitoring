"""Session-level split for Watkins (Mohammed's task 3: are the recording IDs independent sessions?).

A Watkins filename is YYTTTCCC.wav: YY = year (it matches the raw/<species>/<year>/ folder for
every clip), TTT = tape number, CCC = cut. The grouped split treats every tape (YYTTT) as an
independent recording. But neighbouring tapes of the same year often hold the same species, so
they were probably recorded on the same expedition. Here tapes of the same year whose numbers
differ by at most 2 and that share a species are joined into one session (chains allowed), and
the grouped split is rebuilt so that no session crosses train / val / test.

Watkins has no session field, so "same year, nearby tape, same species" is a proxy for
"same encounter or expedition". The strictest variant (one session per species and year) is
counted too, but not used for a split.

Usage: python -m src.preprocess.sessions            (builds the split)
       python -m src.preprocess.sessions compare    (after the runs: recording vs session split)
"""
import sys

import numpy as np
import pandas as pd

from src import config
from src.preprocess.split import check, split_by_recording, write

MAX_TAPE_GAP = 2  # tapes YYTTT and YYTTT+2 holding the same species count as one session
CHECK_CSV = config.EVAL_DIR / "session_check.csv"
COMPARE_CSV = config.EVAL_DIR / "session_vs_recording.csv"
SEEDS = (42, 43, 44)
RUNS = {  # model -> (runs on the recording split, runs on the session split)
    "EfficientNet_05 (3 seeds)": ([f"EfficientNet_05_s{s}" for s in SEEDS],
                                  [f"EfficientNet_05_session_s{s}" for s in SEEDS]),
    "Perch 2.0 + LR (first 5 s)": (["Perch2_LR_first_grouped"], ["Perch2_LR_first_session"]),
    "Perch 2.0 + LR (whole clip)": (["Perch2_LR_mean_grouped"], ["Perch2_LR_mean_session"]),
}


def add_sessions(df: pd.DataFrame, max_gap: int = MAX_TAPE_GAP) -> pd.DataFrame:
    """Adds 'session' = first-last tape of each chain of nearby tapes that share a species."""
    rec = df.recording.astype(str)
    assert (rec.str.len() == 5).all() and rec.str.isdigit().all(), "recording must be YYTTT"
    assert (df.year.astype(int).astype(str).str[2:] == rec.str[:2]).all(), "year folder != filename"
    species = df.assign(recording=rec).groupby("recording").category.agg(set)
    tapes = sorted(species.index)  # by year, then tape number

    parent = {t: t for t in tapes}

    def root(t):
        while parent[t] != t:
            t = parent[t]
        return t

    for i, a in enumerate(tapes):
        for b in tapes[i + 1:]:
            if b[:2] != a[:2] or int(b[2:]) - int(a[2:]) > max_gap:
                break
            if species[a] & species[b]:
                ra, rb = root(a), root(b)
                parent[max(ra, rb)] = min(ra, rb)

    roots = pd.Series({t: root(t) for t in tapes})
    span = roots.index.to_series().groupby(roots.values).agg(["min", "max"])
    name = {r: (lo if lo == hi else f"{lo}-{hi}") for r, lo, hi in zip(span.index, span["min"], span["max"])}
    return df.assign(recording=rec, session=rec.map(roots).map(name))


def per_species(df: pd.DataFrame, parts_rec, parts_ses) -> pd.DataFrame:
    out = df.groupby("category").agg(clips=("filename", "size"), tapes=("recording", "nunique"),
                                     sessions=("session", "nunique"), years=("year", "nunique"))
    out["in_grouped_split"] = out.index.isin(parts_rec[0].category.unique())
    out["in_session_split"] = out.index.isin(parts_ses[0].category.unique())
    return out


def make_session_split():
    df = add_sessions(pd.read_csv(config.ANNOT_DIR / "audio_annotations.csv", dtype={"recording": str}))
    parts, dropped = split_by_recording(df, group="session")
    check(parts, grouped=True, group="session")
    write(parts, config.SESSION_SPLIT_DIR, group="session")
    dropped.rename("sessions").to_csv(config.SESSION_SPLIT_DIR / "species_left_out.csv")

    grouped = tuple(pd.read_csv(config.GROUPED_SPLIT_DIR / f"{n}.csv") for n in ["train", "val", "test"])
    table = per_species(df, grouped, parts)
    table.to_csv(CHECK_CSV)

    tape_sessions = df.groupby("recording").session.first()
    joined = tape_sessions.map(tape_sessions.value_counts()) > 1
    n = sum(len(p) for p in parts)
    print(f"tapes {df.recording.nunique()} -> sessions {df.session.nunique()} "
          f"({joined.sum()} tapes share a session with a neighbouring tape)")
    print(f"species with >= {config.MIN_RECORDINGS_GROUPED}: tapes {(table.tapes >= 3).sum()}, "
          f"sessions {(table.sessions >= 3).sum()}, years {(table.years >= 3).sum()}")
    print("killer whale:", table.loc[table.index.str.contains("Killer")].to_dict("index"))
    print(f"session split: {parts[0].category.nunique()} species, clips", [len(p) for p in parts],
          "shares", [round(len(p) / n, 3) for p in parts])
    print("in the grouped split but not in the session split:",
          table.index[table.in_grouped_split & ~table.in_session_split].tolist())
    return df, parts, table


def _macro_f1(run: str, species=None) -> float:
    """Test macro-F1 of a run, optionally only over the given species (from its saved report)."""
    path = config.EVAL_DIR / f"classification_report_{run}.csv"
    if not path.exists():
        return np.nan
    rep = pd.read_csv(path, index_col=0).drop(index=["accuracy", "macro avg", "weighted avg"])
    f1 = rep["f1-score"]
    return float(f1.mean() if species is None else f1.reindex(species).mean())


def compare() -> pd.DataFrame:
    """Macro-F1: recording split (34 species), the same runs on the 26 session-split species only,
    and the session split. The recording-split models still chose among 34 species, so their
    26-species score is only an approximate same-species comparison."""
    species = pd.read_csv(config.SESSION_SPLIT_DIR / "train.csv").category.unique()
    rows = [{"model": model,
             "recording_split_34": np.mean([_macro_f1(r) for r in rec]),
             "recording_split_same_26": np.mean([_macro_f1(r, species) for r in rec]),
             "session_split_26": np.mean([_macro_f1(r) for r in ses])}
            for model, (rec, ses) in RUNS.items()]
    out = pd.DataFrame(rows).round(3)
    out.to_csv(COMPARE_CSV, index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    compare() if sys.argv[1:] == ["compare"] else make_session_split()
