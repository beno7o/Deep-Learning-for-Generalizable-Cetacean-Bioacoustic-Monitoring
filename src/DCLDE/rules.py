"""Task, label and split rules for the first DCLDE experiment (killer whale vs everything else).

The README section "DCLDE 2027: task, labels and splits" explains the rules; this module applies them to
Annotations.csv, so the numbers in the README and the later window cutting use exactly the same rules.

Run: .venv\\Scripts\\python -m src.DCLDE.rules
"""
import pandas as pd

from src import config
from src.DCLDE.summary import load_annotations, load_deployments

PROPOSED_SUBSET = ["BarkleyCanyon", "LimeKiln", "Cpe_Elz"]  # our proposal; Mohammed picks the subset
# added 2026-12-06 for more held-out tests: small, and their killer whale calls are fully annotated
ADDED = ["StraitofGeorgia", "Tekteksen"]
SUBSET = PROPOSED_SUBSET + ADDED
SAMPLE_RATE = 32_000   # both models get the same 5 s windows at 32 kHz (Perch 2.0's native input)
WINDOW_S = 5.0
NEGATIVE_CLASSES = ["HW", "UndBio", "AB"]  # annotated "other events"
LABELS = ["KW", *NEGATIVE_CLASSES]
# Deployments with killer whale calls in the same hours may hold the same encounters: one group in
# every split (outputs/dclde/kw_hour_overlap.csv)
SAME_GROUP = {"HaroStraitNorth": "HaroStrait", "HaroStraitSouth": "HaroStrait"}


def background_ok(dep: pd.DataFrame) -> list:
    """Unannotated audio may be used as background only where killer whale calls are fully annotated."""
    return dep.loc[dep.kw_labels.str.startswith("complete"), "dataset"].tolist()


def apply_rules(ann: pd.DataFrame) -> pd.DataFrame:
    """Adds 'group', 'label' (KW / HW / UndBio / AB, empty if dropped) and 'drop_reason' to each annotation."""
    a = ann.copy()
    a["group"] = a.Dataset.map(SAME_GROUP).fillna(a.Dataset)
    reason = pd.Series("", index=a.index)
    rules = [
        (a.AnnotationLevel == "File", "whole-file label, no times"),
        (a.duration_s <= 0, "zero duration"),
        ((a.ClassSpecies == "KW") & (a.KW_certain == 0), "uncertain killer whale"),
        (a.LowFreqHz >= SAMPLE_RATE / 2, "above 16 kHz, not visible at 32 kHz"),
    ]
    for mask, why in rules:  # first matching rule wins
        reason[(reason == "") & mask] = why
    a["drop_reason"] = reason
    a["label"] = a.ClassSpecies.where(reason == "")
    return a


def counts(a: pd.DataFrame) -> pd.DataFrame:
    """Per deployment: annotations kept per label, dropped per reason, files and UTC days."""
    g = a.groupby("Dataset")
    kept = pd.crosstab(a.Dataset, a.label).reindex(columns=LABELS, fill_value=0)
    dropped = pd.crosstab(a.Dataset, a.drop_reason).drop(columns="", errors="ignore").add_prefix("dropped: ")
    kw = a[a.label == "KW"]
    return kept.join(dropped).fillna(0).astype(int).assign(
        files=g.Soundfile.nunique(),
        days=g.UTC.apply(lambda t: t.dt.date.nunique()),
        kw_days=kw.groupby("Dataset").UTC.apply(lambda t: t.dt.date.nunique()),
    ).fillna({"kw_days": 0}).astype({"kw_days": int})


if __name__ == "__main__":
    a = apply_rules(load_annotations())
    c = counts(a)
    c.to_csv(config.DCLDE_OUT / "after_rules.csv")
    print("dropped by reason:", a.drop_reason[a.drop_reason != ""].value_counts().to_dict())
    print("background allowed in:", background_ok(load_deployments()))
    print("\nsubset after the rules:")
    print(c.loc[SUBSET].T.to_string())
