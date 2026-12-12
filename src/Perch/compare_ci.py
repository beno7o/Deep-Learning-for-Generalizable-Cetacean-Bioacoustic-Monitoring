"""Is Perch 2.0 + LR really better than EfficientNet on unseen Watkins recordings and sessions?

Paired bootstrap of the test macro-F1 difference: Perch 2.0 + logistic regression (embedding of the first 5 s) minus
EfficientNet_05 (mean of its three seeds). Whole test recordings (recording split) or sessions (session split) are
resampled with replacement, 1,000 times; both models are scored on the same resampled clips, and macro-F1 is averaged
over the species present in each sample.

Output: outputs/evaluation/perch_vs_efficientnet_ci.csv
Run: .venv\\Scripts\\python -m src.Perch.compare_ci
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import config

B = 1000
SPLITS = {"recording": (config.GROUPED_SPLIT_DIR, "EfficientNet_05_s4?", "Perch2_LR_first_grouped"),
          "session": (config.SESSION_SPLIT_DIR, "EfficientNet_05_session_s4?", "Perch2_LR_first_session")}


def macro_f1(y, p) -> float:
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


def main():
    rows = []
    for group, (folder, effnet, perch) in SPLITS.items():
        test = pd.read_csv(folder / "test.csv").set_index("filename")
        per = pd.read_csv(config.EVAL_DIR / f"preds_{perch}.csv").set_index("filename")
        effs = [pd.read_csv(f).set_index("filename") for f in sorted(config.EVAL_DIR.glob(f"preds_{effnet}.csv"))]
        files = test.index.intersection(per.index)
        for e in effs:
            files = files.intersection(e.index)
        y, p_perch = per.loc[files, "y_true"].to_numpy(), per.loc[files, "y_pred"].to_numpy()
        p_eff = [e.loc[files, "y_pred"].to_numpy() for e in effs]
        g = test.loc[files, group].to_numpy()
        keys = np.unique(g)
        members = {k: np.flatnonzero(g == k) for k in keys}

        def scores(i):
            return macro_f1(y[i], p_perch[i]), np.mean([macro_f1(y[i], p[i]) for p in p_eff])

        rng = np.random.default_rng(0)
        boot = np.array([np.subtract(*scores(np.concatenate([members[k] for k in rng.choice(keys, len(keys))])))
                         for _ in range(B)])
        f_perch, f_eff = scores(np.arange(len(y)))
        rows.append({"split": group, "clips": len(y), "groups": len(keys), "effnet_seeds": len(p_eff),
                     "perch_f1_macro": f_perch, "effnet_f1_macro": f_eff, "diff": f_perch - f_eff,
                     "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5), "share_above_0": (boot > 0).mean()})
        print(f"{group}: {len(y)} clips, {len(keys)} {group}s | Perch {f_perch:.3f} - EfficientNet {f_eff:.3f} = "
              f"{f_perch - f_eff:+.3f} (95 % CI {rows[-1]['lo']:+.3f} to {rows[-1]['hi']:+.3f})")
    pd.DataFrame(rows).round(4).to_csv(config.EVAL_DIR / "perch_vs_efficientnet_ci.csv", index=False)


if __name__ == "__main__":
    main()
