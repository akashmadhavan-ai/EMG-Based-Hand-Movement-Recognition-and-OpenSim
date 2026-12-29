import argparse, gc
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

OUTER_TEST_SUBJECTS = ["S1", "S6", "S11", "S16", "S21", "S26", "S31", "S36"]
WINDOW_SIZES = [200, 400, 600]
STEP_SIZE = 100
CLASS_LABELS = [f"M{i}" for i in range(1, 18)]
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(CLASS_LABELS)}

def extract_60(win):
    rms = np.sqrt(np.mean(win ** 2, axis=0))
    mav = np.mean(np.abs(win), axis=0)
    wl = np.sum(np.abs(np.diff(win, axis=0)), axis=0)
    eps = 1e-4
    x1, x2 = win[:-1], win[1:]
    zc = np.sum(((x1 * x2) < 0) & (np.abs(x1 - x2) >= eps), axis=0)
    dx1, dx2 = win[1:-1] - win[:-2], win[1:-1] - win[2:]
    ssc = np.sum(((dx1 * dx2) > 0) & ((np.abs(dx1) >= eps) | (np.abs(dx2) >= eps)), axis=0)
    return np.concatenate([rms, mav, wl, zc, ssc]).astype(np.float32)

def eval_trial(y_win, probs_win, trial_ids):
    yt, yp = [], []
    for tid in np.unique(trial_ids):
        m = trial_ids == tid
        yt.append(y_win[m][0])
        yp.append(int(np.argmax(probs_win[m].mean(axis=0))))
    return f1_score(yt, yp, average="macro", zero_division=0), accuracy_score(yt, yp)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--n-jobs", type=int, default=6)
    args = p.parse_args()

    df = pd.read_csv(args.data_dir / "ninapro_db2_e1_40subj_boundaries.csv")
    npy_dir = args.data_dir / "filtered_npy"
    subjects = sorted(df["subject"].unique(), key=lambda s: int(s[1:]))
    rows = []

    for W in WINDOW_SIZES:
        cache = {}
        for s in subjects:
            sig = np.load(npy_dir / f"{s}_E1_filtered.npy")
            sdf = df[df["subject"] == s]
            X, y, tid = [], [], []
            for t_idx, r in enumerate(sdf.itertuples(index=False)):
                lbl = LABEL_TO_IDX[r.label]
                for ws in range(int(r.start_idx), int(r.end_idx) - W + 1, STEP_SIZE):
                    X.append(extract_60(sig[ws:ws+W]))
                    y.append(lbl); tid.append(t_idx)
            cache[s] = (np.stack(X), np.array(y, np.int64), np.array(tid, np.int64))

        for name, sl in [("RMS_MAV", slice(0, 24)), ("Hudgins_TD", slice(12, 60)), ("RMS_Hudgins", slice(0, 60))]:
            f1s, accs = [], []
            for ts in OUTER_TEST_SUBJECTS:
                tr = [s for s in subjects if s != ts]
                Xtr = np.concatenate([cache[s][0][:, sl] for s in tr], axis=0)
                ytr = np.concatenate([cache[s][1] for s in tr], axis=0)
                Xte, yte, tte = cache[ts][0][:, sl], cache[ts][1], cache[ts][2]
                mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8
                Xtr, Xte = ((Xtr - mu) / sd).astype(np.float32), ((Xte - mu) / sd).astype(np.float32)

                clf = ExtraTreesClassifier(n_estimators=100, max_depth=18, min_samples_leaf=4, random_state=42, n_jobs=args.n_jobs)
                clf.fit(Xtr, ytr)
                f1, acc = eval_trial(yte, clf.predict_proba(Xte), tte)
                f1s.append(f1); accs.append(acc)
            print(f"[DONE] W={W} | {name:11s} | Macro-F1={np.mean(f1s):.4f} ± {np.std(f1s):.4f} | Acc={np.mean(accs):.4f}", flush=True)
            rows.append({"win_size": W, "feature_set": name, "macro_f1_mean": np.mean(f1s), "macro_f1_std": np.std(f1s), "acc_mean": np.mean(accs)})
        del cache; gc.collect()

    out = Path("results/m4_feature_window_ablation/fast_ablation.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).to_csv(out, index=False)
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
