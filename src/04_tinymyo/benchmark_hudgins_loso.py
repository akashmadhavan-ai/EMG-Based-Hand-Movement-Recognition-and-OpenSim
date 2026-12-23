from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

from dataset_windows import build_window_dataset

BASELINE_RF_ACC = 0.2863  # Phase 1 LOSO Random Forest baseline
RESULTS_DIR = Path("results/CSV")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def extract_hudgins_features(X: np.ndarray) -> np.ndarray:
    """Compute vectorized Hudgins features (RMS, MAV, WL, ZC) from X (N, 12, 400).

    Returns shape (N, 48).
    """
    rms = np.sqrt(np.mean(X ** 2, axis=-1) + 1e-8)
    mav = np.mean(np.abs(X), axis=-1)
    wl = np.mean(np.abs(np.diff(X, axis=-1)), axis=-1)
    zc = np.mean((X[:, :, 1:] * X[:, :, :-1]) < 0, axis=-1).astype(np.float32)
    return np.concatenate([rms, mav, wl, zc], axis=1).astype(np.float32)


def get_models():
    return {
        "LogReg": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            n_jobs=-1,
            random_state=42,
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                alpha=1e-2,
                early_stopping=True,
                n_iter_no_change=5,
                max_iter=40,
                random_state=42,
            ),
        ),
    }


def main():
    print("Loading per-subject z-score windowed dataset...")
    X_raw, y, subjects, label_map = build_window_dataset()
    unique_subjects = sorted(np.unique(subjects).tolist())
    print(f"Loaded X={X_raw.shape}, classes={len(label_map)}, subjects={unique_subjects}")

    print("Extracting Hudgins features (RMS, MAV, WL, ZC)...")
    t_feat = time.time()
    X_feat = extract_hudgins_features(X_raw)
    print(f"Features ready: X_feat={X_feat.shape} ({time.time() - t_feat:.1f}s)\n")

    models = get_models()
    all_rows = []

    for model_name, model in models.items():
        print(f"=== Benchmark: {model_name} ===")
        t0 = time.time()
        fold_accs, fold_f1s = [], []

        for test_subj in unique_subjects:
            train_mask = subjects != test_subj
            test_mask = subjects == test_subj

            model.fit(X_feat[train_mask], y[train_mask])
            y_pred = model.predict(X_feat[test_mask])

            acc = accuracy_score(y[test_mask], y_pred)
            f1 = f1_score(y[test_mask], y_pred, average="macro", zero_division=0)
            fold_accs.append(acc)
            fold_f1s.append(f1)

            all_rows.append(
                {
                    "model": model_name,
                    "subject": f"S{test_subj}",
                    "accuracy": round(acc, 4),
                    "macro_f1": round(f1, 4),
                }
            )
            print(f"  S{test_subj}: acc={acc*100:.2f}% | macro_f1={f1*100:.2f}%")

        mean_acc = float(np.mean(fold_accs))
        mean_f1 = float(np.mean(fold_f1s))
        print(
            f"  -> {model_name} Mean Acc: {mean_acc*100:.2f}% | "
            f"Macro-F1: {mean_f1*100:.2f}% | "
            f"Delta vs RF Baseline: {(mean_acc - BASELINE_RF_ACC)*100:+.2f} pp "
            f"({time.time() - t0:.1f}s)\n"
        )

    df = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / "hudgins_benchmark_loso_metrics.csv"
    df.to_csv(out_path, index=False)

    print("=== Summary Table (Mean LOSO) ===")
    summary = (
        df.groupby("model")[["accuracy", "macro_f1"]]
        .mean()
        .reset_index()
        .sort_values("accuracy", ascending=False)
    )
    summary["accuracy_pct"] = (summary["accuracy"] * 100).round(2)
    summary["macro_f1_pct"] = (summary["macro_f1"] * 100).round(2)
    summary["delta_vs_rf_pp"] = ((summary["accuracy"] - BASELINE_RF_ACC) * 100).round(2)
    print(summary[["model", "accuracy_pct", "macro_f1_pct", "delta_vs_rf_pp"]].to_string(index=False))
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()