"""Compare causal sosfilt vs zero-phase sosfiltfilt on NinaPro DB2 sEMG.

Measures:
  - Passband group delay (samples & ms) via scipy.signal.group_delay
  - Empirical cross-correlation lag between sosfilt and sosfiltfilt
  - Aligned RMSE, Pearson r, and RMS energy difference
  - Per-window execution latency (us) for real-time feasibility
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, correlate, group_delay, sos2tf, sosfilt, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config


def generate_synthetic_semg(
    n_samples: int = 10_000, n_channels: int = config.N_CHANNELS, fs: int = config.FS
) -> np.ndarray:
    """Fallback synthetic sEMG with 20 Hz drift, 50 Hz hum, and burst activity."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    t = np.arange(n_samples) / fs
    burst = np.where((t > 1.0) & (t < 3.5), 1.0, 0.05)
    emg = rng.normal(0.0, 1.0, size=(n_samples, n_channels)) * burst[:, None]
    drift = 0.5 * np.sin(2 * np.pi * 1.5 * t)[:, None]
    hum = 0.3 * np.sin(2 * np.pi * 50.0 * t)[:, None]
    return emg + drift + hum


def compute_theoretical_group_delay(sos: np.ndarray, fs: int) -> dict[str, float]:
    """Compute causal filter group delay inside the sEMG passband."""
    b, a = sos2tf(sos)
    freqs, gd_samples = group_delay((b, a), w=2048, fs=fs)
    mask = (freqs >= config.BANDPASS_LOW_HZ) & (freqs <= config.BANDPASS_HIGH_HZ)
    gd_band = gd_samples[mask]
    return {
        "gd_mean_samples": float(np.mean(gd_band)),
        "gd_mean_ms": float(np.mean(gd_band) / fs * 1000.0),
        "gd_max_samples": float(np.max(gd_band)),
        "gd_max_ms": float(np.max(gd_band) / fs * 1000.0),
        "gd_min_ms": float(np.min(gd_band) / fs * 1000.0),
    }


def estimate_lag_samples(ref: np.ndarray, sig: np.ndarray, max_lag: int = 100) -> int:
    """Cross-correlation lag (positive means sig lags behind ref)."""
    r = ref - ref.mean()
    s = sig - sig.mean()
    corr = correlate(s, r, mode="full")
    lags = np.arange(-len(r) + 1, len(r))
    center_mask = np.abs(lags) <= max_lag
    return int(lags[center_mask][np.argmax(corr[center_mask])])


def benchmark_window_latency(
    sos: np.ndarray, window: np.ndarray, n_iters: int = 500
) -> tuple[float, float]:
    """Measure average microseconds per 300ms window (causal vs zero-phase)."""
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = sosfilt(sos, window, axis=0)
    causal_us = (time.perf_counter() - t0) / n_iters * 1e6

    t1 = time.perf_counter()
    for _ in range(n_iters):
        _ = sosfiltfilt(sos, window, axis=0)
    zerophase_us = (time.perf_counter() - t1) / n_iters * 1e6
    return causal_us, zerophase_us


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare causal sosfilt vs zero-phase sosfiltfilt")
    parser.add_argument(
        "--mat-path",
        type=Path,
        default=None,
        help="Optional path to a NinaPro DB2 S*_E1_A1.mat file",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=config.RESULTS_DIR / "causal_vs_zerophase_comparison.csv",
    )
    args = parser.parse_args()

    # Load real NinaPro sEMG if provided, otherwise use synthetic fallback
    if args.mat_path is not None and args.mat_path.exists():
        mat = loadmat(str(args.mat_path), variable_names=["emg"])
        emg = mat["emg"].astype(np.float64)
        source_label = args.mat_path.name
    else:
        emg = generate_synthetic_semg()
        source_label = "synthetic_semg"

    # Design 4th-order Butterworth bandpass (20-450 Hz) in SOS format
    sos = butter(
        N=config.FILTER_ORDER,
        Wn=[config.BANDPASS_LOW_HZ, config.BANDPASS_HIGH_HZ],
        btype="bandpass",
        fs=config.FS,
        output="sos",
    )

    gd_stats = compute_theoretical_group_delay(sos, config.FS)
    y_causal = sosfilt(sos, emg, axis=0)
    y_zero = sosfiltfilt(sos, emg, axis=0)

    # Benchmark per-window latency on the first W=600 window
    win = emg[: config.WIN_SIZE, :]
    causal_us, zero_us = benchmark_window_latency(sos, win)

    rows = []
    for ch in range(emg.shape[1]):
        lag = estimate_lag_samples(y_zero[:, ch], y_causal[:, ch])
        # Unaligned vs lag-aligned correlation
        r_unaligned = float(np.corrcoef(y_zero[:, ch], y_causal[:, ch])[0, 1])
        if lag > 0:
            aligned_ref = y_zero[:-lag, ch]
            aligned_c = y_causal[lag:, ch]
        elif lag < 0:
            aligned_ref = y_zero[-lag:, ch]
            aligned_c = y_causal[:lag, ch]
        else:
            aligned_ref = y_zero[:, ch]
            aligned_c = y_causal[:, ch]

        r_aligned = float(np.corrcoef(aligned_ref, aligned_c)[0, 1])
        rmse_aligned = float(np.sqrt(np.mean((aligned_ref - aligned_c) ** 2)))
        rms_zero = float(np.sqrt(np.mean(y_zero[:, ch] ** 2)))
        rms_causal = float(np.sqrt(np.mean(y_causal[:, ch] ** 2)))

        rows.append(
            {
                "source": source_label,
                "channel": ch + 1,
                "lag_samples": lag,
                "lag_ms": lag / config.FS * 1000.0,
                "pearson_r_unaligned": r_unaligned,
                "pearson_r_aligned": r_aligned,
                "rmse_aligned": rmse_aligned,
                "rms_zerophase": rms_zero,
                "rms_causal": rms_causal,
                "rms_diff_pct": (rms_causal - rms_zero) / (rms_zero + 1e-12) * 100.0,
            }
        )

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print(f"=== CAUSAL (sosfilt) vs ZERO-PHASE (sosfiltfilt) | {source_label} ===")
    print(
        f"Filter: Butterworth order={config.FILTER_ORDER}, "
        f"{config.BANDPASS_LOW_HZ}-{config.BANDPASS_HIGH_HZ} Hz @ {config.FS} Hz"
    )
    print(
        f"Theoretical passband group delay: mean={gd_stats['gd_mean_samples']:.2f} samples "
        f"({gd_stats['gd_mean_ms']:.2f} ms), min={gd_stats['gd_min_ms']:.2f} ms, "
        f"max={gd_stats['gd_max_ms']:.2f} ms"
    )
    print(
        f"Empirical cross-corr lag: mean={df['lag_samples'].mean():.2f} samples "
        f"({df['lag_ms'].mean():.2f} ms)"
    )
    print(
        f"Pearson r: unaligned={df['pearson_r_unaligned'].mean():.4f} | "
        f"lag-aligned={df['pearson_r_aligned'].mean():.4f}"
    )
    print(f"Mean RMS diff (causal vs zero-phase): {df['rms_diff_pct'].mean():+.2f}%")
    print(
        f"Latency per {config.WIN_SIZE}-sample window: "
        f"sosfilt={causal_us:.1f} us | sosfiltfilt={zero_us:.1f} us"
    )
    print(f"Saved CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
