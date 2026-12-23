from pathlib import Path
import time
import io
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from tinymyo_encoder import TinyMyoHybridClassifier

BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")
NPY_DIR = Path("data/processed/filtered_npy")
RESULTS_CSV_DIR = Path("results/CSV")
CKPT_DIR = Path("results/checkpoints")
RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

WIN_LEN = 400
STEP = 100
PATCH_SIZE = 20          # 400 / 20 = 20 temporal patches
MASK_RATIO = 0.40        # Mask 40% of patches during MAE pre-training
MAE_EPOCHS = 10
BATCH_SIZE = 256
LR = 1e-3


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_windows():
    df = pd.read_csv(BOUNDARIES_CSV)
    emg_cache = {}
    for s in range(1, 6):
        sig = np.load(NPY_DIR / f"S{s}_E1_filtered.npy").astype(np.float32)
        emg_cache[s] = (sig - sig.mean(axis=0, keepdims=True)) / (sig.std(axis=0, keepdims=True) + 1e-6)

    X_list = []
    for _, row in df.iterrows():
        subj = int(str(row["subject"]).upper().replace("S", "").strip())
        if subj not in emg_cache:
            continue
        start, end = int(row["start_sample"]), int(row["end_sample"])
        sig = emg_cache[subj]
        if end > sig.shape[0] or (end - start) < WIN_LEN:
            continue
        for t in range(start, end - WIN_LEN + 1, STEP):
            X_list.append(sig[t : t + WIN_LEN].T)
    return np.stack(X_list, axis=0).astype(np.float32)


class EMGUnlabeledDataset(Dataset):
    def __init__(self, X):
        self.X = torch.from_numpy(X)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]


class TinyMyoMAE(nn.Module):
    """Lightweight patch-based Masked Autoencoder for 12-ch sEMG windows."""
    def __init__(self, in_channels=12, seq_len=400, patch_size=20, embed_dim=64, num_heads=4, num_layers=2):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.patch_dim = in_channels * patch_size

        self.patch_embed = nn.Linear(self.patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=0.1, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.Linear(embed_dim, self.patch_dim)

    def patchify(self, x):
        # x: (B, C, T) -> (B, num_patches, C * patch_size)
        B, C, T = x.shape
        x = x.view(B, C, self.num_patches, self.patch_size)
        return x.permute(0, 2, 1, 3).contiguous().view(B, self.num_patches, C * self.patch_size)

    def forward(self, x, mask_ratio=MASK_RATIO):
        target = self.patchify(x)
        B, N, _ = target.shape
        tokens = self.patch_embed(target)

        # Random patch mask (True = masked)
        mask = torch.rand(B, N, device=x.device) < mask_ratio
        mask_tok = self.mask_token.expand(B, N, -1)
        tokens = torch.where(mask.unsqueeze(-1), mask_tok, tokens) + self.pos_embed

        encoded = self.encoder(tokens)
        recon = self.decoder(encoded)
        return recon, target, mask


def get_model_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 * 1024)


def benchmark_cpu_latency(model: nn.Module, sample_input: torch.Tensor, runs: int = 200) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(20):  # warmup
            _ = model(sample_input)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(sample_input)
        dt = (time.perf_counter() - t0) / runs
    return dt * 1000.0  # ms


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X = load_windows()
    print(f"Loaded {X.shape[0]} windows for MAE self-supervised pre-training.")
    loader = DataLoader(
        EMGUnlabeledDataset(X),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )

    # 1. MAE Pre-training
    mae = TinyMyoMAE(in_channels=X.shape[1], seq_len=X.shape[2], patch_size=PATCH_SIZE).to(device)
    opt = torch.optim.AdamW(mae.parameters(), lr=LR, weight_decay=1e-2)
    loss_rows = []

    for epoch in range(1, MAE_EPOCHS + 1):
        mae.train()
        total_loss = 0.0
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            recon, target, mask = mae(xb, mask_ratio=MASK_RATIO)
            # Compute MSE strictly on masked patches
            mse = ((recon - target) ** 2).mean(dim=-1)
            loss = mse[mask].mean() if mask.any() else mse.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(xb)
        avg_loss = total_loss / len(X)
        loss_rows.append({"epoch": epoch, "masked_mse_loss": round(avg_loss, 6)})
        print(f"  MAE Epoch {epoch:02d}/{MAE_EPOCHS} | Masked MSE: {avg_loss:.5f}")

    torch.save(mae.state_dict(), CKPT_DIR / "tinymyo_mae_pretrained.pt")
    pd.DataFrame(loss_rows).to_csv(RESULTS_CSV_DIR / "tinymyo_mae_pretrain_loss.csv", index=False)

    # 2. 8-bit Dynamic Quantization Benchmark (TinyMyo Hybrid Classifier on CPU)
    cls_fp32 = TinyMyoHybridClassifier(
        in_channels=X.shape[1], seq_len=X.shape[2],
        embed_dim=64, num_heads=4, num_layers=2, num_classes=17, dropout=0.0
    ).cpu().eval()

    cls_int8 = torch.ao.quantization.quantize_dynamic(
        cls_fp32, {nn.Linear}, dtype=torch.qint8
    ).eval()

    dummy = torch.randn(1, X.shape[1], X.shape[2])
    fp32_mb = get_model_size_mb(cls_fp32)
    int8_mb = get_model_size_mb(cls_int8)
    fp32_ms = benchmark_cpu_latency(cls_fp32, dummy)

    # Disable MHA fast-path so PyTorch accepts dynamically quantized Linear weights
    torch.backends.mha.set_fastpath_enabled(False)
    int8_ms = benchmark_cpu_latency(cls_int8, dummy)
    torch.backends.mha.set_fastpath_enabled(True)

    n_params = sum(p.numel() for p in cls_fp32.parameters())

    bench = pd.DataFrame([
        {
            "variant": "TinyMyo Hybrid (FP32)",
            "params": n_params,
            "size_mb": round(fp32_mb, 3),
            "cpu_latency_ms": round(fp32_ms, 3),
            "compression_ratio": 1.0,
        },
        {
            "variant": "TinyMyo Hybrid (INT8 Dynamic)",
            "params": n_params,
            "size_mb": round(int8_mb, 3),
            "cpu_latency_ms": round(int8_ms, 3),
            "compression_ratio": round(fp32_mb / max(int8_mb, 1e-6), 2),
        },
    ])
    out_csv = RESULTS_CSV_DIR / "tinymyo_edge_benchmark.csv"
    bench.to_csv(out_csv, index=False)
    print("\nEdge Quantization Benchmark:")
    print(bench.to_string(index=False))
    print(f"\nSaved benchmark to {out_csv}")


if __name__ == "__main__":
    main()