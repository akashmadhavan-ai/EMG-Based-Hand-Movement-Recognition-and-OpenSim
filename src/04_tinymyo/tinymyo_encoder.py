import torch
import torch.nn as nn


class TinyMyoHybridClassifier(nn.Module):
    """CNN-Transformer hybrid with fused Hudgins sEMG features (RMS, MAV, WL, ZC)."""

    def __init__(
        self,
        in_channels: int = 12,
        seq_len: int = 400,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 17,
        dropout: float = 0.4,
    ):
        super().__init__()

        # Lightweight 1D CNN stem: (B, 12, 400) -> (B, embed_dim, 12)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, embed_dim, kernel_size=9, stride=4, padding=4),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, seq_len)
            num_tokens = self.stem(dummy).shape[-1]

        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Fusion head: Transformer embedding + 4 Hudgins features per channel (12 * 4 = 48)
        env_dim = in_channels * 4
        self.env_norm = nn.BatchNorm1d(env_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim + env_dim, num_classes),
        )

    def _hudgins_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1) + 1e-8)
        mav = torch.mean(torch.abs(x), dim=-1)
        # Waveform Length (sum of |dx| normalized by T)
        diff = x[:, :, 1:] - x[:, :, :-1]
        wl = torch.mean(torch.abs(diff), dim=-1)
        # Smooth Zero Crossings rate (sign changes across consecutive samples)
        zc = torch.mean(
            ((x[:, :, 1:] * x[:, :, :-1]) < 0).float(), dim=-1
        )
        return self.env_norm(torch.cat([rms, mav, wl, zc], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        env = self._hudgins_features(x)                       # (B, 48)
        tokens = self.stem(x).transpose(1, 2)                 # (B, N_tokens, D)
        tokens = tokens + self.pos_embed
        encoded = self.encoder(tokens)
        pooled = self.norm(encoded.mean(dim=1))               # (B, D)
        fused = torch.cat([pooled, env], dim=1)
        return self.head(fused)