"""
Lightweight RNA reactivity model for Colab.
Outputs 2 channels per position (DMS, 2A3) for Part 1; can be extended for bpp/Part 2.
"""
import math
import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, max_len=2048):
        super().__init__()
        self.dim = dim
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        # x: (B, L)
        return self.pe[:, : x.size(1), :]


class RNAReactivityModel(nn.Module):
    """Transformer encoder -> 2 values per position (reactivity_DMS_MaP, reactivity_2A3_MaP)."""

    def __init__(
        self,
        ntoken=5,
        ninp=128,
        nhead=4,
        nlayers=4,
        dim_feedforward=512,
        dropout=0.1,
        max_len=512,
    ):
        super().__init__()
        self.embed = nn.Embedding(ntoken, ninp, padding_idx=4)
        self.pos_emb = SinusoidalPosEmb(ninp, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=ninp,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.head = nn.Linear(ninp, 2)

    def forward(self, seq, mask=None):
        # seq: (B, L) long, mask: (B, L) bool, True = valid
        B, L = seq.shape
        x = self.embed(seq) + self.pos_emb(seq)
        if mask is not None:
            # TransformerEncoder uses True for allowed; we use True = valid position
            key_pad = ~mask  # (B, L) True = pad
            x = self.transformer(x, src_key_padding_mask=key_pad)
        else:
            x = self.transformer(x)
        out = self.head(x)  # (B, L, 2)
        return out.clamp(0.0, 1.0)
