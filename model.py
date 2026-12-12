"""FM-FieldONet for the 36-sensor cylinder experiment. See LICENSE-FieldONet."""

import math

import torch
from torch import nn


class Fourier(nn.Module):
    def __init__(self, dim, frequencies):
        super().__init__()
        self.register_buffer("B", torch.randn(dim, frequencies))

    def forward(self, x):
        phase = (2 * math.pi * x) @ self.B
        return torch.cat([phase.sin(), phase.cos(), x], dim=-1)


class SensorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.chunk_embed = nn.Sequential(nn.Linear(60, 128), nn.GELU(), nn.Linear(128, 128))
        self.token_pos_embed = nn.Embedding(4, 128)
        self.pos_embed = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 128))
        self.time_norm = nn.LayerNorm(128)
        self.pos_norm = nn.LayerNorm(128)
        layer = nn.TransformerEncoderLayer(128, 4, 512, 0.01, "gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=4)
        self.output_norm = nn.LayerNorm(128)

    def forward(self, xy, history):
        # For each sensor, encode four 20-step windows with u, v and p grouped by component.
        windows = history.permute(1, 2, 0).reshape(len(xy), 3, 4, 20)
        windows = windows.transpose(1, 2).reshape(len(xy), 4, 60)
        time = self.chunk_embed(windows) + self.token_pos_embed.weight
        time = time.reshape(1, -1, 128)
        pos = self.pos_embed(xy)[:, None, :].expand(-1, 4, -1).reshape(1, -1, 128)
        tokens = self.time_norm(time) + self.pos_norm(pos)
        return self.output_norm(tokens + self.transformer(tokens))


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.fourier = Fourier(3, 128)
        self.coord_proj = nn.Linear(259, 128)
        self.sensor_pos_fourier = Fourier(2, 64)
        self.sensor_pos_proj = nn.Linear(130, 128)
        self.k_proj_layers = nn.ModuleList(nn.Linear(128, 128) for _ in range(4))
        self.v_proj_layers = nn.ModuleList(nn.Linear(128, 128) for _ in range(4))
        self.attn_layers = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        for _ in range(4):
            self.attn_layers.append(nn.MultiheadAttention(128, 4, dropout=0.01, batch_first=True))
            self.ffn_layers.append(
                nn.Sequential(
                    nn.LayerNorm(128),
                    nn.Linear(128, 512),
                    nn.GELU(),
                    nn.Dropout(0.01),
                    nn.Linear(512, 128),
                    nn.Dropout(0.01),
                )
            )
            self.norm_layers.append(nn.LayerNorm(128))
        self.head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 3)
        )

    def forward(self, query, tokens, xy):
        h = self.coord_proj(self.fourier(query)).unsqueeze(0)
        positions = xy.repeat_interleave(4, dim=0).unsqueeze(0)
        bias = self.sensor_pos_proj(self.sensor_pos_fourier(positions))
        for i, attention in enumerate(self.attn_layers):
            keys = self.k_proj_layers[i](tokens) + bias
            values = self.v_proj_layers[i](tokens)
            update, _ = attention(h, keys, values)
            h = self.norm_layers[i](h + update)
            h = h + self.ffn_layers[i](h)
        return self.head(h).squeeze(0)


class FMFieldONet(nn.Module):
    """Encode historical observations once, then query the field at (x, y, t)."""

    def __init__(self, xy, times):
        super().__init__()
        lower = torch.cat([xy.amin(0), times.min().view(1)])
        upper = torch.cat([xy.amax(0), times.max().view(1)])
        self.register_buffer("lower", lower)
        self.register_buffer("span", upper - lower)
        self.register_buffer("xy", 2 * (xy - lower[:2]) / self.span[:2] - 1)
        self.encoder = SensorEncoder()
        self.trunk = Trunk()

    def encode(self, history):
        return self.encoder(self.xy, history)

    def forward(self, query, tokens):
        coords = 2 * (query - self.lower) / self.span - 1
        return self.trunk(coords, tokens, self.xy)
