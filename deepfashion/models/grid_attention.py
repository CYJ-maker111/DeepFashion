"""Grid feature representation with self-attention and GRU-attention decoder."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


class GridEncoder(nn.Module):
    def __init__(self, output_dim: int = 512):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])
        self.proj = nn.Conv2d(2048, output_dim, kernel_size=1)
        self.output_dim = output_dim
        for param in self.cnn.parameters():
            param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(images)
        feats = self.proj(feats)  # (B, D, H, W)
        b, d, h, w = feats.shape
        grid = feats.view(b, d, h * w).permute(0, 2, 1)  # (B, HW, D)
        return grid


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int, feature_dim: int):
        super().__init__()
        self.hidden_proj = nn.Linear(hidden_dim, feature_dim)
        self.feature_proj = nn.Linear(feature_dim, feature_dim)
        self.v = nn.Linear(feature_dim, 1)

    def forward(self, hidden: torch.Tensor, features: torch.Tensor):
        # hidden: (B, H), features: (B, T, F)
        hidden_exp = self.hidden_proj(hidden).unsqueeze(1)
        energies = torch.tanh(hidden_exp + self.feature_proj(features))
        scores = self.v(energies).squeeze(-1)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), features).squeeze(1)
        return context, attn_weights


class GridAttentionCaptioner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        hidden_dim: int = 512,
        num_enc_layers: int = 2,
        nhead: int = 8,
        dropout: float = 0.1,
        embedding_dim: int = 384,
    ):
        super().__init__()
        self.encoder = GridEncoder(output_dim=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True,
        )
        self.self_attn = nn.TransformerEncoder(encoder_layer, num_layers=num_enc_layers)
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim + d_model,
            hidden_dim,
            batch_first=True,
        )
        self.attention = BahdanauAttention(hidden_dim, d_model)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, images: torch.Tensor, captions: torch.Tensor):
        grid = self.encoder(images)
        contextual = self.self_attn(grid)
        inputs = captions[:, :-1]
        embeds = self.embedding(inputs)
        batch_size, seq_len, _ = embeds.shape
        h = torch.zeros(1, batch_size, self.gru.hidden_size, device=images.device)
        outputs = []
        for t in range(seq_len):
            step = embeds[:, t, :]
            context, _ = self.attention(h[-1], contextual)
            gru_in = torch.cat([step, context], dim=-1).unsqueeze(1)
            out, h = self.gru(gru_in, h)
            logits = self.fc(self.dropout(out.squeeze(1)))
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        bos_token_id: int,
        eos_token_id: int,
        max_length: int = 64,
    ):
        grid = self.encoder(images)
        contextual = self.self_attn(grid)
        batch_size = images.size(0)
        h = torch.zeros(1, batch_size, self.gru.hidden_size, device=images.device)
        inputs = torch.full(
            (batch_size,), bos_token_id, dtype=torch.long, device=images.device
        )
        outputs = []
        for _ in range(max_length):
            embed = self.embedding(inputs)
            context, _ = self.attention(h[-1], contextual)
            gru_in = torch.cat([embed, context], dim=-1).unsqueeze(1)
            out, h = self.gru(gru_in, h)
            logits = self.fc(out.squeeze(1))
            next_token = torch.argmax(logits, dim=-1)
            outputs.append(next_token)
            inputs = next_token
        return torch.stack(outputs, dim=1)

