"""Global CNN / ViT encoder + GRU decoder captioner."""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights, vit_b_16, ViT_B_16_Weights


class VisualEncoder(nn.Module):
    def __init__(self, backbone: Literal["resnet50", "vit_b_16"] = "resnet50"):
        super().__init__()
        if backbone == "resnet50":
            model = resnet50(weights=ResNet50_Weights.DEFAULT)
            modules = list(model.children())[:-1]
            self.encoder = nn.Sequential(*modules)
            self.feature_dim = model.fc.in_features
            self.requires_permutation = False
        elif backbone == "vit_b_16":
            model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
            self.encoder = model
            self.feature_dim = model.heads.head.in_features
            self.requires_permutation = True
        else:
            raise ValueError(f"Unsupported backbone {backbone}")

        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(images)
        if not self.requires_permutation:
            feats = feats.flatten(1)
        return feats


class CNNGRUCaptioner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 512,
        embedding_dim: int = 512,
        backbone: Literal["resnet50", "vit_b_16"] = "resnet50",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = VisualEncoder(backbone)
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.init_hidden = nn.Linear(self.encoder.feature_dim, hidden_dim)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, images: torch.Tensor, captions: torch.Tensor):
        feats = self.encoder(images)
        h0 = torch.tanh(self.init_hidden(feats)).unsqueeze(0)
        inputs = captions[:, :-1]
        embeds = self.dropout(self.embedding(inputs))
        outputs, _ = self.gru(embeds, h0)
        logits = self.fc(outputs)
        return logits

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        bos_token_id: int,
        eos_token_id: int,
        max_length: int = 64,
    ):
        feats = self.encoder(images)
        h = torch.tanh(self.init_hidden(feats)).unsqueeze(0)
        inputs = torch.full(
            (images.size(0), 1),
            bos_token_id,
            dtype=torch.long,
            device=images.device,
        )
        generated = []
        for _ in range(max_length):
            embed = self.embedding(inputs[:, -1].unsqueeze(1))
            output, h = self.gru(embed, h)
            logits = self.fc(output[:, -1])
            next_token = torch.argmax(logits, dim=-1)
            generated.append(next_token)
            inputs = torch.cat([inputs, next_token.unsqueeze(1)], dim=1)
        sequences = torch.stack(generated, dim=1)
        return sequences

