"""Dataset utilities for DeepFashion-MultiModal captioning."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


def load_captions(path: str) -> Dict[str, str]:
    """Load the DeepFashion description json."""
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, str] = json.load(f)
    return data


def build_splits(
    keys: Sequence[str],
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    seed: int = 13,
) -> Tuple[List[str], List[str], List[str]]:
    """Randomly split keys into train/val/test."""
    rng = random.Random(seed)
    shuffled = list(keys)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_keys = shuffled[:n_train]
    val_keys = shuffled[n_train : n_train + n_val]
    test_keys = shuffled[n_train + n_val :]
    return train_keys, val_keys, test_keys


def default_image_transform(image_size: int = 224) -> Callable:
    """Image preprocessing pipeline shared by all models."""
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


@dataclass
class Sample:
    image_path: str
    caption: str


class DeepFashionCaptionDataset(Dataset):
    """Basic dataset returning (image_tensor, token_ids)."""

    def __init__(
        self,
        samples: Sequence[Sample],
        tokenizer,
        transform: Optional[Callable] = None,
        max_length: int = 64,
    ) -> None:
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.transform = transform or default_image_transform()
        self.max_length = max_length

    @classmethod
    def from_json(
        cls,
        captions_path: str,
        images_root: str,
        tokenizer,
        keys: Optional[Sequence[str]] = None,
        transform: Optional[Callable] = None,
        max_length: int = 64,
    ):
        data = load_captions(captions_path)
        selected_keys = keys or data.keys()
        samples = [
            Sample(image_path=os.path.join(images_root, key), caption=data[key])
            for key in selected_keys
            if os.path.exists(os.path.join(images_root, key))
        ]
        return cls(samples, tokenizer, transform=transform, max_length=max_length)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        with Image.open(sample.image_path).convert("RGB") as img:
            image = self.transform(img)
        token_ids = self.tokenizer.encode(sample.caption, max_length=self.max_length)
        return image, torch.tensor(token_ids, dtype=torch.long)


def pad_sequence_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    pad_value: int,
):
    """Collate fn for DataLoader returning padded sequences."""
    images, captions = zip(*batch)
    images_tensor = torch.stack(images)
    lengths = [c.size(0) for c in captions]
    max_len = max(lengths)
    padded = torch.full((len(captions), max_len), pad_value, dtype=torch.long)
    for i, c in enumerate(captions):
        padded[i, : lengths[i]] = c
    return images_tensor, padded, torch.tensor(lengths, dtype=torch.long)

