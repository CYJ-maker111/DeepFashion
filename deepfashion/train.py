"""Training entrypoint for DeepFashion-MultiModal captioning models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import (
    DeepFashionCaptionDataset,
    build_splits,
    load_captions,
    pad_sequence_batch,
)
from .metrics import evaluate_corpus
from .models.cnn_gru import CNNGRUCaptioner
from .models.grid_attention import GridAttentionCaptioner
from .tokenizer import SimpleTokenizer


def build_tokenizer(
    captions_path: str,
    vocab_path: str,
    min_freq: int = 2,
) -> SimpleTokenizer:
    if os.path.exists(vocab_path):
        return SimpleTokenizer.load(vocab_path)
    captions = load_captions(captions_path)
    tokenizer = SimpleTokenizer.build(captions.values(), min_freq=min_freq)
    tokenizer.save(vocab_path)
    return tokenizer


def create_dataloaders(
    captions_path: str,
    images_root: str,
    tokenizer: SimpleTokenizer,
    batch_size: int,
    num_workers: int,
    limit: int | None = None,
):
    captions = load_captions(captions_path)
    keys = list(captions.keys())
    if limit:
        keys = keys[:limit]
    train_keys, val_keys, test_keys = build_splits(keys)

    def collate(batch):
        return pad_sequence_batch(batch, tokenizer.pad_token_id)

    datasets = {
        "train": DeepFashionCaptionDataset.from_json(
            captions_path,
            images_root,
            tokenizer,
            keys=train_keys,
        ),
        "val": DeepFashionCaptionDataset.from_json(
            captions_path,
            images_root,
            tokenizer,
            keys=val_keys,
        ),
        "test": DeepFashionCaptionDataset.from_json(
            captions_path,
            images_root,
            tokenizer,
            keys=test_keys,
        ),
    }
    loaders = {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate,
        )
        for split, ds in datasets.items()
    }
    return loaders


def build_model(
    name: str,
    vocab_size: int,
    device: torch.device,
) -> nn.Module:
    if name == "cnn_gru":
        model = CNNGRUCaptioner(vocab_size=vocab_size)
    elif name == "grid_attention":
        model = GridAttentionCaptioner(vocab_size=vocab_size)
    else:
        raise ValueError(f"Unsupported model name {name}")
    return model.to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
):
    model.train()
    running = 0.0
    total = 0
    for images, captions, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        captions = captions.to(device)
        optimizer.zero_grad()
        logits = model(images, captions)
        target = captions[:, 1:]
        loss = criterion(
            logits.reshape(-1, logits.size(-1)), target.reshape(-1)
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += loss.item() * images.size(0)
        total += images.size(0)
    return running / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    tokenizer: SimpleTokenizer,
    device: torch.device,
):
    model.eval()
    references: List[str] = []
    predictions: List[str] = []
    for images, captions, _ in tqdm(loader, desc="eval", leave=False):
        images = images.to(device)
        generated = model.generate(
            images,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
        )
        for pred_ids, ref_ids in zip(generated, captions):
            predictions.append(tokenizer.decode(pred_ids.tolist()))
            references.append(tokenizer.decode(ref_ids.tolist()))
    metrics = evaluate_corpus(references, predictions)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="DeepFashion caption training")
    parser.add_argument("--captions", type=str, default="captions.json")
    parser.add_argument("--images", type=str, default="images/images")
    parser.add_argument("--model", type=str, choices=["cnn_gru", "grid_attention"], default="cnn_gru")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for debugging")
    parser.add_argument("--vocab-path", type=str, default="vocab.json")
    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--min-freq", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(args.captions, args.vocab_path, min_freq=args.min_freq)
    loaders = create_dataloaders(
        args.captions,
        args.images,
        tokenizer,
        args.batch_size,
        args.num_workers,
        limit=args.limit,
    )
    model = build_model(args.model, len(tokenizer.itos), device)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history: Dict[str, List[float]] = {"train_loss": []}
    best_score = 0.0
    best_path = os.path.join(args.output_dir, f"{args.model}_best.pt")

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        history["train_loss"].append(loss)
        val_metrics = evaluate(model, loaders["val"], tokenizer, device)
        val_score = val_metrics["METEOR"]
        torch.save(
            {
                "model": args.model,
                "state_dict": model.state_dict(),
                "tokenizer": args.vocab_path,
                "epoch": epoch,
                "val_metrics": val_metrics,
            },
            os.path.join(args.output_dir, f"{args.model}_epoch{epoch}.pt"),
        )
        if val_score > best_score:
            best_score = val_score
            torch.save(model.state_dict(), best_path)
        print(f"Epoch {epoch}: loss={loss:.4f}, METEOR={val_metrics['METEOR']:.4f}, ROUGE-L={val_metrics['ROUGE-L']:.4f}")

    test_metrics = evaluate(model, loaders["test"], tokenizer, device)
    with open(os.path.join(args.output_dir, f"{args.model}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"val_best": best_score, "test": test_metrics, "history": history}, f, indent=2)
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()

