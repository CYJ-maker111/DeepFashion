"""
DeepFashion Multi-modal captioning utilities.

This subpackage provides dataset helpers, tokenizers, models, training
loops, and evaluation metrics tailored for the text descriptions available
in the DeepFashion-MultiModal release.
"""

from . import datasets, metrics, tokenizer  # noqa: F401

__all__ = ["datasets", "metrics", "tokenizer"]

