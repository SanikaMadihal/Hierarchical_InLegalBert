"""
Preprocessing utilities for legal document inference.
Extracted from train_legal.py — logic is IDENTICAL to training.
"""

import re
from transformers import AutoTokenizer
from .model import MODEL_CONFIG


def get_tokenizer():
    """Load the same tokenizer used during training."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG["base_model_name"])
    tokenizer.model_max_length = 100_000  # match training setting
    return tokenizer


def clean_boilerplate(text: str) -> str:
    """Remove legal boilerplate noise from raw text."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"---+|[*]{3,}|J\.[\s]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text_dynamic(
    text: str,
    tokenizer,
    chunk_size: int = 512,
    overlap: int = 50,
    max_chunks: int = 16,
) -> list[dict]:
    """
    Convert a long legal document into fixed-size token chunks.

    Strategy (when document exceeds capacity):
        - Head  : first 25% of token budget
        - Middle: uniformly sampled 50%
        - Tail  : last 25% of token budget

    Each chunk is exactly `chunk_size` tokens (with padding if needed),
    wrapped with [CLS] … [SEP].

    Returns:
        List of dicts with 'input_ids' and 'attention_mask' (plain Python lists).
    """
    cleaned_text = clean_boilerplate(text)
    tokens = tokenizer.encode(cleaned_text, add_special_tokens=False, truncation=False)

    total_tokens = len(tokens)
    chunk_capacity = max_chunks * (chunk_size - 2)  # minus [CLS] and [SEP]

    # --- Head-Middle-Tail selection ---
    if total_tokens <= chunk_capacity:
        selected_tokens = tokens
    else:
        head_limit = int(chunk_capacity * 0.25)
        tail_limit = int(chunk_capacity * 0.25)
        middle_limit = chunk_capacity - head_limit - tail_limit

        selected_tokens = list(tokens[:head_limit])

        middle_section = tokens[head_limit:-tail_limit]
        if len(middle_section) > middle_limit:
            step = len(middle_section) // middle_limit
            selected_tokens.extend(middle_section[::step][:middle_limit])
        else:
            selected_tokens.extend(middle_section)

        selected_tokens.extend(tokens[-tail_limit:])

    # --- Sliding-window chunking ---
    stride = chunk_size - 2 - overlap
    chunks = []
    for i in range(0, len(selected_tokens), stride):
        if len(chunks) >= max_chunks:
            break
        chunk_ids = selected_tokens[i : i + chunk_size - 2]
        input_ids = [tokenizer.cls_token_id] + chunk_ids + [tokenizer.sep_token_id]
        mask = [1] * len(input_ids)
        padding = chunk_size - len(input_ids)
        input_ids += [tokenizer.pad_token_id] * padding
        mask += [0] * padding
        chunks.append({"input_ids": input_ids, "attention_mask": mask})

    # Fallback: empty document → single padded chunk
    if not chunks:
        ids = (
            [tokenizer.cls_token_id, tokenizer.sep_token_id]
            + [tokenizer.pad_token_id] * (chunk_size - 2)
        )
        chunks.append({"input_ids": ids, "attention_mask": [1, 1] + [0] * (chunk_size - 2)})

    return chunks
