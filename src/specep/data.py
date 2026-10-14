"""Workloads: chat prompts for decoding and fixed-length corpus batches for training-like forwards.

Both read the jsonl files written by scripts/prepare_data.py, whose records are
``{"domain": str, "text": str}``.
"""

import json
import random

import torch


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def shard(records: list[dict], rank: int, world_size: int, sharding: str) -> list[dict]:
    """Pick this rank's records.

    ``iid`` deals a fixed shuffle round-robin, so every rank sees the same domain mix.
    ``domain`` sorts by domain first, so each rank sees mostly one domain (worst-case skew).
    """
    records = list(records)
    random.Random(0).shuffle(records)
    if sharding == "iid":
        return records[rank::world_size]
    if sharding == "domain":
        records.sort(key=lambda r: r["domain"])
        per_rank = len(records) // world_size
        return records[rank * per_rank:(rank + 1) * per_rank]
    raise ValueError(f"unknown sharding {sharding!r}")


def forward_batches(tokenizer, records: list[dict], batch_size: int, seq_len: int, num_batches: int):
    """Yield ``(input_ids [B, seq_len], domains)``; every rank yields exactly ``num_batches``."""
    rows, domains = [], []
    for record in records:
        ids = tokenizer(record["text"], truncation=True, max_length=seq_len)["input_ids"]
        if len(ids) == seq_len:
            rows.append(ids)
            domains.append(record["domain"])
        if len(rows) == batch_size * num_batches:
            break
    if len(rows) < batch_size * num_batches:
        raise ValueError(f"only {len(rows)} documents of >= {seq_len} tokens, "
                         f"need {batch_size * num_batches}; prepare more data or shrink the run")
    for i in range(0, len(rows), batch_size):
        yield torch.tensor(rows[i:i + batch_size]), domains[i:i + batch_size]


def decode_batch(tokenizer, records: list[dict], batch_size: int):
    """Left-padded chat-templated prompts, ``batch_size`` of them."""
    if len(records) < batch_size:
        raise ValueError(f"only {len(records)} prompts for batch size {batch_size}")
    conversations = [[{"role": "user", "content": r["text"]}] for r in records[:batch_size]]
    return tokenizer.apply_chat_template(conversations, add_generation_prompt=True, return_dict=True,
                                         return_tensors="pt", padding=True)
