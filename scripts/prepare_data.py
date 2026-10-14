"""
Build the two workload files used by the benchmarks (run once on a login node, needs internet).

    data/corpus.jsonl   long documents from four domains, for training-like forward passes
    data/prompts.jsonl  short instructions, for chat decoding

Domains are deliberately dissimilar (English prose, instructions, Python source, 20 languages) so
that per-domain expert usage and data-shard skew can be studied.
"""

import argparse
import glob
import json
import os
import random
import sysconfig

from datasets import load_dataset

DOC_CHARS = 8000  # comfortably more than 1024 tokens in every domain


def pack(pieces, docs_per_domain):
    """Concatenate short pieces into documents of at least DOC_CHARS characters."""
    docs, current = [], ""
    for piece in pieces:
        current += piece.strip() + "\n\n"
        if len(current) >= DOC_CHARS:
            docs.append(current)
            current = ""
            if len(docs) == docs_per_domain:
                break
    return docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--docs-per-domain", type=int, default=256)
    parser.add_argument("--num-prompts", type=int, default=512)
    args = parser.parse_args()
    rng = random.Random(0)

    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"]
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    langs = load_dataset("papluca/language-identification", split="train")["text"]
    code = []
    for path in sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py"))):
        with open(path, errors="ignore") as f:
            code.append(f.read())

    alpaca_rows = list(alpaca)
    rng.shuffle(alpaca_rows)
    langs = list(langs)
    rng.shuffle(langs)
    domains = {
        "wiki": pack((t for t in wiki if len(t) > 200), args.docs_per_domain),
        "instruct": pack((f"{r['instruction']}\n{r['input']}\n{r['output']}" for r in alpaca_rows),
                         args.docs_per_domain),
        "code": pack(code, args.docs_per_domain),
        "multilingual": pack(langs, args.docs_per_domain),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "corpus.jsonl"), "w") as f:
        for domain, docs in domains.items():
            print(f"{domain}: {len(docs)} documents")
            for doc in docs:
                f.write(json.dumps({"domain": domain, "text": doc}) + "\n")
    with open(os.path.join(args.out_dir, "prompts.jsonl"), "w") as f:
        for r in alpaca_rows[-args.num_prompts:]:
            f.write(json.dumps({"domain": "instruct", "text": f"{r['instruction']}\n{r['input']}".strip()}) + "\n")


if __name__ == "__main__":
    main()
