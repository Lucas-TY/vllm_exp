#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any


def _extract_prompt(example: dict[str, Any]) -> str | None:
    # Common ShareGPT formats:
    # - {"conversations": [{"from": "human", "value": "..."}, ...]}
    conv = example.get("conversations")
    if isinstance(conv, list):
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("from", "")).lower()
            if role in ("human", "user"):
                val = turn.get("value")
                if isinstance(val, str) and val.strip():
                    return val.strip()
    # Fallback common fields
    for k in ("prompt", "instruction", "text", "question"):
        v = example.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            # e.g., MT-Bench: {"turns": ["...", "..."]}
            return v[0].strip() if v[0].strip() else None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="anon8231489123/ShareGPT_Vicuna_unfiltered",
        help="HF dataset name (default: ShareGPT Vicuna unfiltered).",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="Optional HF dataset config name (e.g., gsm8k: main).",
    )
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--min-chars", type=int, default=50)
    ap.add_argument("--max-chars", type=int, default=2000)
    ap.add_argument("--out", required=True, help="Output JSONL path.")
    ap.add_argument(
        "--prompt-key",
        default=None,
        help="Optional field name to force using as prompt (e.g., gsm8k: question).",
    )
    ap.add_argument("--prompt-prefix", default="", help="Prefix to add to prompt.")
    ap.add_argument("--prompt-suffix", default="", help="Suffix to add to prompt.")
    ap.add_argument(
        "--join-turns",
        action="store_true",
        default=False,
        help="If dataset has multi-turn 'turns', join all turns into one prompt.",
    )
    ap.add_argument(
        "--streaming",
        action="store_true",
        default=True,
        help="Use streaming mode to avoid full download (default: true).",
    )
    ap.add_argument(
        "--no-streaming",
        dest="streaming",
        action="store_false",
        help="Disable streaming mode.",
    )
    args = ap.parse_args()

    try:
        from datasets import load_dataset  # type: ignore
    except Exception as e:
        print(
            "[ERROR] Python package 'datasets' not available. Install it first: pip install datasets",
            file=sys.stderr,
        )
        print(f"[ERROR] Import error: {e}", file=sys.stderr)
        return 2

    rnd = random.Random(args.seed)

    if args.config:
        ds = load_dataset(args.dataset, args.config, split=args.split, streaming=args.streaming)
    else:
        ds = load_dataset(args.dataset, split=args.split, streaming=args.streaming)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept: list[str] = []
    for ex in ds:
        prompt = None
        if args.prompt_key:
            v = ex.get(args.prompt_key)
            if isinstance(v, str) and v.strip():
                prompt = v.strip()
            elif isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                prompt = v[0].strip() if v[0].strip() else None
        if args.join_turns and isinstance(ex.get("turns"), list):
            turns = [t for t in ex["turns"] if isinstance(t, str) and t.strip()]
            if turns:
                prompt = "\n".join(turns).strip()
        if prompt is None:
            prompt = _extract_prompt(ex)
        if prompt is None:
            continue

        prompt = f"{args.prompt_prefix}{prompt}{args.prompt_suffix}"
        n = len(prompt)
        if n < args.min_chars or n > args.max_chars:
            continue
        kept.append(prompt)
        if len(kept) >= args.limit:
            break

    if not kept:
        print("[ERROR] No prompts collected; check dataset/split/filters.", file=sys.stderr)
        return 2

    rnd.shuffle(kept)
    with out_path.open("w", encoding="utf-8") as f:
        for p in kept:
            f.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")

    print(f"[OK] Wrote {len(kept)} prompts to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
