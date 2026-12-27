#!/usr/bin/env python3
"""Measure single-request K=0 decode with a fixed output length and no prompt reuse."""
import argparse
import json
import threading

from bench_batch import PROMPTS, chat, engine_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.tokens < 2 or args.repeats < 1:
        parser.error("use at least two tokens and one repeat")
    engine = engine_info(args.port, min_steps=0, min_batch=1)
    print(json.dumps(dict(engine=engine, steps=0, **vars(args))), flush=True)
    references = {}
    for trial in range(-1, args.repeats):
        prompts = PROMPTS[:2]
        if trial >= 0 and trial % 2:
            prompts.reverse()
        for job in prompts:
            _, _, row, _ = chat(args.port, engine["model_id"], args.tokens,
                                threading.Barrier(1), job, steps=0)
            if row["cached"] or row["acceptance"]:
                raise RuntimeError("expected zero cache hits and MTP off, use --no-radix-cache")
            if row["finish"] != "length" or row["generated"] != args.tokens:
                raise RuntimeError("short generation, use a smaller fixed length")
            if row["sha256"] != references.setdefault(row["name"], row["sha256"]):
                raise RuntimeError("greedy output changed between repeats")
            print(json.dumps(dict(trial=trial, **row)), flush=True)


if __name__ == "__main__":
    main()
