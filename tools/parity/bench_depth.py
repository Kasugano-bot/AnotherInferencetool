#!/usr/bin/env python3
"""Exercise all greedy verification depths, switching between full logits and CPU merging."""
import argparse
import json
import threading

from bench_batch import PROMPTS, chat, engine_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("at least two tokens required")
    engine = engine_info(args.port)
    print(json.dumps(dict(engine=engine, **vars(args))), flush=True)
    variants = [
        ("greedy", {}),
        ("penalty", dict(frequency_penalty=0.25, repetition_penalty=1.08)),
        ("top1", dict(temperature=0.75, top_k=1, presence_penalty=0)),
        # With thinking off and positive temperature the server applies
        # a presence penalty unless explicitly overridden. Keep its own K=0 result.
        ("top1-default", dict(temperature=0.75, top_k=1)),
    ]
    failed = 0
    for job in PROMPTS[:2]:
        references = {}
        for steps in (0, 4, 1, 3, 2, 4):
            for mode, params in variants:
                _, _, row, _ = chat(args.port, engine["model_id"], args.tokens, threading.Barrier(1),
                                    job, steps, **params)
                if row["cached"] or row["finish"] != "length" or row["generated"] != args.tokens:
                    raise RuntimeError("requires cold, full-length generations")
                key = "greedy" if mode == "top1" else mode
                if not steps and mode == key:
                    references[key] = row["sha256"]
                exact = references[key] == row["sha256"]
                failed += int(not exact)
                print(json.dumps(dict(mode=mode, steps=steps, exact=exact, **row)), flush=True)
    if failed:
        raise SystemExit(f"{failed} outputs differ from their K=0 reference")


if __name__ == "__main__":
    main()
