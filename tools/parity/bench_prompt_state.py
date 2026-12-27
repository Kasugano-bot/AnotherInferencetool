#!/usr/bin/env python3
"""Exercise exact prompt reuse, changed sampling, slot isolation and radix fallback."""
import argparse
import concurrent.futures
import json
import threading

from bench_batch import PROMPTS, chat, engine_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--lengths", nargs="+", type=int, default=[0, 9216, 32768],
                        help="approximate filler lengths, actual counts come from the server")
    parser.add_argument("--tag", default="Cache check")
    parser.add_argument("--require-full-hits", action="store_true")
    parser.add_argument("--cold-only", action="store_true",
                        help="collect greedy, seeded and draft references on a cache-disabled server")
    args = parser.parse_args()
    if args.tokens < 2 or min(args.lengths) < 0:
        parser.error("use non-negative lengths and at least two output tokens")
    if args.cold_only and args.require_full_hits:
        parser.error("--cold-only requires a cache-disabled server")
    engine = engine_info(args.port)
    print(json.dumps(dict(engine=engine, **vars(args))), flush=True)
    for trial, length in enumerate(args.lengths):
        prefix = f"{args.tag} {trial}. Ignore the following filler.\n" + " red blue green" * (length // 3)
        prompt = prefix + "\n\n" + PROMPTS[0][1]

        def measure(case, k=0, seed=None, barrier=None, other=False):
            job = (case, f"Separate task {trial}. " + PROMPTS[3][1] if other else prompt)
            _, _, row, _ = chat(args.port, engine["model_id"], args.tokens,
                                barrier or threading.Barrier(1), job, k,
                                temperature=0.7 if seed is not None else 0,
                                seed=seed if seed is not None else 12345, timeout=180)
            print(json.dumps(dict(trial=trial, steps=k, seed=seed, **row)), flush=True)
            if row["generated"] != args.tokens or row["second_content_ms"] is None:
                raise ValueError(f"incomplete generation for {case}")
            return row

        def same(ref, row, full=True):
            if any(ref[key] != row[key] for key in ("prompt", "sha256", "finish", "generated")):
                raise ValueError(f'{row["name"]} differs from {ref["name"]}')
            if full and args.require_full_hits and row["cached"] != row["prompt"]:
                raise ValueError(f'{row["name"]} did not reuse the entire prompt')

        cold = measure("cold")
        if cold["cached"]:
            raise ValueError("use a fresh cache or change --tag")
        if args.cold_only:
            sampled = measure("resample", seed=8765)
            draft = measure("enable_draft", 4)
            if sampled["cached"] or draft["cached"]:
                raise ValueError("use --no-radix-cache for cold references")
            same(cold, draft, full=False)
            continue
        same(cold, measure("repeat"))
        # A different seed must be applied to raw logits. Check both against
        # a separately restored request after an intervening prompt.
        sampled = measure("resample", seed=8765)
        measure("displace", other=True)
        same(sampled, measure("restored_sample", seed=8765), full=False)
        same(cold, measure("restored_greedy"))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            barrier = threading.Barrier(2)
            a = pool.submit(measure, "concurrent_greedy", 0, None, barrier)
            b = pool.submit(measure, "concurrent_sample", 0, 8765, barrier)
            same(cold, a.result())
            same(sampled, b.result())
        # Draft state is absent on a K=0 miss. A K=4 hit requires it.
        draft = measure("enable_draft", 4)
        same(cold, draft, full=False)
        same(draft, measure("repeat_draft", 4))
        same(cold, measure("disable_draft"), full=False)


if __name__ == "__main__":
    main()
