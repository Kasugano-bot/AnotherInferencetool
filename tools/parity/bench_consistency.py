#!/usr/bin/env python3
"""Compare concurrent SSE responses with each prompt decoded alone.

Use a dedicated loopback server with --no-radix-cache. A warm prompt can
otherwise mask differences between the prefill paths. Only synthetic prompts
are used and no generated text is stored.
"""
import argparse
import concurrent.futures
import json
import threading

from bench_batch import PROMPTS, chat, engine_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--steps", nargs="+", type=int, choices=range(5), default=[0, 4])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stagger-ms", type=int, default=10)
    parser.add_argument("--wide", action="store_true", help="also test 5, 8 and 16 interleaved slots")
    parser.add_argument("--temperature", type=float, default=0,
                        help="positive values use a fixed seed with a solo reference per MTP setting")
    args = parser.parse_args()
    if args.tokens < 2 or args.repeats < 1 or args.stagger_ms < 0:
        parser.error("use at least two tokens, one repeat and a non-negative delay")
    engine = engine_info(args.port)
    print(json.dumps(dict(engine=engine, **vars(args))), flush=True)
    jobs = PROMPTS + [("colors", "Sample 0. Input colors\n" + "red blue green white black " * 196
                       + "\nWrite a complete Python word counter with explanations and tests.")]
    if args.wide and engine["max_batch_size"] < 16:
        parser.error("--wide requires --max-batch-size 16")
    if args.temperature < 0:
        parser.error("temperature must be non-negative")
    references = {}
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16 if args.wide else 4) as pool:
        def group(case, ids, steps, trial):
            nonlocal failures
            barrier = threading.Barrier(len(ids))
            calls = [pool.submit(chat, args.port, engine["model_id"], args.tokens, barrier, jobs[i],
                                 steps, j * args.stagger_ms, args.temperature) for j, i in enumerate(ids)]
            responses = [f.result() for f in calls]
            wall = max(row[1] for row in responses) - min(row[0] for row in responses)
            for index, (_, _, row, content) in enumerate(responses):
                if row["cached"] or row["generated"] != args.tokens:
                    raise ValueError("use --no-radix-cache and a shorter generation if needed")
                key = (row["name"], steps if args.temperature else 0)
                if case == "solo":
                    references[key] = (row["sha256"], content)
                ref, text = references[key]
                ok = ref == row["sha256"]
                failures += int(not ok)
                offset = None
                if not ok:
                    offset = next((i for i, (a, b) in enumerate(zip(text, content)) if a != b),
                                  min(len(text), len(content)))
                print(json.dumps(dict(case=case, trial=trial, index=index, steps=steps, exact=ok,
                                      reference=ref, first_difference=offset,
                                      group_tps=len(ids) * args.tokens / wall, **row)), flush=True)

        for k in (args.steps if args.temperature else [0]):
            for i in range(len(jobs)):
                group("solo", [i], k, 0)
        for trial in range(args.repeats):
            for k in args.steps:
                for case, ids in (("b2", [0, 1]), ("b3", [2, 3, 1]), ("b4", [0, 1, 2, 3]),
                                  ("short_first", [1, 4]), ("long_first", [4, 1])):
                    if trial % 2 and case.startswith("b"):
                        ids.reverse()
                    group(case, ids, k, trial)
                if args.wide:
                    for n in (5, 8, 16):
                        group(f"b{n}", [(i + trial) % 4 for i in range(n)], k, trial)
    if failures:
        raise SystemExit(f"{failures} streamed messages differ from their solo reference")


if __name__ == "__main__":
    main()
