#!/usr/bin/env python3
"""Check distinct or repeated prompts against solo references in a wide batch."""
import argparse
import concurrent.futures
import json
import threading

from bench_batch import PROMPTS, chat, engine_info


def mixed_sampling(index):
    variants = (
        dict(temperature=0),
        dict(temperature=0.85, top_k=1, presence_penalty=0),
        dict(temperature=0, frequency_penalty=0.25, repetition_penalty=1.08),
        dict(temperature=0.65, top_k=16, presence_penalty=0.5),
    )
    return dict(seed=1771 + index, **variants[index % len(variants)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 8, 10, 16])
    parser.add_argument("--steps", type=int, nargs="+", choices=(0, 4), default=[0, 4])
    parser.add_argument("--stagger-ms", type=int, default=0)
    parser.add_argument("--repeat-prompts", action="store_true",
                        help="reuse the four original prompts, with one reference per stream")
    parser.add_argument("--mixed-sampling", action="store_true",
                        help="mix greedy, top-1, penalties and seeded stochastic requests")
    args = parser.parse_args()
    engine = engine_info(args.port, min_steps=max(args.steps), min_batch=max(args.sizes))
    if min(args.sizes) < 2 or max(args.sizes) > engine["max_batch_size"] or args.tokens < 2:
        parser.error("use valid batch sizes and at least two tokens")
    print(json.dumps(dict(engine=engine, **vars(args))), flush=True)
    jobs = [(f"{name}-{i}", prompt if args.repeat_prompts else f"Task {i}. " + prompt)
            for i in range(max(args.sizes)) for name, prompt in [PROMPTS[i % 4]]]
    params = {job[0]: mixed_sampling(i) if args.mixed_sampling else {}
              for i, job in enumerate(jobs)}
    refs = {}
    mismatches = 0

    def group(items, steps, pool):
        nonlocal mismatches
        bar = threading.Barrier(len(items))
        futures = [pool.submit(chat, args.port, engine["model_id"], args.tokens, bar, job,
                               steps, args.stagger_ms * i, **params[job[0]])
                   for i, job in enumerate(items)]
        responses = [f.result() for f in futures]
        wall = max(a[1] for a in responses) - min(a[0] for a in responses)
        messages = []
        for start, end, row, _ in responses:
            if row["generated"] != args.tokens or row["finish"] != "length":
                raise ValueError(f"{row['name']} incomplete response")
            if len(items) == 1:
                refs[row["name"]] = row["sha256"]
            exact = row["sha256"] == refs[row["name"]]
            mismatches += int(not exact)
            messages.append(dict(exact=exact, **row))
        print(json.dumps(dict(batch=len(items), steps=steps, wall_ms=wall * 1000,
                              group_tps=len(items) * args.tokens / wall, messages=messages)), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(args.sizes)) as pool:
        for steps in args.steps:
            # Greedy output must also match K=0. In stochastic mode a
            # speculative rejection consumes different random draws.
            if args.mixed_sampling or not refs:
                for job in jobs:
                    group([job], steps if args.mixed_sampling else 0, pool)
            for n in args.sizes:
                group(jobs[:n], steps, pool)
    if mismatches:
        raise SystemExit(f"{mismatches} response(s) differ from their solo reference")


if __name__ == "__main__":
    main()
