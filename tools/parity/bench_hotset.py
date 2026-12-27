#!/usr/bin/env python3
"""Compare alternating and concurrent exact prompt requests against individual cold outputs."""
import argparse
import concurrent.futures
import json
import threading

from bench_batch import PROMPTS, chat, engine_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--lengths", type=int, nargs="+", default=[0, 1024])
    parser.add_argument("--steps", type=int, choices=[0, 4], default=0)
    parser.add_argument("--require-slots", type=int, choices=range(5), default=0)
    parser.add_argument("--tag", default="Alternating tasks")
    args = parser.parse_args()
    if args.tokens < 2 or min(args.lengths) < 0:
        parser.error("use non-negative lengths and at least two output tokens")
    engine = engine_info(args.port)
    print(json.dumps(dict(engine=engine, **vars(args))), flush=True)
    for trial, length in enumerate(args.lengths):
        cold = {}
        recent = []

        def ask(i, gate=None):
            name, prompt = PROMPTS[i] if i < 4 else ("other", PROMPTS[0][1])
            text = f"{args.tag} {trial}-{i}.\n" + " red blue green" * (length // 3) + "\n" + prompt
            return chat(args.port, engine["model_id"], args.tokens, gate or threading.Barrier(1),
                        (name, text), args.steps)[2]

        def check(i, row, batch=False):
            distance = recent.index(i) + 1 if i in recent else 0
            print(json.dumps(dict(trial=trial, batch=batch, distance=distance, **row)), flush=True)
            if row["generated"] != args.tokens or row["second_content_ms"] is None:
                raise ValueError(f"incomplete response for {i}")
            if not distance:
                if row["cached"]:
                    raise ValueError("use a clean cache or another --tag")
                cold[i] = row
            elif any(cold[i][k] != row[k] for k in ("prompt", "sha256", "finish", "generated")):
                raise ValueError(f"output mismatch for {i}")
            # Requests are admitted in an unspecified order. A smaller cache
            # can evict an old entry before its owner is admitted.
            must_hit = (args.require_slots >= 4 if batch else 0 < distance <= args.require_slots)
            if must_hit and row["cached"] != row["prompt"]:
                raise ValueError(f"expected full hit for {i} at LRU distance {distance}")
            if not batch:
                if distance:
                    recent.remove(i)
                recent.insert(0, i)

        # Increase reuse distance, then overflow the four-entry cache.
        for i in (0, 0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 0, 3, 1, 2):
            check(i, ask(i))
        # The last four keys are distinct. Restore them concurrently,
        # then revisit the key that fell out of the working set.
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            gate = threading.Barrier(4)
            jobs = [(i, pool.submit(ask, i, gate)) for i in recent[:4]]
            for i, job in jobs:
                check(i, job.result(), True)
        check(4, ask(4))


if __name__ == "__main__":
    main()
