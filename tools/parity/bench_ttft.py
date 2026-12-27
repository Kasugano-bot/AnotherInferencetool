#!/usr/bin/env python3
"""Measure first and second visible SSE chunks on a fresh dedicated loopback server."""
import argparse
import concurrent.futures
import json
import statistics
import threading

from bench_batch import PROMPTS, chat, engine_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--require-full-hits", action="store_true")
    parser.add_argument("--stagger-ms", type=int, default=10)
    parser.add_argument("--mixed-only", action="store_true", help="run only the interleaved long/short trials")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--solo-mixed", action="store_true",
                      help="run just the long and short prompts in isolation on a fresh server")
    mode.add_argument("--mixed-reference", metavar="JSONL",
                      help="require the same per-request output as a --solo-mixed run")
    args = parser.parse_args()
    engine = engine_info(args.port)
    if not args.repeats > 0 or args.tokens < 2 or args.stagger_ms < 0:
        parser.error("use a positive repeat count, at least two tokens and non-negative stagger")
    if not (args.solo_mixed or args.mixed_only) and engine["total_requests"]:
        parser.error("use a freshly started process to measure the first request")
    references = {}
    if args.mixed_reference:
        with open(args.mixed_reference, encoding="utf-8") as f:
            header = json.loads(next(f))
            if not header.get("solo_mixed") or header["tokens"] != args.tokens or any(
                    header["engine"][k] != engine[k] for k in ("model_id", "profile")):
                parser.error("expected matching solo model, profile and generation length")
            for sample in map(json.loads, f):
                if "sha256" in sample:
                    references[sample["name"], sample["trial"]] = sample
    print(json.dumps(dict(engine=engine, **{**vars(args), "mixed_reference": bool(args.mixed_reference)})),
          flush=True)
    rows = []
    model = engine["model_id"]

    def measure(tag, i, prompt, steps, barrier=None, delay=0, temperature=0):
        _, _, row, _ = chat(args.port, model, args.tokens, barrier or threading.Barrier(1),
                            (tag, prompt), steps, delay, temperature)
        sample = dict(trial=i, steps=steps, **row)
        if args.mixed_reference and tag.startswith("mixed_"):
            ref = references[tag, i]
            sample["exact"] = all(row[k] == ref[k] for k in ("sha256", "prompt", "generated", "finish"))
            if row["cached"] or ref["cached"]:
                raise ValueError("expected cache misses for mixed and reference prompts")
        print(json.dumps(sample), flush=True)
        if row["generated"] != args.tokens or row["second_content_ms"] is None:
            raise ValueError(f"incomplete generation for {tag}")
        return sample

    def repeat(tag, i, prompt, steps=0, temperature=0):
        cold = measure(tag, i, prompt, steps, temperature=temperature)
        hot = measure(tag + "_hit", i, prompt, steps, temperature=temperature)
        if cold["cached"] or cold["sha256"] != hot["sha256"]:
            raise ValueError(f"unexpected cache state or inconsistent response for {tag}")
        if args.require_full_hits and hot["cached"] != cold["prompt"]:
            raise ValueError(f"expected the entire prompt to be reused for {tag}")
        rows.extend((cold, hot))

    if not args.solo_mixed and not args.mixed_only:
        rows.append(measure("startup", 0, PROMPTS[0][1], 0))
    for i in range(args.repeats):
        long = f"Sequence {i}.\n" + " apple cherry plum" * 670 + "\n" + PROMPTS[2][1]
        short = f"Request {i}. " + PROMPTS[3][1]
        if args.solo_mixed:
            rows.append(measure("mixed_short", i, short, 0))
            rows.append(measure("mixed_long", i, long, 0))
            if any(r["cached"] for r in rows[-2:]):
                raise ValueError("use a fresh server so all --solo-mixed prompts miss the cache")
            continue
        if not args.mixed_only:
            repeat("short", i, f"Case {i}. " + PROMPTS[0][1])
            repeat("zh", i, f"题目 {i}。" + PROMPTS[1][1], 4)
            repeat("sample", i, f"Trial {i}. " + PROMPTS[2][1], 4, 0.7)
            repeat("medium", i, f"Warehouse {i}.\n" + "red blue green white black " * 196
                   + "\nWrite a complete Python word counter with explanations and tests.", 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            barrier = threading.Barrier(2)
            futures = [pool.submit(measure, "mixed_long", i, long, 0, barrier),
                       pool.submit(measure, "mixed_short", i, short, 0, barrier, args.stagger_ms)]
            rows.extend(f.result() for f in futures)
    for tag in sorted({r["name"] for r in rows}):
        group = [r for r in rows if r["name"] == tag]
        print(json.dumps(dict(median=tag, **{
            key: statistics.median(r[key] for r in group)
            for key in ("prompt", "cached", "ttft_ms", "first_content_ms",
                        "second_content_ms", "wall_ms")
        })), flush=True)
    if any(not row.get("exact", True) for row in rows):
        raise SystemExit("mixed responses differ from isolated responses")


if __name__ == "__main__":
    main()
