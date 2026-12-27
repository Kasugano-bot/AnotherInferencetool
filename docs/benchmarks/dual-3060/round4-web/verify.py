#!/usr/bin/env python3
"""Recompute UI medians, match pairs and check long responses against the cold engine runs."""
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
COLD = HERE.parent / "round4-reuse"
BUILDS = {"before": "index-D75MN82m.js", "after": "index-7aHaR7XD.js"}
SHORT = "List the integers from 1 to 100, one per line, without skipping any."


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(name, root=HERE):
    return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))


def med(rows, *keys):
    return " ".join(f"{key}={median(r[key] for r in rows):.2f}" for key in keys)


def verify_ui(refs):
    rows = read("playground")
    check(len(rows) == 72, "request count")
    for scenario, length in (("cold", 52), ("hot", 43), ("131072", 131072), ("262080", 262080)):
        cases = [r for r in rows if r["scenario"] == scenario]
        check([r["order"] for r in cases] == list(range(-2, 16)), scenario)
        for r in cases:
            order = r["order"]
            short = length < 100
            cold = scenario == "cold"
            before = order == -2 if order < 0 else (order % 4 in (0, 3)) != (cold and order >= 8)
            label = f"{scenario}/{order}"
            check(r["variant"] == ("before" if before else "after"), label)
            check(r["bundle"] == BUILDS[r["variant"]], label)
            check(r["status"] == 200 and r["finish"] == "length" and r["done"], label)
            check(r["prompt_tokens"] == length and r["generated"] == 64, label)
            check(all(r[k] for k in ("visible", "text_equal", "raw_equal", "metrics")), label)
            check(r["expanded"] == r["gzip"] == (not short and not before), label)
            check(r["first_metric"] == (not before), label)
            check(0 < r["submit_ms"] <= r["dom_ms"] <= r["frame_ms"] < r["end_ms"], label)
            check(0 <= r["cached"] <= length and r["decode_tps"] > 0 and r["ttft_ms"] >= 0, label)
            check(len(bytes.fromhex(r["sha256"])) == 32, label)
            if order >= 0:
                check(r["cached"] == (0 if cold else length), label)
                check(r["idx"] == (order % 8 if cold else order // 2), label)
            if short:
                ticket = 673800 + (order if order < 0 else order % 8)
                prompt = (f"Ticket {ticket}. " if cold else "") + SHORT
                check(r["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest(), label)
            else:
                check(all(r[k] == refs[length][k] for k in ("sha256", "prompt_sha256")), label)
        for idx in range(8):
            pair = [r for r in cases if r["idx"] == idx]
            check(len(pair) == 2 and {r["variant"] for r in pair} == set(BUILDS), scenario)
            for key in ("prompt_sha256", "sha256"):
                check(pair[0][key] == pair[1][key], f"{scenario} {idx} {key}")
        for version in BUILDS:
            group = [r for r in cases if r["variant"] == version and r["order"] >= 0]
            print(scenario, version, med(group, "submit_ms", "dom_ms", "frame_ms", "end_ms",
                                        "ttft_ms", "bytes"))


def verify_upload(refs):
    for name, pairs in (("upload-node", 5), ("upload-chrome", 8)):
        rows = read(name)
        check(len(rows) == 4 * (pairs + 1), name)
        for n, ref in refs.items():
            group = [r for r in rows if r["n"] == n]
            order = [(-2, False), (-1, True)]
            for i in range(pairs):
                order.extend([(i, bool(i % 2)), (i, not bool(i % 2))])
            check([(r["idx"], r["gzip"]) for r in group] == order, name)
            for r in group:
                check(r["sha256"] == ref["sha256"] and r["generated"] == 64 and r["finish"] == "length", name)
                check(0 <= r["cached"] <= n and (r["idx"] < 0 or r["cached"] == n), name)
                check(0 < r["first_ms"] <= r["second_ms"] <= r["wall_ms"], name)
                check(0 < r["bytes"] <= r["raw"] and (r["bytes"] < r["raw"]) == r["gzip"], name)
                if name == "upload-chrome":
                    check(r["prompt_tokens"] == n and r["done"], name)
            for gz in (False, True):
                data = [r for r in group if r["idx"] >= 0 and r["gzip"] == gz]
                print(name, n, "gzip" if gz else "plain", med(data, "first_ms", "compress_ms", "bytes"))


def verify_navigation():
    for version in BUILDS:
        rows = read("nav-" + version)
        check([r["i"] for r in rows] == list(range(12)), version)
        check(all(r["ready"] and r["bundle"] == BUILDS[version] and
                  0 < r["health_ms"] < r["total_ms"] for r in rows), version)
        check(all(0 < r["streams"] <= r["peak"] for r in rows), version)
        if version == "after":
            check(all(r["peak"] == 1 for r in rows), version)
        print(version, "peak streams", max(r["peak"] for r in rows),
              "max health ms", round(max(r["health_ms"] for r in rows), 2))


if __name__ == "__main__":
    references = {n: read(f"cold.{size}k.k0", COLD)[0] for n, size in ((131072, 128), (262080, 256))}
    verify_ui(references)
    verify_upload(references)
    verify_navigation()
    print("Verified 72 Playground responses, 60 transport responses and 24 navigations.")
