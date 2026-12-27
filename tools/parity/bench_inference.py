#!/usr/bin/env python3
"""Sequential A/B workload for a dedicated ait-server on loopback. Emits JSON Lines."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from statistics import median


DECODE_CASES = {"greedy", "greedy_mtp", "penalty_mtp", "sample_mtp", "chinese_mtp", "numbers_mtp"}


def compare(before, after, allow_full_hits=False):
    def read(path):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        engine = records[0]["engine"]
        config = {k: engine[k] for k in ("model_id", "profile", "kv_mode", "engram_mode",
                                         "mtp_steps", "max_context", "max_batch_size")}
        samples = [r for r in records if "case" in r]
        rows = {(r["case"], r["trial"]): r for r in samples}
        repeats = sum(r["case"] == "cold" for r in samples)
        expected = {(name, -1) for name in DECODE_CASES} | {("penalty_reference", 0)}
        expected.update((name, i) for i in range(repeats)
                        for name in DECODE_CASES | {"cold", "warm"})
        if not repeats or rows.keys() != expected or len(rows) != len(samples):
            raise ValueError(f"{path}: missing or duplicated measurement")
        return config, rows

    config, a = read(before)
    other, b = read(after)
    if config != other or not a or a.keys() != b.keys():
        raise ValueError("different engine settings or incomplete A/B runs")
    full_hits = 0
    for key, row in a.items():
        for field in ("prompt", "generated", "cached", "mtp", "sha256"):
            if (allow_full_hits and field == "cached" and key[0] != "cold" and
                    row[field] < b[key][field] == row["prompt"]):
                full_hits += 1
                continue
            if row[field] != b[key][field]:
                raise ValueError(f"{key}: {field} differs")
    print(f'{config["profile"]} matched {len(a)} messages including warm-up')
    if full_hits:
        print(f"{full_hits} requests changed from partial/miss to full-prompt hits")
    for name in sorted({name for name, i in a if i >= 0}):
        field = {"cold": "prefill_tps", "warm": "ttft_ms"}.get(name, "decode_tps")
        keys = [key for key in a if key[0] == name and key[1] >= 0]
        old, new = (median(rows[key][field] for key in keys) for rows in (a, b))
        print(f"{name:18} {field:12} {old:9.2f} -> {new:9.2f} ({new/old - 1:+.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--lines", type=int, default=175)
    parser.add_argument("--check-benchmark", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "OPT"),
                        help="compare two saved JSONL files offline")
    parser.add_argument("--allow-full-hits", action="store_true",
                        help="compare with a full-prompt cache, still require exact responses and cold misses")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare, allow_full_hits=args.allow_full_hits)
        return
    if args.repeats < 1 or args.tokens < 2 or args.lines < 10:
        parser.error("need positive repeats, at least 2 output tokens and 10 input lines")
    base = f"http://127.0.0.1:{args.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        with opener.open(req, timeout=120) as response:
            return json.load(response)

    engine = api("/api/telemetry")["engine"]
    if not engine["ready"] or engine["active_requests"] or engine["queued_requests"]:
        raise RuntimeError("benchmark requires an idle, ready instance")
    print(json.dumps({"engine": engine}), flush=True)
    k = engine["mtp_steps"]
    if k < 1:
        raise RuntimeError("enable MTP at server startup for the comparison")

    rows = []
    prompt = "Write a complete Python implementation of merge sort with tests and detailed comments."

    def chat(name, trial, text, n, steps, **params):
        body = dict(model=engine["model_id"], messages=[dict(role="user", content=text)],
                    max_tokens=n, stream=False, reasoning_effort="off",
                    seed=12345, temperature=0, mtp_steps=steps, top_k=20)
        body.update(params)
        start = time.perf_counter()
        response = api("/v1/chat/completions", body)
        wall = (time.perf_counter() - start) * 1000
        usage = response["usage"]
        metrics = response["ait_metrics"]
        total = usage["prompt_tokens"]
        cached = usage["prompt_cache_hit_tokens"]
        ttft = metrics["ttft_ms"]
        message = response["choices"][0]["message"]
        digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
        expected = 1000 * (total - cached) / ttft
        if args.check_benchmark and abs(metrics["prefill_tps"] - expected) > 0.001:
            raise RuntimeError("chat prefill rate includes cached tokens")
        row = dict(case=name, trial=trial, prompt=total, cached=cached,
                   generated=usage["completion_tokens"], mtp=steps, ttft_ms=ttft,
                   prefill_tps=expected, acceptance=metrics["mtp_accept_rate"],
                   decode_tps=metrics["decode_tps"], wall_ms=wall, sha256=digest)
        if name in ("cold", "warm"):
            row["label"] = (message.get("content") or "").strip()
        print(json.dumps(row), flush=True)
        if trial >= 0:
            rows.append(row)
        return row

    penalties = dict(presence_penalty=1.5, frequency_penalty=0.1, repetition_penalty=1.05)
    cases = [("greedy", 0, {}), ("greedy_mtp", k, {}),
             ("penalty_mtp", k, penalties),
             ("sample_mtp", k, dict(temperature=0.7, top_p=0.8, presence_penalty=1.5)),
             ("chinese_mtp", k, {}), ("numbers_mtp", k, {})]
    prompts = {
        "chinese_mtp": "请用中文详细描述为什么月球总是用同一面朝向地球，并介绍月食的形成过程。",
        "numbers_mtp": "List the numbers 1 to 200, one number per line.",
    }
    for name, steps, params in cases:
        chat(name, -1, prompts.get(name, prompt), min(48, args.tokens), steps, **params)
    for i in range(args.repeats):
        hashes = {}
        for name, steps, params in cases:
            result = chat(name, i, prompts.get(name, prompt), args.tokens, steps, **params)
            hashes[name] = result["sha256"]
            if result["generated"] != args.tokens:
                raise RuntimeError("decode stopped early, choose a smaller --tokens value")
        if i == 0:
            reference = chat("penalty_reference", i, prompt, args.tokens, 0, **penalties)
        if hashes["greedy"] != hashes["greedy_mtp"] or hashes["penalty_mtp"] != reference["sha256"]:
            raise RuntimeError("greedy output differs with MTP enabled")
        # Different first line per trial. An exact repeat immediately follows.
        text = f"Trial {i}. Find the special label in this inventory.\n"
        for j in range(args.lines):
            if j == args.lines // 2:
                text += "The special label is ORCHID.\n"
            text += f"Batch {j}: warehouse {(j * 31) % 157} shipped {j * 7 + 13} blue cartons on route {j % 7}.\n"
        text += "Return just the special label."
        cold = chat("cold", i, text, 8, k)
        warm = chat("warm", i, text, 8, k)
        if cold["cached"] or warm["cached"] < cold["prompt"] - 10:
            raise RuntimeError("expected a fresh cache, followed by a prefix hit")
        if cold["sha256"] != warm["sha256"] or cold["label"] != "ORCHID":
            raise RuntimeError("cold or warm label recall failed")

    for name in sorted({r["case"] for r in rows}):
        group = [r for r in rows if r["case"] == name]
        print(json.dumps(dict(median=name, **{
            key: median(r[key] for r in group)
            for key in ("prompt", "cached", "ttft_ms", "prefill_tps", "decode_tps", "wall_ms")
        })), flush=True)

    if args.check_benchmark:
        for kind, steps in [("prefill", 0), ("prefill", 0), ("decode", k), ("decode", 0)]:
            ack = api("/api/benchmark", dict(type=kind, prompt_len=512, gen_len=16,
                                             profile=engine["profile"], mtp_steps=steps))
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                data = api("/api/benchmark/" + ack["run_id"])
                if data["status"] not in ("running", "pending"):
                    break
                time.sleep(0.1)
            print(json.dumps({"benchmark": data}), flush=True)
            if data["status"] != "completed" or data["mtp_steps"] != steps:
                raise RuntimeError("benchmark failed or ignored requested MTP steps")
            hits = data["prefix_cache_hit_tokens"]
            expected = 1000 * (data["prompt_len"] - hits) / data["ttft_ms"]
            if abs(expected - data["prefill_tps"]) > 0.001:
                raise RuntimeError("benchmark counted cached tokens as prefill")
            if (kind == "prefill" and hits) or (kind == "decode" and not steps and not hits):
                raise RuntimeError("unexpected benchmark cache hit count")
            if steps == 0 and data["mtp_accept_rate"] != 0:
                raise RuntimeError("MTP statistics leaked from another request")


if __name__ == "__main__":
    main()
