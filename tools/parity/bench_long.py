#!/usr/bin/env python3
"""Full model long-context benchmark. Use a dedicated server with --no-radix-cache.

Prepare synthetic single-turn prompts before reserving the GPUs. The native
tokenizer counts the chat template too. On replay, check the server's actual
usage and a unique label halfway through the prompt, then report SSE timings.
Pass --reference to require the exact same generated message across runs.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import time

from bench_batch import engine_info


def fixture(counter, target):
    if target < 1024:
        raise ValueError("expected at least 1024 input tokens")
    code = f"ORCHID-{(target * 37) % 9973:04}-CEDAR"
    intro = ("The following is a warehouse ledger. Exactly one line contains a retrieval label. "
             "Remember the whole label, including digits and dashes.\n")
    ending = ("\nWhat is the retrieval label? Print it exactly on its own line. "
              "Then list all integers from 1 to 100, one per line, without skipping any.")
    colors = ("red", "blue", "green", "purple", "orange", "white", "gray")
    rows = [f"Depot {i:05} stores {colors[i % 7]} boxes in aisle {i % 97:02}.\n"
            for i in range(target // 8)]

    def make(n, pad):
        return (intro + "".join(rows[:n // 2]) + f"Retrieval label = {code}\n"
                + "".join(rows[n // 2:n]) + "Stock:" + " blue" * pad + ending)

    # Calibrate row length against this tokenizer, then fill the few residual tokens.
    lo, hi = 0, len(rows)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if counter(make(mid, 0)) <= target:
            lo = mid
        else:
            hi = mid
    pad = target - counter(make(lo, 0))
    if not 0 <= pad < 64:
        raise RuntimeError(f"unexpected tokenizer padding {pad}")
    prompt = make(lo, pad)
    if counter(prompt) != target or prompt.count(code) != 1:
        raise RuntimeError("incorrect length or duplicate retrieval label")
    return dict(prompt=prompt, target=target, label=code, ledger_rows=lo)


def prepare(args):
    args.fixtures.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([args.counter, args.tokenizer], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        def count(text):
            print(json.dumps(text), file=proc.stdin, flush=True)
            return int(proc.stdout.readline())

        for target in args.lengths:
            data = fixture(count, target)
            path = args.fixtures / f"ledger-{target}.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            print(f"Prepared {target} tokens in {path}", flush=True)
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("tokenizer failed")


def references(path, lengths):
    if not path:
        return {}
    rows = {}
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            n = row["target"]
            if n in rows:
                raise ValueError(f"duplicate reference length {n}")
            rows[n] = row
    for n in lengths:
        ref = rows.get(n)
        if not ref or not ref["valid"] or not ref["recall"] or ref["usage"]["prompt_cache_hit_tokens"]:
            raise ValueError(f"missing or invalid cold reference for {n} tokens")
    return rows


def run(args, data, engine, reference=None):
    prompt, target = data["prompt"], data["target"]
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    if reference is not None and (
            reference["prompt_sha256"] != prompt_sha or reference["label"] != data["label"]
            or reference["profile"] != engine["profile"] or reference["kv_mode"] != engine["kv_mode"]
            or reference["steps"] != 0 or reference["usage"]["completion_tokens"] != args.tokens):
        raise ValueError(f"reference has different input, model settings or output length at {target}")
    if engine["max_context"] < target + args.tokens:
        raise ValueError("request exceeds max_context including generated tokens")
    body = json.dumps(dict(model=engine["model_id"], messages=[dict(role="user", content=prompt)],
                           stream=True, stream_options=dict(include_usage=True),
                           temperature=0, mtp_steps=0, seed=12345, max_tokens=args.tokens,
                           reasoning_effort="off", enable_thinking=False)).encode()
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    text = []
    first = finish = metrics = usage = None
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(512)!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
                metrics = event["ait_metrics"]
            for choice in event["choices"]:
                chunk = choice["delta"].get("content")
                if chunk:
                    first = first or time.perf_counter()
                    text.append(chunk)
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("incomplete stream")
        end = time.perf_counter()
    finally:
        conn.close()
    if not (usage and metrics and first and finish):
        raise RuntimeError("missing content, finish reason or final metrics")
    answer = "".join(text)
    valid = (usage["prompt_tokens"] == target and usage["prompt_cache_hit_tokens"] == 0
             and usage["completion_tokens"] == args.tokens and finish == "length")
    recall = data["label"] in answer
    row = dict(profile=engine["profile"], kv_mode=engine["kv_mode"], steps=0,
               target=target, rows=data["ledger_rows"], max_context=engine["max_context"],
               prompt_sha256=prompt_sha, response_sha256=hashlib.sha256(answer.encode()).hexdigest(),
               label=data["label"], recall=recall, valid=valid,
               first_content_ms=1000 * (first - start), wall_ms=1000 * (end - start),
               finish=finish, usage=usage, metrics=metrics)
    if reference is not None:
        row["exact"] = row["response_sha256"] == reference["response_sha256"]
    print(json.dumps(row), flush=True)
    return valid and recall and row.get("exact", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counter", type=Path, default=Path("build/tests/ait_chat_tokens"))
    parser.add_argument("--tokenizer", type=Path, help="prepare fixtures only, using this directory")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="compare each answer with a prior cold JSONL run")
    parser.add_argument("--lengths", type=int, nargs="+", default=[131072, 262080])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.tokenizer:
        if args.reference:
            parser.error("--reference is for replay, not fixture preparation")
        prepare(args)
        return
    refs = references(args.reference, args.lengths)
    failed = 0
    for target in args.lengths:
        data = json.loads((args.fixtures / f"ledger-{target}.json").read_text(encoding="utf-8"))
        if data["target"] != target:
            raise ValueError("fixture length mismatch")
        engine = engine_info(args.port, min_steps=0, min_batch=1)
        failed += int(not run(args, data, engine, refs.get(target)))
    if failed:
        raise SystemExit(f"{failed} length, cache, recall or response checks failed")


if __name__ == "__main__":
    main()
