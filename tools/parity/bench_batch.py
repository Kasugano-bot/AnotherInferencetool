#!/usr/bin/env python3
"""Concurrent OpenAI SSE workload for one dedicated loopback ait-server. Emits JSON Lines."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import threading
import time
from pathlib import Path
from statistics import median


PROMPTS = [
    ("python", "Write a Python merge sort with detailed comments and five unit tests."),
    ("moon", "请用中文写一篇八百字的科普文章，解释月相变化和月食的成因。"),
    ("cpp", "Implement an LRU cache in C++20 with comments, examples and tests."),
    ("rain", "用中文详细说明雨水如何从海洋到达山林，分十个步骤介绍水循环。"),
]


def engine_info(port, *, min_steps=4, min_batch=4):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/api/telemetry")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"telemetry HTTP {response.status}")
        engine = json.load(response)["engine"]
    finally:
        conn.close()
    if not engine["ready"] or engine["active_requests"] or engine["queued_requests"]:
        raise RuntimeError("benchmark requires an idle, ready instance")
    if engine["mtp_steps"] < min_steps or engine["max_batch_size"] < min_batch:
        raise RuntimeError(f"benchmark requires at least --mtp-steps {min_steps} "
                           f"and --max-batch-size {min_batch}")
    return engine


def chat(port, model, tokens, barrier, job, steps=4, delay_ms=0, temperature=0, seed=12345,
         timeout=60, **sampling):
    name, prompt = job
    messages = [dict(role="user", content=prompt)] if isinstance(prompt, str) else prompt
    data = json.dumps(dict(model=model, messages=messages,
                           stream=True, stream_options=dict(include_usage=True),
                           max_tokens=tokens, temperature=temperature, mtp_steps=steps, seed=seed,
                           reasoning_effort="off", enable_thinking=False, **sampling)).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    content = []
    first = second = None
    usage = metrics = finish = None
    barrier.wait(timeout=10)
    if delay_ms:
        time.sleep(delay_ms / 1000)
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{name} HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"{name} stream failed")
            if event.get("usage"):
                usage = event["usage"]
                metrics = event["ait_metrics"]
            for choice in event["choices"]:
                delta = choice["delta"]
                if delta.get("reasoning_content") or delta.get("tool_calls"):
                    raise RuntimeError(f"{name} expected plain text")
                if delta.get("content"):
                    if first is None:
                        first = time.perf_counter()
                    elif second is None:
                        second = time.perf_counter()
                    content.append(delta["content"])
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError(f"{name} incomplete SSE stream")
        end = time.perf_counter()
    finally:
        conn.close()
    if first is None or not usage or not metrics or not finish:
        raise RuntimeError(f"{name} missing content, finish reason or metrics")
    message = "".join(content).encode("utf-8")
    result = dict(name=name, prompt=usage["prompt_tokens"], cached=usage["prompt_cache_hit_tokens"],
                  generated=usage["completion_tokens"], finish=finish, bytes=len(message),
                  sha256=hashlib.sha256(message).hexdigest(), ttft_ms=metrics["ttft_ms"],
                  first_content_ms=1000 * (first - start), wall_ms=1000 * (end - start),
                  second_content_ms=1000 * (second - start) if second else None,
                  decode_tps=metrics["decode_tps"], acceptance=metrics["mtp_accept_rate"])
    return start, end, result, message.decode("utf-8")


def check_isolation(port):
    """Use disjoint labels and different lengths, including slot turnover."""
    engine = engine_info(port)
    labels = ["ALPHA", "BRAVO", "DELTA", "GAMMA"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for count, steps in [(1, 0), (2, 4), (4, 4), (4, 0), (4, None)]:
            gate = threading.Barrier(count)
            pending = []
            for i, label in enumerate(labels[:count]):
                expected = "\n".join(f"{j}. {label}" for j in range(1, 10 + 2 * i))
                prompt = ("Copy the following lines exactly, with no code fences, "
                          "explanation or additional lines.\n\n" + expected)
                k = steps if steps is not None else (4 if i % 2 else 0)
                future = pool.submit(chat, port, engine["model_id"], 120, gate, (label, prompt), k)
                pending.append((expected, k, future))
            for expected, k, future in pending:
                _, _, row, content = future.result()
                correct = content.strip() == expected
                print(json.dumps(dict(batch=count, mtp=k, mode="mixed" if steps is None else "fixed",
                                      exact=correct, **row)), flush=True)
                if not correct:
                    raise ValueError(f"incorrect answer for {row['name']}: {content!r}")


def compare(before, after):
    cases = {"b1": 1, "b2": 2, "b4": 4, "mixed": 2}

    def read(path):
        header, *rows = map(json.loads, path.read_text().splitlines())
        config = {k: header["engine"][k] for k in ("model_id", "profile", "kv_mode", "engram_mode",
                                                  "mtp_steps", "max_context", "max_batch_size")}
        config.update(tokens=header["tokens"], repeats=header["repeats"],
                      steps=header.get("steps", 4), stagger_ms=header.get("stagger_ms", 0))
        expected = {(case, i) for case in cases for i in range(config["repeats"])}
        by_key = {(r["case"], r["trial"]): r for r in rows}
        if not expected or expected != by_key.keys() or len(rows) != len(expected):
            raise ValueError(f"{path}: missing or duplicated samples")
        for row in rows:
            n = cases[row["case"]]
            if (not row["valid"] or row["batch"] != n or len(row["messages"]) != n or
                    row["generated"] != n * config["tokens"] or
                    any(m["cached"] or m["generated"] != config["tokens"] for m in row["messages"])):
                raise ValueError(f"{path}: incomplete or cached requests")
        return config, by_key

    config, a = read(before)
    other, b = read(after)
    if config != other:
        raise ValueError("different engine settings or workloads")
    changed = []
    for key, row in a.items():
        for x, y in zip(row["messages"], b[key]["messages"]):
            if any(x[k] != y[k] for k in ("name", "prompt", "generated", "finish")):
                raise ValueError(f"{key}: request or finish mismatch")
            if x["sha256"] != y["sha256"]:
                changed.append((key, x["name"]))
    for case in cases:
        samples = [[r for k, r in rows.items() if k[0] == case] for rows in (a, b)]
        old, new = [median(r["aggregate_tps"] for r in group) for group in samples]
        # The first request in mixed groups is always the short prompt.
        x, y = [median(r["messages"][0]["first_content_ms"] for r in group) for group in samples]
        print(f"{case:5} total {old:7.2f} -> {new:7.2f} tok/s ({new / old - 1:+.1%}), "
              f"first request time to content {x:.2f} -> {y:.2f} ms")
    if changed:
        raise ValueError(f"output differences in {len(changed)} messages: {changed}")
    print(f"matched {sum(cases.values()) * config['repeats']} streamed messages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--steps", type=int, choices=range(5), default=4)
    parser.add_argument("--stagger-ms", type=int, default=0, help="space out arrivals in prompt order")
    parser.add_argument("--check-isolation", action="store_true",
                        help="check exact per-request answers under concurrent decoding with and without MTP")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "OPT"),
                        help="compare two saved JSONL files offline")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if args.check_isolation:
        check_isolation(args.port)
        return
    if not 1 <= args.port <= 65535 or args.repeats < 1 or args.tokens < 2 or args.stagger_ms < 0:
        parser.error("need a valid port, positive repeats and at least two output tokens")
    engine = engine_info(args.port)
    print(json.dumps(dict(engine=engine, tokens=args.tokens, repeats=args.repeats,
                          steps=args.steps, stagger_ms=args.stagger_ms)), flush=True)
    valid = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for trial in range(args.repeats):
            # Vary the first line to avoid a long prefix hit on the next trial.
            sample = str(trial) if args.steps == 4 else f"{trial}-{args.steps}"
            long_prompt = (f"Sample {sample}. Input colors\n" + "red blue green white black " * 196
                           + "\nWrite a complete Python word counter with explanations and tests.")
            groups = [(f"b{b}", PROMPTS[:b]) for b in (1, 2, 4)]
            groups.append(("mixed", [PROMPTS[1], ("colors", long_prompt)]))
            for case, jobs in groups:
                gate = threading.Barrier(len(jobs))
                requests = [pool.submit(chat, args.port, engine["model_id"], args.tokens, gate, job,
                                        args.steps, i * args.stagger_ms) for i, job in enumerate(jobs)]
                rows = [request.result() for request in requests]
                messages = [row[2] for row in rows]
                wall = max(row[1] for row in rows) - min(row[0] for row in rows)
                generated = sum(m["generated"] for m in messages)
                ok = all(m["generated"] == args.tokens and m["cached"] == 0 for m in messages)
                valid &= ok
                print(json.dumps(dict(case=case, trial=trial, batch=len(jobs), valid=ok,
                                      wall_ms=1000 * wall, generated=generated,
                                      aggregate_tps=generated / wall, messages=messages)), flush=True)
    if not valid:
        raise SystemExit("unexpected prefix hit or short completion, inspect invalid rows")


if __name__ == "__main__":
    main()
