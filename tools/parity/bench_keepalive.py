#!/usr/bin/env python3
"""Measure short SSE requests over fresh and reused HTTP/1.1 TCP connections."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import time
from contextlib import ExitStack


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def connect(args):
    return http.client.HTTPConnection(args.host, args.port, timeout=90)


def generate(conn, model, prompt, tokens, stream=True, reuse=True, steps=0):
    body = json.dumps(dict(model=model, messages=[dict(role="user", content=prompt)],
                           temperature=0, seed=12345, mtp_steps=steps, enable_thinking=False,
                           reasoning_effort="off", stream=stream, max_tokens=tokens,
                           stream_options=dict(include_usage=True))).encode()
    headers = {"Content-Type": "application/json", "Connection": "keep-alive" if reuse else "close"}
    sock = conn.sock
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, headers)
    response = conn.getresponse()
    require(response.status == 200, f"HTTP {response.status}")
    require(response.will_close != reuse, "unexpected connection lifetime")
    if reuse:
        require(conn.sock is not None and (sock is None or conn.sock is sock), "socket changed")
    require(response.chunked == (stream and reuse), "unexpected response framing")
    first = usage = finish = None
    comments = 0
    if stream:
        parts = []
        done = False
        for line in response:
            if line.startswith(b":"):
                comments += 1
            if not line.startswith(b"data:"):
                continue
            require(not done, "data after terminal event")
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                continue
            frame = json.loads(payload)
            require("error" not in frame, "server reported an error")
            usage = frame.get("usage") or usage
            for choice in frame["choices"]:
                finish = choice.get("finish_reason") or finish
                content = choice["delta"].get("content")
                if content:
                    first = first or time.perf_counter()
                    parts.append(content)
        require(done and first, "missing content or terminal event")
        text = "".join(parts)
    else:
        result = json.load(response)
        usage = result["usage"]
        choice = result["choices"][0]
        finish = choice["finish_reason"]
        text = choice["message"]["content"]
    require(usage and usage["completion_tokens"] == tokens and finish == "length", "short response")
    return dict(prompt=usage["prompt_tokens"], cached=usage["prompt_cache_hit_tokens"],
                generated=tokens, finish=finish, sha256=hashlib.sha256(text.encode()).hexdigest(),
                reused=reuse and sock is not None, steps=steps, stream=stream, comments=comments,
                first_content_ms=(first - start) * 1000 if first else None,
                wall_ms=(time.perf_counter() - start) * 1000)


def measure(args, model):
    # Warm each distinct prompt first. Alternate order to reduce bias from the client and link.
    with ExitStack() as stack:
        persistent = connect(args)
        stack.callback(persistent.close)
        for i in range(args.repeats):
            steps = 4 if i % 2 else 0
            prompt = f"Test {i}. Write a Python function for merge sort and explain each step."
            reference = generate(persistent, model, prompt, args.tokens, False, steps=steps)
            print(json.dumps(dict(reference, trial=i, mode="reference")), flush=True)
            for reuse in ([True, False] if i % 2 else [False, True]):
                conn = persistent if reuse else connect(args)
                try:
                    row = generate(conn, model, prompt, args.tokens, reuse=reuse, steps=steps)
                finally:
                    if not reuse:
                        conn.close()
                require(row["sha256"] == reference["sha256"], "SSE differs from JSON")
                require(row["cached"] == row["prompt"], "expected a full prompt cache hit")
                print(json.dumps(dict(row, trial=i, mode="persistent" if reuse else "fresh")), flush=True)
        if args.long:
            prompt = "The rain in May. " * 5400 + "\nWrite a Python function for sorting."
            row = generate(persistent, model, prompt, 8)
            print(json.dumps(dict(row, mode="long")), flush=True)
            require(row["comments"] > 0, "long request did not exercise keepalive comments")
        # This request must be readable on the same socket after [DONE].
        last = generate(persistent, model, "Write a Python function for merge sort.", 8, reuse=False)
        print(json.dumps(dict(last, mode="close")), flush=True)


def fanout(args, model):
    with ExitStack() as stack:
        sockets = [connect(args) for _ in range(args.idle)]
        for conn in sockets:
            stack.callback(conn.close)
        prompt = "Write a Python merge sort with comments and tests."
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            def run(conn):
                return generate(conn, model, prompt, 8)
            refs = list(pool.map(run, sockets))
            control = connect(args)
            try:
                control.request("GET", "/health")
                resp = control.getresponse()
                require(resp.status == 200 and json.load(resp)["ready"], "health check failed")
            finally:
                control.close()
            repeats = list(pool.map(run, sockets))
            require(all(row["reused"] for row in repeats), "idle socket lost")
            require(len({r["sha256"] for r in refs + repeats}) == 1, "different concurrent text")
            print(json.dumps(dict(mode="idle", count=args.idle, sha256=refs[0]["sha256"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--idle", type=int, default=0)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.idle <= 128 or args.tokens < 2 or args.repeats < 1:
        parser.error("use 0..128 idle connections, >= 2 tokens and >= 1 repetition")
    conn = connect(args)
    try:
        conn.request("GET", "/health")
        health = json.load(conn.getresponse())
    finally:
        conn.close()
    require(health["ready"] and not health["active_requests"] and not health["queued_requests"],
            "use an idle dedicated server with the radix cache and MTP enabled")
    measure(args, health["model"])
    if args.idle:
        fanout(args, health["model"])


if __name__ == "__main__":
    main()
