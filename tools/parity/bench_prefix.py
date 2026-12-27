#!/usr/bin/env python3
"""Check repeated and displaced prefix restores on a dedicated loopback service."""
import argparse
import hashlib
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--tag", default="Mirror")
    parser.add_argument("--lines", type=int, default=390)
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(path, payload=None):
        body = json.dumps(payload).encode() if payload else None
        request = urllib.request.Request(f"http://127.0.0.1:{args.port}" + path, body,
                                         {"Content-Type": "application/json"})
        with opener.open(request, timeout=60) as response:
            return json.load(response)

    engine = api("/api/telemetry")["engine"]
    if not engine["ready"] or engine["active_requests"] or engine["queued_requests"]:
        raise RuntimeError("benchmark requires a ready and idle instance")
    prior = {}
    a = ("A", args.lines, "ORCHID")
    for name, lines, label in [a, a, ("B", 94, "MAPLE"), a]:
        prompt = f"{args.tag} {name}. Find the special label in this inventory.\n"
        for j in range(lines):
            if j == lines // 2:
                prompt += f"The special label is {label}.\n"
            prompt += f"Batch {j}: warehouse {(j * 31) % 157} shipped {j * 7 + 13} blue cartons on route {j % 7}.\n"
        prompt += "Return just the special label."
        result = api("/v1/chat/completions", dict(model=engine["model_id"], temperature=0,
                     max_tokens=8, mtp_steps=0, stream=False, reasoning_effort="off",
                     messages=[dict(role="user", content=prompt)]))
        message = result["choices"][0]["message"]
        digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
        usage = result["usage"]
        hit, total = usage["prompt_cache_hit_tokens"], usage["prompt_tokens"]
        print(json.dumps(dict(case=name, prompt=total, cached=hit, sha256=digest,
                              ttft_ms=result["ait_metrics"]["ttft_ms"])), flush=True)
        if ((message.get("content") or "").strip() != label or
                (name not in prior and hit) or
                (name in prior and (prior[name] != digest or hit < total - 10))):
            raise RuntimeError("unexpected prefix hit, evicted snapshot or inconsistent answer")
        prior[name] = digest


if __name__ == "__main__":
    main()
