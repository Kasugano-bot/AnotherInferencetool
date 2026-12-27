#!/usr/bin/env python3
"""Check long FP8 prompt reuse on an idle loopback server with bench_long.py fixtures.

Use --mode cold on a cache-disabled instance to collect both full outputs.
Use --mode replay with a fresh cache and --reference to verify exact and
changed-suffix hits. --mode baseline also works without idle prompt reuse.
For an actual three-turn chat use --mode conversation, first with caching
disabled and then with a fresh cache and --reference pointing at the first run.
Use --mode low-memory with a 1 GiB RAM budget and no disk tier on the dual 3060
configuration to check recomputation when the 94,208-token snapshot cannot fit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import threading

from bench_batch import PROMPTS, chat, engine_info


def load_reference(path, args):
    if not path:
        return {}
    refs = {}
    conversation = args.mode == "conversation"
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if (row["steps"] != args.steps or (not conversation and row["prompt"] != args.length)
                or row["cached"]
                or not row["recall"] or row["finish"] != "length" or row["generated"] != args.tokens
                or row["profile"] != "fidelity" or row["kv_mode"] != "fp8-tiered"):
            raise ValueError("expected matching, uncached Fidelity reference rows")
        if row["prompt_sha256"] in refs:
            raise ValueError("duplicate reference")
        refs[row["prompt_sha256"]] = row
    if len(refs) != (3 if conversation else 2):
        raise ValueError("incomplete reference file")
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument("--steps", type=int, choices=range(5), default=0)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--tile", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mode", choices=("cold", "baseline", "replay", "conversation", "low-memory"),
                        default="replay")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--interleave", action="store_true",
                        help="require recovery after intervening short chats in replay mode")
    args = parser.parse_args()
    if args.repeats < 1 or args.tile < 1 or args.tokens < 32:
        parser.error("use at least one repeat, a positive tile and at least 32 output tokens")
    if args.interleave and args.mode != "replay":
        parser.error("--interleave requires replay mode")
    if args.mode == "low-memory" and not args.reference:
        parser.error("use a cold --reference for the low-memory test")
    refs = load_reference(args.reference, args)
    engine = engine_info(args.port, min_steps=args.steps, min_batch=1)
    if (engine["profile"] != "fidelity" or engine["kv_mode"] != "fp8-tiered"
            or engine["max_context"] < args.length + args.tokens):
        raise RuntimeError("expected Fidelity with FP8 tiering and enough context")
    path = args.fixtures / f"ledger-{args.length}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    original = data["prompt"]
    changed = original.replace("from 1 to 100,", "from 7 to 106,")
    if original == changed or data["target"] != args.length:
        raise ValueError("expected the requested bench_long ledger")
    seen = {}

    def run(name, prompt, cached):
        text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
        digest = hashlib.sha256(text.encode()).hexdigest()
        if refs and digest not in refs:
            raise ValueError("input does not match reference")
        _, _, row, answer = chat(args.port, engine["model_id"], args.tokens, threading.Barrier(1),
                                 (name, prompt), args.steps, timeout=180)
        previous = seen.setdefault(digest, row["sha256"])
        expected = refs[digest]["sha256"] if refs else previous
        length = refs[digest]["prompt"] if refs else args.length
        row.update(prompt_sha256=digest, profile=engine["profile"], kv_mode=engine["kv_mode"],
                   steps=args.steps, recall=data["label"] in answer, same=row["sha256"] == expected)
        print(json.dumps(row), flush=True)
        check_length = bool(refs) or name not in ("turn2", "turn3")
        if (not row["recall"] or not row["same"] or (check_length and row["prompt"] != length)
                or row["generated"] != args.tokens or row["finish"] != "length"
                or not row["second_content_ms"] or (args.steps == 0 and row["acceptance"] != 0)
                or (cached is not None and row["cached"] != cached)):
            raise ValueError(f"{name} failed length, reuse, sampling or output checks")
        return row, answer

    def interrupt(name, text):
        _, _, short, _ = chat(args.port, engine["model_id"], 64, threading.Barrier(1),
                              (name, text), 0)
        print(json.dumps(short), flush=True)
        if short["finish"] != "length" or short["generated"] != 64:
            raise ValueError(f"{name} unfinished")
        return short["sha256"]

    row, answer = run("initial", original, 0)
    if args.mode == "low-memory":
        run("exact", original, args.length)
        interrupt("unrelated", PROMPTS[0][1])
        run("recompute", original, 0)
        run("recovered", original, args.length)
        return
    if args.mode == "conversation":
        messages = [dict(role="user", content=original)]
        for turn, start in enumerate((7, 15), 2):
            question = ("Repeat the retrieval label on a line by itself. Then list the integers "
                        f"from {start} to {start + 100}, one per line, without skipping any.")
            messages.extend([dict(role="assistant", content=answer), dict(role="user", content=question)])
            # The prior, thinking-off assistant generation prefix is
            # preserved when its generated answer is appended to history.
            cut = row["prompt"] // args.tile * args.tile
            row, answer = run(f"turn{turn}", messages, cut if refs else 0)
        if len(set(seen.values())) != 3:
            raise ValueError("expected a distinct answer to each question")
        return
    if args.mode == "cold":
        run("suffix", changed, 0)
    elif args.mode == "baseline":
        run("exact1", original, None)
        run("suffix", changed, None)
    else:
        for n in range(1, args.repeats + 1):
            run(f"exact{n}", original, args.length)
        cut = (args.length - 1) // args.tile * args.tile
        run("suffix", changed, cut)
        run("suffix-exact", changed, args.length)
        run("original", original, cut)
        run("after-suffix", original, args.length)
        if args.interleave:
            sent = PROMPTS[0][1]
            short_sha = interrupt("unrelated", sent)
            run("after-short", original, args.length)
            interrupt("medium", "Ignore the following filler.\n" + " red blue green" * 3072 + "\n" + sent)
            if interrupt("unrelated-again", sent) != short_sha:
                raise ValueError("short answer changed")
            run("edit-after-chats", changed, cut)
            run("edited-exact", changed, args.length)
    if len(set(seen.values())) != 2:
        raise ValueError("the suffix edit did not change the answer")


if __name__ == "__main__":
    main()
