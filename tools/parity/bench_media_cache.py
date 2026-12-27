#!/usr/bin/env python3
"""Replay three synthetic media requests on an idle server with the prompt cache enabled."""
import argparse
import json
from pathlib import Path
import re
import sys
import urllib.request

from bench_batch import engine_info

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "e2e"))
import media_gen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18089)
    args = parser.parse_args()
    engine = engine_info(args.port, min_steps=0, min_batch=1)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    tests = [
        ("color", "image", media_gen.make_split_color_rgb_png(448, 448),
         "What are the colors from left to right? Reply only with the two English color names.",
         ["red", "blue"]),
        ("ocr", "image", media_gen.make_rgb_text_png("9427", 1280, 720, scale=34),
         "Read the four large digits. Answer only with the digits.", ["9427"]),
        ("video", "video", media_gen.make_video_4frame_red_to_green(),
         "Which color comes first and which color comes last? Reply only with the two English color names in order.",
         ["red", "green"]),
    ]
    for name, kind, raw, question, expected in tests:
        field = kind + "_url"
        url = media_gen.to_data_uri(raw, "image/png" if kind == "image" else "video/mp4")
        content = [{"type": field, field: {"url": url}}, {"type": "text", "text": question}]
        body = dict(model=engine["model_id"], messages=[dict(role="user", content=content)],
                    temperature=0, mtp_steps=0, enable_thinking=False, reasoning_effort="off",
                    max_tokens=16, stream=False)
        first = None
        for trial in range(2):
            req = urllib.request.Request(endpoint, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with client.open(req, timeout=60) as resp:
                result = json.load(resp)
            answer = result["choices"][0]["message"]["content"].lower().strip()
            m, u = result["ait_metrics"], result["usage"]
            if re.findall(r"[a-z]+|[0-9]+", answer) != expected or (trial and first != answer):
                raise ValueError(f"unexpected {name} response {answer!r}")
            if trial and (u["prompt_cache_hit_tokens"] <= 0 or m["vit_encode_ms"] != 0):
                raise ValueError(f"{name} was recomputed on repeat")
            first = answer
            print(json.dumps(dict(case=name, trial=trial, profile=engine["profile"], answer=answer,
                                  vit=m["vit_encode_ms"], ttft=m["ttft_ms"],
                                  hit=u["prompt_cache_hit_tokens"], prompt=u["prompt_tokens"])), flush=True)


if __name__ == "__main__":
    main()
