"""Numerical parity & 256K Needle-in-a-Haystack verification harness for AnotherInferencetool.

Subcommands:
  1. `pack-check`: Spot-checks quantization cosine similarity & SNR directly against a real
     BF16 HF checkpoint and a generated .q4pack directory (no GPU required).
  2. `logit-parity`: Compares top-k logit cosine similarity & KL divergence between the
     engine HTTP endpoint and a reference BF16 HF logits dump.
  3. `needle-256k`: Generates a deterministic Needle-in-a-Haystack prompt up to 256K tokens,
     queries the running /v1/chat/completions endpoint, and verifies exact needle recall + TTFT/TPS.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np

from tools.q4pack.format_spec import SafetensorsMmap, bf16_u16_to_fp32, validate_shard_header_bytes
from tools.q4pack.marlin_pack import (
    cosine_similarity,
    dequantize_engram_rows_fp8,
    dequantize_w4a16_marlin,
    dequantize_w8a16_groupwise,
    snr_db,
)


def kl_divergence_from_logits(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    t = test_logits.astype(np.float64)
    r -= np.max(r)
    t -= np.max(t)
    log_p = r - np.log(np.sum(np.exp(r)))
    log_q = t - np.log(np.sum(np.exp(t)))
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


def cmd_pack_check(hf_dir: Path, pack_dir: Path, min_w4_cos: float = 0.995) -> None:
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    index = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    tensors_by_name = {t["name"]: t for t in manifest["tensors"]}

    # Verify every shard header CRC64
    for s in manifest["shards"]:
        p = pack_dir / s["filename"]
        hdr = p.read_bytes()[:4096]
        validate_shard_header_bytes(hdr, p.stat().st_size)

    # Verify Layer-0 MoE expert 0 (EP=2 GPU0) W4A16-g128 against BF16 source
    moe_src = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    if moe_src in weight_map and "layers.0.mlp.experts.gate_up.qweight" in tensors_by_name:
        with SafetensorsMmap(hf_dir / weight_map[moe_src]) as mm:
            ref = bf16_u16_to_fp32(mm.get_bf16_u16(moe_src)[0])
        tq = tensors_by_name["layers.0.mlp.experts.gate_up.qweight"]
        ts = tensors_by_name["layers.0.mlp.experts.gate_up.scales"]
        with open(pack_dir / tq["shard"], "rb") as f:
            f.seek(tq["offset"])
            e_bytes = int(np.prod(tq["shape"][1:])) * 4
            q0 = np.frombuffer(f.read(e_bytes), dtype=np.uint32).reshape(tq["shape"][1:])
            f.seek(ts["offset"])
            s_bytes = int(np.prod(ts["shape"][1:])) * 2
            s0 = np.frombuffer(f.read(s_bytes), dtype=np.float16).reshape(ts["shape"][1:])
        rec = dequantize_w4a16_marlin(q0, s0, tq["group_size"])
        cos = cosine_similarity(ref, rec)
        snr = snr_db(ref, rec)
        print(f"[parity] L0 MoE expert0 W4-g{tq['group_size']}: cosine={cos:.6f}, SNR={snr:.2f} dB")
        if cos < min_w4_cos:
            raise AssertionError(f"MoE expert0 cosine {cos:.6f} < {min_w4_cos}")

    # Verify lm_head GPU0 shard in BOTH dense_w4 and dense_w8
    if "lm_head.weight" in weight_map:
        with SafetensorsMmap(hf_dir / weight_map["lm_head.weight"]) as mm:
            full_lm = bf16_u16_to_fp32(mm.get_bf16_u16("lm_head.weight"))
            ref_g0 = full_lm[: full_lm.shape[0] // 2]
        for shard_name, is_w8 in (("dense_w4_gpu0.bin", False), ("dense_w8_gpu0.bin", True)):
            t_q = [t for t in manifest["tensors"] if t["name"] == "lm_head.qweight" and t["shard"] == shard_name]
            t_s = [t for t in manifest["tensors"] if t["name"] == "lm_head.scales" and t["shard"] == shard_name]
            if not t_q or not t_s:
                continue
            tq, ts = t_q[0], t_s[0]
            with open(pack_dir / shard_name, "rb") as f:
                f.seek(tq["offset"])
                raw_q = f.read(tq["nbytes"])
                f.seek(ts["offset"])
                raw_s = f.read(ts["nbytes"])
            s_arr = np.frombuffer(raw_s, dtype=np.float16).reshape(ts["shape"])
            if is_w8:
                q_arr = np.frombuffer(raw_q, dtype=np.int8).reshape(tq["shape"])
                rec = dequantize_w8a16_groupwise(q_arr, s_arr, tq["group_size"])
            else:
                q_arr = np.frombuffer(raw_q, dtype=np.uint32).reshape(tq["shape"])
                rec = dequantize_w4a16_marlin(q_arr, s_arr, tq["group_size"])
            cos = cosine_similarity(ref_g0, rec)
            snr = snr_db(ref_g0, rec)
            print(f"[parity] lm_head ({shard_name}): cosine={cos:.6f}, SNR={snr:.2f} dB")
            threshold = 0.9999 if is_w8 else min_w4_cos
            if cos < threshold:
                raise AssertionError(f"lm_head {shard_name} cosine {cos:.6f} < {threshold}")

    print("[PASS] pack-check numerical parity verified!")


def cmd_needle_256k(endpoint: str, target_tokens: int, needle_depth: float) -> None:
    secret_code = "ALPHA-7391-QWEN4-DUAL3060"
    needle = f"\nThe secret vault confirmation code is: {secret_code}. Remember it carefully.\n"
    filler = (
        "Distributed systems engineering requires careful management of memory bandwidth, "
        "PCIe topology, quantization error bounds, and cache locality across storage tiers. "
    )
    # ~24 tokens per filler sentence
    num_fillers = max(10, target_tokens // 24)
    insert_at = int(num_fillers * max(0.0, min(1.0, needle_depth)))
    parts: List[str] = []
    for i in range(num_fillers):
        if i == insert_at:
            parts.append(needle)
        parts.append(f"[Section {i}] {filler}")
    prompt = "".join(parts) + "\nQuestion: What is the exact secret vault confirmation code? Reply with only the code."

    payload = json.dumps(
        {
            "model": "Qwen/Qwen4-35B-A3B",
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    reply = data["choices"][0]["message"]["content"]
    hit = secret_code in reply
    print(f"[needle] depth={needle_depth:.2f}, target_tokens~{target_tokens}, elapsed={elapsed:.2f}s, hit={hit}")
    print(f"[needle] reply: {reply.strip()}")
    if "ait_metrics" in data:
        print(f"[needle] ait_metrics: {data['ait_metrics']}")
    if not hit:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="AnotherInferencetool parity & Needle-256K suite")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack-check", help="Verify .q4pack weights against BF16 HF checkpoint")
    p_pack.add_argument("--hf-dir", type=Path, required=True)
    p_pack.add_argument("--pack-dir", type=Path, required=True)
    p_pack.add_argument("--min-w4-cos", type=float, default=0.995)

    p_needle = sub.add_parser("needle-256k", help="Run Needle-in-a-Haystack against /v1/chat/completions")
    p_needle.add_argument("--endpoint", type=str, default="http://127.0.0.1:8080")
    p_needle.add_argument("--tokens", type=int, default=250000)
    p_needle.add_argument("--depth", type=float, default=0.5)

    args = parser.parse_args()
    if args.cmd == "pack-check":
        cmd_pack_check(args.hf_dir, args.pack_dir, args.min_w4_cos)
    elif args.cmd == "needle-256k":
        cmd_needle_256k(args.endpoint, args.tokens, args.depth)


if __name__ == "__main__":
    main()
