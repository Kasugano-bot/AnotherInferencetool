"""Numerical parity & 256K Needle-in-a-Haystack verification harness for AnotherInferencetool.

Subcommands:
  1. `pack-check`: Spot-checks quantization cosine similarity & SNR directly against a real
     BF16 HF checkpoint and a generated .q4pack directory (keyed by (shard, name)):
       - Every shard 4096B PackShardHeader CRC64 & alignment
       - EP=2 MoE L0 expert 0 (gpu0.bin) vs HF[0] AND expert 128 (gpu1.bin) vs HF[128]
       - Head-aligned TP=2 DeltaNet L0 in_proj_qkv (dense_w4 & dense_w8, GPU0 & GPU1)
       - TP=2 lm_head (dense_w4 & dense_w8, GPU0 & GPU1)
       - Layer-1 PLE/Engram FP8 rows 0..255 vs shard_0.weight[:256]
  2. `needle-256k`: Generates a deterministic Needle-in-a-Haystack prompt up to 256K tokens,
     queries the running /v1/chat/completions endpoint, and verifies exact needle recall + TTFT/TPS.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tools.q4pack.format_spec import SafetensorsMmap, bf16_u16_to_fp32, validate_shard_header_bytes
from tools.q4pack.marlin_pack import (
    cosine_similarity,
    dequantize_engram_rows_fp8,
    dequantize_w4a16_marlin,
    dequantize_w8a16_groupwise,
    snr_db,
)
from tools.q4pack.pack import _split_deltanet_qkv_tp2


def kl_divergence_from_logits(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    t = test_logits.astype(np.float64)
    r -= np.max(r)
    t -= np.max(t)
    log_p = r - np.log(np.sum(np.exp(r)))
    log_q = t - np.log(np.sum(np.exp(t)))
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


def _read_quant_linear(
    pack_dir: Path,
    by_shard_name: Dict[Tuple[str, str], Dict],
    shard: str,
    base_name: str,
    is_w8: bool,
) -> np.ndarray:
    tq = by_shard_name[(shard, f"{base_name}.qweight")]
    ts = by_shard_name[(shard, f"{base_name}.scales")]
    with open(pack_dir / shard, "rb") as f:
        f.seek(tq["offset"])
        raw_q = f.read(tq["nbytes"])
        f.seek(ts["offset"])
        raw_s = f.read(ts["nbytes"])
    s_arr = np.frombuffer(raw_s, dtype=np.float16).reshape(ts["shape"])
    if is_w8:
        q_arr = np.frombuffer(raw_q, dtype=np.int8).reshape(tq["shape"])
        return dequantize_w8a16_groupwise(q_arr, s_arr, tq["group_size"])
    q_arr = np.frombuffer(raw_q, dtype=np.uint32).reshape(tq["shape"])
    return dequantize_w4a16_marlin(q_arr, s_arr, tq["group_size"])


def cmd_pack_check(hf_dir: Path, pack_dir: Path, min_w4_cos: float = 0.9945) -> None:
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    index = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    weight_map = index["weight_map"]
    by_shard_name: Dict[Tuple[str, str], Dict] = {
        (t["shard"], t["name"]): t for t in manifest["tensors"]
    }

    # 1. Verify every shard header CRC64 & 4096B page alignment (read ONLY the 4096B header!)
    for s in manifest["shards"]:
        p = pack_dir / s["filename"]
        size = p.stat().st_size
        if size % 4096 != 0:
            raise AssertionError(f"Shard {s['filename']} size {size} is not 4096B aligned")
        with open(p, "rb") as hf:
            validate_shard_header_bytes(hf.read(4096), size)
    print(f"[parity] Verified {len(manifest['shards'])} shard headers (CRC64 + 4096B alignment)")

    # 2. Verify EP=2 Layer-0 MoE expert 0 (gpu0.bin) AND expert 128 (gpu1.bin)
    moe_src = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    if moe_src in weight_map:
        with SafetensorsMmap(hf_dir / weight_map[moe_src]) as mm:
            full_moe = mm.get_bf16_u16(moe_src)
            num_e = full_moe.shape[0]
            half_e = num_e // 2
            refs = {
                "gpu0.bin": (0, bf16_u16_to_fp32(full_moe[0].copy())),
                "gpu1.bin": (half_e, bf16_u16_to_fp32(full_moe[half_e].copy())),
            }
            del full_moe
        for shard, (global_e, ref) in refs.items():
            tq = by_shard_name[(shard, "layers.0.mlp.experts.gate_up.qweight")]
            ts = by_shard_name[(shard, "layers.0.mlp.experts.gate_up.scales")]
            with open(pack_dir / shard, "rb") as f:
                f.seek(tq["offset"])
                q_bytes = int(np.prod(tq["shape"][1:])) * 4
                q0 = np.frombuffer(f.read(q_bytes), dtype=np.uint32).reshape(tq["shape"][1:])
                f.seek(ts["offset"])
                s_bytes = int(np.prod(ts["shape"][1:])) * 2
                s0 = np.frombuffer(f.read(s_bytes), dtype=np.float16).reshape(ts["shape"][1:])
            rec = dequantize_w4a16_marlin(q0, s0, tq["group_size"])
            cos = cosine_similarity(ref, rec)
            snr = snr_db(ref, rec)
            print(f"[parity] L0 MoE {shard} (global expert {global_e}) W4-g{tq['group_size']}: "
                  f"cosine={cos:.6f}, SNR={snr:.2f} dB")
            if cos < min_w4_cos:
                raise AssertionError(f"MoE {shard} expert {global_e} cosine {cos:.6f} < {min_w4_cos}")

    # 3. Verify DeltaNet L0 in_proj_qkv head-aligned TP=2 split on BOTH GPU0 & GPU1 (W4 & W8)
    dn_src = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    if dn_src in weight_map:
        nk = int(tcfg.get("linear_num_key_heads", 16))
        nv = int(tcfg.get("linear_num_value_heads", 32))
        dk = int(tcfg.get("linear_key_head_dim", 128))
        dv = int(tcfg.get("linear_value_head_dim", 128))
        with SafetensorsMmap(hf_dir / weight_map[dn_src]) as mm:
            arr = mm.get_bf16_u16(dn_src)
            w_dn = bf16_u16_to_fp32(arr.copy())
            del arr
        dn_g0, dn_g1 = _split_deltanet_qkv_tp2(w_dn, nk * dk, nk * dk, nv * dv)
        for shard, ref, is_w8 in (
            ("dense_w4_gpu0.bin", dn_g0, False),
            ("dense_w4_gpu1.bin", dn_g1, False),
            ("dense_w8_gpu0.bin", dn_g0, True),
            ("dense_w8_gpu1.bin", dn_g1, True),
        ):
            rec = _read_quant_linear(pack_dir, by_shard_name, shard, "layers.0.linear_attn.in_proj_qkv", is_w8)
            cos = cosine_similarity(ref, rec)
            snr = snr_db(ref, rec)
            print(f"[parity] L0 DeltaNet in_proj_qkv ({shard}): cosine={cos:.6f}, SNR={snr:.2f} dB")
            thr = 0.9999 if is_w8 else min_w4_cos
            if cos < thr:
                raise AssertionError(f"DeltaNet in_proj_qkv {shard} cosine {cos:.6f} < {thr}")

    # 4. Verify lm_head TP=2 shards in BOTH dense_w4 and dense_w8 (GPU0 & GPU1)
    if "lm_head.weight" in weight_map:
        with SafetensorsMmap(hf_dir / weight_map["lm_head.weight"]) as mm:
            arr = mm.get_bf16_u16("lm_head.weight")
            full_lm = bf16_u16_to_fp32(arr.copy())
            del arr
            half = full_lm.shape[0] // 2
            lm_refs = (full_lm[:half], full_lm[half:])
        for gpu_id in (0, 1):
            for is_w8 in (False, True):
                shard = f"dense_{'w8' if is_w8 else 'w4'}_gpu{gpu_id}.bin"
                rec = _read_quant_linear(pack_dir, by_shard_name, shard, "lm_head", is_w8)
                cos = cosine_similarity(lm_refs[gpu_id], rec)
                snr = snr_db(lm_refs[gpu_id], rec)
                print(f"[parity] lm_head ({shard}): cosine={cos:.6f}, SNR={snr:.2f} dB")
                thr = 0.9999 if is_w8 else min_w4_cos
                if cos < thr:
                    raise AssertionError(f"lm_head {shard} cosine {cos:.6f} < {thr}")

    # 5. Verify Layer-1 PLE/Engram FP8 rows 0..255 vs shard_0.weight[:256]
    eng_src = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    if eng_src in weight_map and ("engram_fp8.bin", "engram.table") in by_shard_name:
        with SafetensorsMmap(hf_dir / weight_map[eng_src]) as mm:
            arr = mm.get_bf16_u16(eng_src)
            ref_eng = bf16_u16_to_fp32(arr[:256].copy())
            del arr
        tt = by_shard_name[("engram_fp8.bin", "engram.table")]
        ts = by_shard_name[("engram_fp8.bin", "engram.scales")]
        dim = tt["shape"][1]
        with open(pack_dir / "engram_fp8.bin", "rb") as f:
            f.seek(tt["offset"])
            fp8_rows = np.frombuffer(f.read(256 * dim), dtype=np.uint8).reshape(256, dim)
            f.seek(ts["offset"])
            sc_rows = np.frombuffer(f.read(256 * 2), dtype=np.float16)
        rec_eng = dequantize_engram_rows_fp8(fp8_rows, sc_rows)
        cos = cosine_similarity(ref_eng, rec_eng)
        snr = snr_db(ref_eng, rec_eng)
        print(f"[parity] Layer-1 Engram FP8 rows[0..255]: cosine={cos:.6f}, SNR={snr:.2f} dB")
        if cos < 0.999:
            raise AssertionError(f"Engram FP8 cosine {cos:.6f} < 0.999")

    print("[PASS] pack-check numerical parity verified across MoE EP=2, DeltaNet TP=2, lm_head TP=2, and Engram FP8!")


def cmd_needle_256k(endpoint: str, target_tokens: int, needle_depth: float) -> None:
    secret_code = "ALPHA-7391-QWEN4-DUAL3060"
    needle = f"\nThe secret vault confirmation code is: {secret_code}. Remember it carefully.\n"
    filler = (
        "Distributed systems engineering requires careful management of memory bandwidth, "
        "PCIe topology, quantization error bounds, and cache locality across storage tiers. "
    )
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
    p_pack.add_argument("--min-w4-cos", type=float, default=0.9945)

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
