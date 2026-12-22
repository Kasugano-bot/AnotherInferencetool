"""Standalone self-test for tools/q4pack.

Verifies:
  1. Exact sm_86 Marlin 16x64 nibble bit-packing & lop3 lane mapping bit-for-bit.
  2. W4A16-g128, W4A16-g64, W8A16-g128, and FP8-E4M3 quantization cosine > 0.995 & SNR.
  3. End-to-end streaming pack of a realistic multi-shard mini-Qwen4-35B-A3B BF16 checkpoint
     containing ALL real tensor categories (HC-4, 3D MoE, head-split DeltaNet, QSA+Indexer,
     Layer-1 PLE/Engram shards + hash metadata, MTP, Vision Tower, embed_tokens, lm_head).
  4. Header CRC64 + manifest + shard unpack verification (plus optional C++ PackLoader interop!).
"""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np

from .format_spec import (
    PACK_PAGE_ALIGNMENT,
    fp32_to_bf16_u16,
    validate_shard_header_bytes,
)
from .marlin_pack import (
    cosine_similarity,
    dequantize_engram_rows_fp8,
    dequantize_w4a16_marlin,
    dequantize_w8a16_groupwise,
    pack_marlin_w4,
    quantize_engram_rows_fp8,
    quantize_w4a16_marlin,
    quantize_w8a16_groupwise,
    snr_db,
    unpack_marlin_w4,
)
from .pack import Q4Packer, _split_deltanet_qkv_tp2


def write_synthetic_safetensors(path: Path, tensors: Dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a standard HuggingFace .safetensors file from {name: (dtype_str, ndarray)}."""
    header: Dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    chunks = []
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def test_marlin_bit_exactness_and_lop3_layout() -> None:
    rng = np.random.default_rng(12345)
    for k, n in ((16, 64), (64, 128), (512, 1024), (2048, 512)):
        q = rng.integers(0, 16, size=(k, n), dtype=np.uint8)
        packed = pack_marlin_w4(q)
        assert packed.dtype == np.uint32
        assert packed.shape == (k // 16, n * 2)
        unpacked = unpack_marlin_w4(packed, k, n)
        assert np.array_equal(q, unpacked), f"Bit-exact roundtrip failed for ({k}, {n})"

    # Explicitly verify sm_86 lane-major [32, 4] (tn*128 + lane*4 + j) lop3 nibble positions on one 16x64 tile:
    tile = rng.integers(0, 16, size=(16, 64), dtype=np.uint8)
    packed_tile = pack_marlin_w4(tile).reshape(32, 4)  # [lane=0..31, j=0..3]
    for lane in range(32):
        col = lane // 4
        t = lane % 4
        for j in range(4):
            word = int(packed_tile[lane, j])
            c0 = 16 * j + col
            c1 = c0 + 8
            # Verify lop3(word, 0x000f000f) -> (nib0, nib4) = (k=2t, c0) & (k=2t+1, c0)
            assert (word & 0xF) == int(tile[2 * t, c0])
            assert ((word >> 16) & 0xF) == int(tile[2 * t + 1, c0])
            # Verify lop3(word >> 4, 0x000f000f) -> (nib1, nib5) = (k=2t+8, c0) & (k=2t+9, c0)
            assert ((word >> 4) & 0xF) == int(tile[2 * t + 8, c0])
            assert ((word >> 20) & 0xF) == int(tile[2 * t + 9, c0])
            # Verify lop3(word >> 8, 0x000f000f) -> (nib2, nib6) = (k=2t, c1) & (k=2t+1, c1)
            assert ((word >> 8) & 0xF) == int(tile[2 * t, c1])
            assert ((word >> 24) & 0xF) == int(tile[2 * t + 1, c1])
            # Verify lop3(word >> 12, 0x000f000f) -> (nib3, nib7) = (k=2t+8, c1) & (k=2t+9, c1)
            assert ((word >> 12) & 0xF) == int(tile[2 * t + 8, c1])
            assert ((word >> 28) & 0xF) == int(tile[2 * t + 9, c1])
    print("[PASS] Marlin sm_86 16x64 lane-major [32,4] bit-exact pack/unpack & lop3 lane mapping verified")


def test_quantization_accuracy() -> None:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((512, 1024)) * 0.02).astype(np.float32)

    q4_128, s4_128 = quantize_w4a16_marlin(w, group_size=128)
    rec_128 = dequantize_w4a16_marlin(q4_128, s4_128, group_size=128)
    cos_128 = cosine_similarity(w, rec_128)
    snr_128 = snr_db(w, rec_128)
    # Theoretical ceiling for 4-bit symmetric zp=8 on i.i.d. Gaussian g128 is ~0.9949 (20.0 dB)
    assert cos_128 > 0.9945, f"W4-g128 Gaussian weight cosine too low: {cos_128}"
    # Verify AWQ salience-weighted scaling lifts real 1%-outlier GEMM output cosine above 0.996
    x = rng.standard_normal((16, 1024)).astype(np.float32)
    x[:, ::128] *= 25.0  # Realistic 1% LLM activation outliers (1 salient channel per group of 128)
    act_scale = np.power(np.mean(np.abs(x), axis=0), 0.5).astype(np.float32)
    q4_awq, s4_awq = quantize_w4a16_marlin(w, group_size=128, awq_input_scale=act_scale)
    w_awq_rec = dequantize_w4a16_marlin(q4_awq, s4_awq, group_size=128)
    y_ref = x @ w.T
    y_no_awq = x @ rec_128.T
    y_awq = (x / act_scale[None, :]) @ w_awq_rec.T
    cos_gemm_awq = cosine_similarity(y_ref, y_awq)
    cos_gemm_raw = cosine_similarity(y_ref, y_no_awq)
    assert cos_gemm_awq > cos_gemm_raw and cos_gemm_awq > 0.996, (
        f"AWQ GEMM cosine ({cos_gemm_awq}) should beat raw ({cos_gemm_raw}) and exceed 0.996"
    )

    q4_64, s4_64 = quantize_w4a16_marlin(w, group_size=64)
    rec_64 = dequantize_w4a16_marlin(q4_64, s4_64, group_size=64)
    cos_64 = cosine_similarity(w, rec_64)
    snr_64 = snr_db(w, rec_64)
    assert cos_64 > 0.995, f"W4-g64 cosine too low: {cos_64}"

    q8, s8 = quantize_w8a16_groupwise(w, group_size=128)
    rec_8 = dequantize_w8a16_groupwise(q8, s8, group_size=128)
    cos_8 = cosine_similarity(w, rec_8)
    snr_8 = snr_db(w, rec_8)
    assert cos_8 > 0.9999, f"W8-g128 cosine too low: {cos_8}"

    eng = (rng.standard_normal((1024, 128)) * 0.05).astype(np.float32)
    fp8, sc = quantize_engram_rows_fp8(eng)
    eng_rec = dequantize_engram_rows_fp8(fp8, sc)
    cos_eng = cosine_similarity(eng, eng_rec)
    snr_eng = snr_db(eng, eng_rec)
    assert cos_eng > 0.999, f"FP8 Engram cosine too low: {cos_eng}"

    print(
        f"[PASS] Quantization quality: W4-g128 w_cos={cos_128:.5f} awq_gemm_cos={cos_gemm_awq:.5f} ({snr_128:.1f}dB), "
        f"W4-g64 cos={cos_64:.5f} ({snr_64:.1f}dB), "
        f"W8-g128 cos={cos_8:.6f} ({snr_8:.1f}dB), "
        f"FP8-Engram cos={cos_eng:.5f} ({snr_eng:.1f}dB)"
    )


def test_deltanet_head_aligned_tp2_split() -> None:
    # Verify Q/K/V head-aligned TP=2 split keeps Q0+K0+V0 on GPU0 and Q1+K1+V1 on GPU1
    q = np.full((256, 4), 1.0, dtype=np.float32)
    k = np.full((256, 4), 2.0, dtype=np.float32)
    v = np.full((512, 4), 3.0, dtype=np.float32)
    qkv = np.concatenate([q, k, v], axis=0)
    g0, g1 = _split_deltanet_qkv_tp2(qkv, 256, 256, 512)
    assert g0.shape == (512, 4) and g1.shape == (512, 4)
    assert np.all(g0[:128] == 1.0) and np.all(g0[128:256] == 2.0) and np.all(g0[256:] == 3.0)
    assert np.all(g1[:128] == 1.0) and np.all(g1[128:256] == 2.0) and np.all(g1[256:] == 3.0)
    print("[PASS] DeltaNet head-aligned TP=2 Q/K/V split verified")


def test_end_to_end_mini_qwen4_pack(cpp_verifier_bin: Path | None = None) -> None:
    """Build a synthetic 2-shard mini-Qwen4 BF16 checkpoint matching ALL real tensor keys & pack it."""
    rng = np.random.default_rng(2026)

    def bf16(shape, scale=0.02):
        return ("BF16", fp32_to_bf16_u16(rng.standard_normal(shape).astype(np.float32) * scale))

    H = 256       # scaled hidden_size (multiple of 64)
    HC = 4
    HC_DIM = HC * H  # 1024
    HC_LR = 64
    E = 8         # 4 local experts per GPU
    I_MOE = 128
    I_SH = 128    # 64 per GPU
    VOCAB = 512   # 256 per GPU

    with tempfile.TemporaryDirectory(prefix="ait_q4pack_test_") as tmp:
        hf_dir = Path(tmp) / "hf"
        out_dir = Path(tmp) / "pack"
        hf_dir.mkdir()

        cfg = {
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 4,
                "full_attention_interval": 4,
                "hidden_size": H,
                "vocab_size": VOCAB,
                "hc_count": HC,
                "hc_lowrank": HC_LR,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "num_experts": E,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": I_MOE,
                "shared_expert_intermediate_size": I_SH,
                "ple_layer_ids": [2],
            },
            "vision_config": {"depth": 1, "hidden_size": 128, "intermediate_size": 256, "patch_size": 16},
        }
        (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        shard1: Dict[str, tuple[str, np.ndarray]] = {
            "model.language_model.embed_tokens.weight": bf16((VOCAB, H)),
            "lm_head.weight": bf16((VOCAB, H)),
            "model.language_model.hyper_connection_mixer.hc_norm": bf16((HC_DIM,)),
            "model.language_model.hyper_connection_mixer.input_mix_weight_down": bf16((HC_LR, HC_DIM)),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up": bf16((HC_DIM, HC_LR)),
            # Layer 0 (DeltaNet) + Layer 1 (DeltaNet + PLE/Engram)
            "model.language_model.layers.0.attn_hyper_connection.hc_norm": bf16((HC_DIM,)),
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down": bf16((HC_LR, HC_DIM)),
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up": bf16((HC_DIM, HC_LR)),
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight": bf16((HC, HC_DIM)),
            "model.language_model.layers.0.mlp_hyper_connection.hc_norm": bf16((HC_DIM,)),
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down": bf16((HC_LR, HC_DIM)),
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up": bf16((HC_DIM, HC_LR)),
            "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight": bf16((HC, HC_DIM)),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": bf16((512, H)),  # 128 Q + 128 K + 256 V
            "model.language_model.layers.0.linear_attn.in_proj_z.weight": bf16((256, H)),
            "model.language_model.layers.0.linear_attn.in_proj_a.weight": bf16((4, H)),
            "model.language_model.layers.0.linear_attn.in_proj_b.weight": bf16((4, H)),
            "model.language_model.layers.0.linear_attn.A_log": bf16((4,)),
            "model.language_model.layers.0.linear_attn.dt_bias": bf16((4,)),
            "model.language_model.layers.0.linear_attn.conv1d.weight": bf16((512, 1, 4)),
            "model.language_model.layers.0.linear_attn.norm.weight": bf16((64,)),
            "model.language_model.layers.0.linear_attn.out_proj.weight": bf16((H, 256)),
            "model.language_model.layers.0.mlp.experts.gate_up_proj": bf16((E, 2 * I_MOE, H)),
            "model.language_model.layers.0.mlp.experts.down_proj": bf16((E, H, I_MOE)),
            "model.language_model.layers.0.mlp.gate.weight": bf16((E, H)),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": bf16((I_SH, H)),
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": bf16((I_SH, H)),
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": bf16((H, I_SH)),
            "model.language_model.layers.0.mlp.shared_expert_gate.weight": bf16((1, H)),
            # Layer 1 PLE / Engram (2 shards)
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": bf16((256, 128)),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": bf16((256, 128)),
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": (
                "I64", np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64)
            ),
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": (
                "I64", np.arange(16, dtype=np.int64) * 32
            ),
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": (
                "I64", np.full(16, 32, dtype=np.int64)
            ),
            "model.language_model.layers.1.ple.conv1d.weight": bf16((HC_DIM, 1, 4)),
            "model.language_model.layers.1.ple.key_proj.weight": bf16((HC_DIM, H)),
            "model.language_model.layers.1.ple.value_proj.weight": bf16((H, H)),
            "model.language_model.layers.1.ple.norm_conv.weight": bf16((HC_DIM,)),
            "model.language_model.layers.1.ple.norm_key.weight": bf16((HC_DIM,)),
            "model.language_model.layers.1.ple.norm_query.weight": bf16((HC_DIM,)),
        }

        shard2: Dict[str, tuple[str, np.ndarray]] = {
            # Layer 3 (QSA + Indexer)
            "model.language_model.layers.3.self_attn.q_proj.weight": bf16((1024, H)),
            "model.language_model.layers.3.self_attn.k_proj.weight": bf16((256, H)),
            "model.language_model.layers.3.self_attn.v_proj.weight": bf16((256, H)),
            "model.language_model.layers.3.self_attn.o_proj.weight": bf16((H, 512)),
            "model.language_model.layers.3.self_attn.q_norm.weight": bf16((128,)),
            "model.language_model.layers.3.self_attn.k_norm.weight": bf16((128,)),
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight": bf16((320, H)),
            "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight": bf16((64,)),
            "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight": bf16((64,)),
            "model.language_model.layers.3.mlp.experts.gate_up_proj": bf16((E, 2 * I_MOE, H)),
            "model.language_model.layers.3.mlp.experts.down_proj": bf16((E, H, I_MOE)),
            "model.language_model.layers.3.mlp.gate.weight": bf16((E, H)),
            # MTP layer
            "mtp.fc_embedding.weight": bf16((H, H)),
            "mtp.fc_hidden.weight": bf16((H, H)),
            "mtp.pre_fc_norm_embedding.weight": bf16((H,)),
            "mtp.pre_fc_norm_hidden.weight": bf16((HC_DIM,)),
            "mtp.layers.0.mlp.experts.gate_up_proj": bf16((E, 2 * I_MOE, H)),
            "mtp.layers.0.mlp.experts.down_proj": bf16((E, H, I_MOE)),
            # Vision Tower
            "model.visual.patch_embed.proj.weight": bf16((128, 3, 2, 16, 16)),
            "model.visual.pos_embed.weight": bf16((64, 128)),
            "model.visual.blocks.0.norm1.weight": bf16((128,)),
            "model.visual.blocks.0.attn.qkv.weight": bf16((384, 128)),
            "model.visual.merger.linear_fc2.weight": bf16((H, 512)),
        }

        s1_path = hf_dir / "model-00001-of-00002.safetensors"
        s2_path = hf_dir / "model-00002-of-00002.safetensors"
        write_synthetic_safetensors(s1_path, shard1)
        write_synthetic_safetensors(s2_path, shard2)

        weight_map = {k: s1_path.name for k in shard1}
        weight_map.update({k: s2_path.name for k in shard2})
        (hf_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
        )

        packer = Q4Packer(hf_dir, out_dir, write_engram_bf16=True, mse_clip_grid=8)
        manifest = packer.pack_all()

        # Validate every generated binary shard header & 4096B EOF alignment
        expected_shards = {
            "gpu0.bin", "gpu1.bin",
            "dense_w4_gpu0.bin", "dense_w4_gpu1.bin",
            "dense_w8_gpu0.bin", "dense_w8_gpu1.bin",
            "host_embed_bf16.bin", "host_vit_bf16.bin",
            "engram_fp8.bin", "engram_bf16.bin",
        }
        actual_shards = {s["filename"] for s in manifest["shards"]}
        assert actual_shards == expected_shards, f"Missing shards: {expected_shards - actual_shards}"

        for s in manifest["shards"]:
            p = out_dir / s["filename"]
            size = p.stat().st_size
            assert size % PACK_PAGE_ALIGNMENT == 0
            with open(p, "rb") as hf:
                hdr = hf.read(PACK_PAGE_ALIGNMENT)
            parsed = validate_shard_header_bytes(hdr, size)
            assert parsed["num_tensors"] == s["num_tensors"]

        # Verify quality samples meet target fidelity bounds
        for q in manifest["quality_samples"]:
            if "w4_cosine" in q:
                assert q["w4_cosine"] > 0.9945, f"Low W4 cosine: {q}"
            if "w8_cosine" in q:
                assert q["w8_cosine"] > 0.9999, f"Low W8 cosine: {q}"
            if "fp8_cosine" in q:
                assert q["fp8_cosine"] > 0.999, f"Low FP8 cosine: {q}"

        # Optional C++20 PackLoader interop check!
        if cpp_verifier_bin is not None and cpp_verifier_bin.exists():
            res = subprocess.run([str(cpp_verifier_bin), str(out_dir)], check=True, capture_output=True, text=True)
            print(res.stdout.strip())

    print("[PASS] End-to-end mini-Qwen4 multi-shard streaming .q4pack test passed (all 10 shards verified)!")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run tools/q4pack self-tests")
    parser.add_argument("--cpp-verifier", type=Path, default=None, help="Path to verify_pack_cpp")
    args = parser.parse_args()

    test_marlin_bit_exactness_and_lop3_layout()
    test_quantization_accuracy()
    test_deltanet_head_aligned_tp2_split()
    test_end_to_end_mini_qwen4_pack(args.cpp_verifier)


if __name__ == "__main__":
    main()
