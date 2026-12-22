"""Streaming BF16 HuggingFace Safetensors -> .q4pack Dual-Profile Packer for Qwen4-35B-A3B.

Usage:
  python3 -m tools.q4pack.pack \
    --hf-dir /data/models/Qwen4-35B-A3B \
    --out-dir /data/models/Qwen4-35B-A3B.q4pack \
    [--engram-bf16] [--calib-scales /path/to/awq_scales.npz] [--torch-cuda]

Design invariants:
  - Strictly streaming shard-by-shard (peak RAM < 6 GB for 105.84 GiB checkpoint).
  - Produces ONE shared MoE pack (gpu0.bin, gpu1.bin) + dual dense profiles
    (dense_w4_gpu{0,1}.bin for --profile speed AND dense_w8_gpu{0,1}.bin for --profile fidelity).
  - Head-aligned TP=2 split for Gated DeltaNet in_proj_qkv & conv1d (Q/K/V split per head, NEVER naive half!).
  - Lossless BF16 Tier-1 host_embed_bf16.bin & host_vit_bf16.bin (0.00 GiB resident VRAM).
  - Streaming 128-part Layer-1 PLE/Engram -> engram_fp8.bin (+ optional 4096B-aligned engram_bf16.bin).
  - 100% tensor coverage check: fails if any checkpoint tensor is unmapped.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .format_spec import (
    PACK_FORMAT_VERSION,
    PACK_PAGE_ALIGNMENT,
    QUANT_FLAG_AWQ_SCALED,
    QUANT_FLAG_FP16_SCALES,
    QUANT_FLAG_SYMMETRIC_ZP8,
    SafetensorsMmap,
    ShardWriter,
    TensorRecord,
    bf16_u16_to_fp32,
    fp32_to_bf16_u16,
)
from .marlin_pack import (
    cosine_similarity,
    dequantize_engram_rows_fp8,
    dequantize_w4a16_marlin,
    dequantize_w8a16_groupwise,
    quantize_engram_rows_fp8,
    quantize_w4a16_marlin,
    quantize_w8a16_groupwise,
    snr_db,
)


class ShardCache:
    """Bounded-LRU cache of mmap'd safetensors shards (keeps RSS minimal)."""

    def __init__(self, hf_dir: Path, weight_map: Dict[str, str], max_open: int = 2) -> None:
        self.hf_dir = hf_dir
        self.weight_map = weight_map
        self.max_open = max_open
        self._cache: "OrderedDict[str, SafetensorsMmap]" = OrderedDict()

    def _get_shard(self, shard_file: str) -> SafetensorsMmap:
        if shard_file in self._cache:
            self._cache.move_to_end(shard_file)
            return self._cache[shard_file]
        while len(self._cache) >= self.max_open:
            _, old = self._cache.popitem(last=False)
            old.close()
        mm = SafetensorsMmap(self.hf_dir / shard_file)
        self._cache[shard_file] = mm
        return mm

    def get_bf16_u16(self, tensor_name: str) -> np.ndarray:
        mm = self._get_shard(self.weight_map[tensor_name])
        return mm.get_bf16_u16(tensor_name)

    def get_fp32(self, tensor_name: str) -> np.ndarray:
        mm = self._get_shard(self.weight_map[tensor_name])
        return mm.get_fp32(tensor_name)

    def get_int64(self, tensor_name: str) -> np.ndarray:
        mm = self._get_shard(self.weight_map[tensor_name])
        return mm.get_int64(tensor_name)

    def get_raw_bytes(self, tensor_name: str) -> memoryview:
        mm = self._get_shard(self.weight_map[tensor_name])
        return mm.get_raw_bytes(tensor_name)

    def get_info(self, tensor_name: str) -> Dict:
        mm = self._get_shard(self.weight_map[tensor_name])
        return mm.tensors[tensor_name]

    def close_all(self) -> None:
        for mm in self._cache.values():
            mm.close()
        self._cache.clear()


def _split_deltanet_qkv_tp2(arr: np.ndarray, q_dim: int, k_dim: int, v_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Head-aligned TP=2 split of Gated DeltaNet [Q|K|V, ...] along axis 0.

    CRITICAL: Never slice [0:total/2] vs [total/2:total] — that puts Q+K on GPU0 and V on GPU1!
    Instead, split each of Q, K, V into halves and concatenate per GPU.
    """
    assert arr.shape[0] == q_dim + k_dim + v_dim, (
        f"Expected dim0={q_dim + k_dim + v_dim}, got {arr.shape[0]}"
    )
    q = arr[0:q_dim]
    k = arr[q_dim : q_dim + k_dim]
    v = arr[q_dim + k_dim : q_dim + k_dim + v_dim]
    g0 = np.concatenate([q[: q_dim // 2], k[: k_dim // 2], v[: v_dim // 2]], axis=0)
    g1 = np.concatenate([q[q_dim // 2 :], k[k_dim // 2 :], v[v_dim // 2 :]], axis=0)
    return np.ascontiguousarray(g0), np.ascontiguousarray(g1)


def _strip_prefix(name: str) -> str:
    if name.startswith("model.language_model."):
        return name[len("model.language_model.") :]
    return name


def _extract_layer_idx(name: str) -> int:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def _load_weight_map(hf_dir: Path) -> Dict[str, str]:
    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return dict(data["weight_map"])
    single = hf_dir / "model.safetensors"
    if single.exists():
        with SafetensorsMmap(single) as mm:
            return {k: "model.safetensors" for k in mm.keys()}
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {hf_dir}"
    )


class Q4Packer:
    """Packs Qwen4-35B-A3B BF16 safetensors into dual-profile .q4pack."""

    def __init__(
        self,
        hf_dir: Path,
        out_dir: Path,
        write_engram_bf16: bool = False,
        calib_scales_path: Optional[Path] = None,
        mse_clip_grid: int = 12,
        use_torch_cuda: bool = False,
        verify_sample_metrics: bool = True,
    ) -> None:
        self.hf_dir = hf_dir
        self.out_dir = out_dir
        self.write_engram_bf16 = write_engram_bf16
        self.mse_clip_grid = mse_clip_grid
        self.use_torch_cuda = use_torch_cuda
        self.verify_sample_metrics = verify_sample_metrics

        self.config = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        self.text_cfg = self.config.get("text_config", self.config)
        self.weight_map = _load_weight_map(hf_dir)
        self.cache = ShardCache(hf_dir, self.weight_map, max_open=2)

        self.calib_scales: Dict[str, np.ndarray] = {}
        if calib_scales_path and calib_scales_path.exists():
            npz = np.load(calib_scales_path)
            self.calib_scales = {k: npz[k] for k in npz.files}

        # Exact DeltaNet Q/K/V channel dimensions from config.json
        nk = int(self.text_cfg.get("linear_num_key_heads", 16))
        nv = int(self.text_cfg.get("linear_num_value_heads", 32))
        dk = int(self.text_cfg.get("linear_key_head_dim", 128))
        dv = int(self.text_cfg.get("linear_value_head_dim", 128))
        self.dn_q_dim = nk * dk  # 2048
        self.dn_k_dim = nk * dk  # 2048
        self.dn_v_dim = nv * dv  # 4096

        self.consumed: Set[str] = set()
        self.quality_samples: List[Dict] = []
        self.engram_meta: Dict[str, List[int]] = {}

    def _awq_scale(self, name: str) -> Optional[np.ndarray]:
        return self.calib_scales.get(name) or self.calib_scales.get(_strip_prefix(name))

    def _write_dual_dense_linear(
        self,
        base_name: str,
        w_gpu0_fp32: np.ndarray,
        w_gpu1_fp32: np.ndarray,
        role: str,
        layer_idx: int,
        w4_writers: Tuple[ShardWriter, ShardWriter],
        w8_writers: Tuple[ShardWriter, ShardWriter],
        awq_scales: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None),
        w4_group_size: int = 64,
        w8_group_size: int = 128,
        record_quality: bool = False,
    ) -> None:
        """Write a linear projection into BOTH dense_w4 (Marlin W4-g64) and dense_w8 (W8-g128)."""
        for gpu_id, (w_fp32, awq_s) in enumerate(zip((w_gpu0_fp32, w_gpu1_fp32), awq_scales)):
            n, k = w_fp32.shape
            g4 = w4_group_size if (k % w4_group_size == 0) else min(64, k)
            g8 = w8_group_size if (k % w8_group_size == 0) else min(128, k)

            # Speed profile: Marlin W4A16-g64
            q4, s4 = quantize_w4a16_marlin(
                w_fp32,
                group_size=g4,
                awq_input_scale=awq_s,
                mse_clip_grid=self.mse_clip_grid,
                use_torch_cuda=self.use_torch_cuda,
            )
            w4_writers[gpu_id].write_array(
                f"{base_name}.qweight",
                q4,
                "UINT32",
                role=role,
                quant_scheme="marlin_w4a16_g64" if g4 == 64 else "marlin_w4a16_g128",
                group_size=g4,
                layer_idx=layer_idx,
            )
            w4_writers[gpu_id].write_array(
                f"{base_name}.scales",
                s4,
                "FP16",
                role=role,
                quant_scheme="marlin_w4a16_g64" if g4 == 64 else "marlin_w4a16_g128",
                group_size=g4,
                layer_idx=layer_idx,
            )

            # Fidelity profile: W8A16-g128
            q8, s8 = quantize_w8a16_groupwise(w_fp32, group_size=g8)
            w8_writers[gpu_id].write_array(
                f"{base_name}.qweight",
                q8,
                "INT8",
                role=role,
                quant_scheme="w8a16_g128",
                group_size=g8,
                layer_idx=layer_idx,
            )
            w8_writers[gpu_id].write_array(
                f"{base_name}.scales",
                s8,
                "FP16",
                role=role,
                quant_scheme="w8a16_g128",
                group_size=g8,
                layer_idx=layer_idx,
            )

            if record_quality and gpu_id == 0:
                w4_rec = dequantize_w4a16_marlin(q4, s4, g4)
                w8_rec = dequantize_w8a16_groupwise(q8, s8, g8)
                self.quality_samples.append(
                    {
                        "tensor": base_name,
                        "shape": [n, k],
                        "w4_cosine": round(cosine_similarity(w_fp32, w4_rec), 6),
                        "w4_snr_db": round(snr_db(w_fp32, w4_rec), 2),
                        "w8_cosine": round(cosine_similarity(w_fp32, w8_rec), 6),
                        "w8_snr_db": round(snr_db(w_fp32, w8_rec), 2),
                    }
                )

    def _pack_moe_3d_tensor(
        self,
        src_name: str,
        base_out_name: str,
        role_qw: str,
        role_sc: str,
        layer_idx: int,
        gpu_writers: Tuple[ShardWriter, ShardWriter],
        group_size: int = 128,
        record_quality: bool = False,
    ) -> None:
        """EP=2 pack fused 3D MoE tensor [E, N_out, K_in] -> gpu0 [0..E/2), gpu1 [E/2..E)."""
        raw_bf16 = self.cache.get_bf16_u16(src_name)
        num_experts, n_out, k_in = raw_bf16.shape
        assert num_experts % 2 == 0
        half_e = num_experts // 2
        g = group_size if (k_in % group_size == 0) else min(64, k_in)

        for gpu_id in (0, 1):
            e_start = 0 if gpu_id == 0 else half_e
            q_list = np.empty((half_e, k_in // 16, n_out * 2), dtype=np.uint32)
            s_list = np.empty((half_e, k_in // g, n_out), dtype=np.float16)
            for local_e in range(half_e):
                w_fp32 = bf16_u16_to_fp32(raw_bf16[e_start + local_e])
                q_e, s_e = quantize_w4a16_marlin(
                    w_fp32,
                    group_size=g,
                    mse_clip_grid=self.mse_clip_grid,
                    use_torch_cuda=self.use_torch_cuda,
                )
                q_list[local_e] = q_e
                s_list[local_e] = s_e
                if record_quality and gpu_id == 0 and local_e == 0:
                    w_rec = dequantize_w4a16_marlin(q_e, s_e, g)
                    self.quality_samples.append(
                        {
                            "tensor": f"{base_out_name}[expert=0]",
                            "shape": [n_out, k_in],
                            "w4_cosine": round(cosine_similarity(w_fp32, w_rec), 6),
                            "w4_snr_db": round(snr_db(w_fp32, w_rec), 2),
                        }
                    )
            gpu_writers[gpu_id].write_array(
                f"{base_out_name}.qweight",
                q_list,
                "UINT32",
                role=role_qw,
                quant_scheme="marlin_w4a16_g128" if g == 128 else "marlin_w4a16_g64",
                group_size=g,
                layer_idx=layer_idx,
            )
            gpu_writers[gpu_id].write_array(
                f"{base_out_name}.scales",
                s_list,
                "FP16",
                role=role_sc,
                quant_scheme="marlin_w4a16_g128" if g == 128 else "marlin_w4a16_g64",
                group_size=g,
                layer_idx=layer_idx,
            )
        self.consumed.add(src_name)

    def _pack_engram_shards(self, writers: List[ShardWriter]) -> Tuple[List[Dict], List[TensorRecord]]:
        """Stream 128-part Layer-1 PLE/Engram embedding -> engram_fp8.bin (+ optional engram_bf16.bin)."""
        engram_pat = re.compile(
            r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
        )
        matched: List[Tuple[int, int, str]] = []
        for name in self.weight_map:
            m = engram_pat.match(name)
            if m:
                matched.append((int(m.group(2)), int(m.group(1)), name))
        if not matched:
            return [], []

        matched.sort(key=lambda x: x[0])
        ple_layer_idx = matched[0][1]
        total_rows = 0
        head_dim = 0

        fp8_writer = ShardWriter(self.out_dir, "engram_fp8.bin", "engram_fp8", gpu_id=-1)
        bf16_writer = (
            ShardWriter(self.out_dir, "engram_bf16.bin", "engram_bf16", gpu_id=-1)
            if self.write_engram_bf16
            else None
        )

        fp8_table_off = fp8_writer.begin_streamed_tensor(PACK_PAGE_ALIGNMENT)
        bf16_table_off = (
            bf16_writer.begin_streamed_tensor(PACK_PAGE_ALIGNMENT) if bf16_writer else 0
        )
        all_scales: List[np.ndarray] = []

        for idx, (_, _, name) in enumerate(matched):
            arr_bf16 = self.cache.get_bf16_u16(name)  # [rows, 128]
            rows, dim = arr_bf16.shape
            total_rows += rows
            head_dim = dim

            if bf16_writer is not None:
                bf16_writer.append_raw(memoryview(np.ascontiguousarray(arr_bf16)).cast("B"))

            # Quantize in 65536-row chunks to keep RAM tiny
            chunk_rows = 65536
            shard_scales = np.empty(rows, dtype=np.float16)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                sub_fp32 = bf16_u16_to_fp32(arr_bf16[r0:r1])
                fp8_chunk, sc_chunk = quantize_engram_rows_fp8(
                    sub_fp32, use_torch_cuda=self.use_torch_cuda
                )
                fp8_writer.append_raw(memoryview(fp8_chunk).cast("B"))
                shard_scales[r0:r1] = sc_chunk
                if self.verify_sample_metrics and idx == 0 and r0 == 0:
                    rec = dequantize_engram_rows_fp8(fp8_chunk[:256], sc_chunk[:256])
                    self.quality_samples.append(
                        {
                            "tensor": "layers.1.ple.engram_fp8[sample=256]",
                            "shape": [256, dim],
                            "fp8_cosine": round(cosine_similarity(sub_fp32[:256], rec), 6),
                            "fp8_snr_db": round(snr_db(sub_fp32[:256], rec), 2),
                        }
                    )
            all_scales.append(shard_scales)
            self.consumed.add(name)
            if (idx + 1) % 16 == 0 or (idx + 1) == len(matched):
                print(f"[q4pack] Engram shards packed: {idx + 1}/{len(matched)}", flush=True)

        fp8_writer.end_streamed_tensor(
            "engram.table",
            fp8_table_off,
            dtype="FP8_E4M3",
            shape=[total_rows, head_dim],
            role="engram_table",
            quant_scheme="fp8_e4m3_block",
            group_size=head_dim,
            layer_idx=ple_layer_idx,
        )
        scales_cat = np.concatenate(all_scales, axis=0)
        fp8_writer.write_array(
            "engram.scales",
            scales_cat,
            "FP16",
            role="engram_scales",
            quant_scheme="fp8_e4m3_block",
            group_size=head_dim,
            layer_idx=ple_layer_idx,
            alignment=PACK_PAGE_ALIGNMENT,
        )

        shard_metas = [fp8_writer.finalize()]
        records = list(fp8_writer.records)
        if bf16_writer is not None:
            bf16_writer.end_streamed_tensor(
                "engram.table_bf16",
                bf16_table_off,
                dtype="BF16",
                shape=[total_rows, head_dim],
                role="engram_table",
                quant_scheme="none",
                group_size=0,
                layer_idx=ple_layer_idx,
            )
            shard_metas.append(bf16_writer.finalize())
            records.extend(bf16_writer.records)
        return shard_metas, records

    def _pack_vision_tower(self) -> Tuple[Optional[Dict], List[TensorRecord]]:
        """Stream all model.visual.* tensors lossless BF16 into host_vit_bf16.bin in execution order."""
        vit_names = [n for n in self.weight_map if n.startswith("model.visual.")]
        if not vit_names:
            return None, []

        def _vit_sort_key(n: str) -> Tuple[int, int, str]:
            if "patch_embed" in n:
                return (0, 0, n)
            if "pos_embed" in n:
                return (1, 0, n)
            m = re.search(r"blocks\.(\d+)\.", n)
            if m:
                return (2, int(m.group(1)), n)
            if "merger" in n:
                return (3, 0, n)
            return (4, 0, n)

        vit_names.sort(key=_vit_sort_key)
        vit_writer = ShardWriter(self.out_dir, "host_vit_bf16.bin", "host_vit_bf16", gpu_id=-1)
        for name in vit_names:
            info = self.cache.get_info(name)
            if info["dtype"] == "BF16":
                raw = self.cache.get_raw_bytes(name)
                vit_writer.write_bytes(
                    name=name,
                    raw=raw,
                    dtype="BF16",
                    shape=info["shape"],
                    role="vision_tower",
                    layer_idx=-1,
                )
            else:
                # Normalize any FP32 bias/norm to BF16 or preserve exact dtype
                arr_f32 = self.cache.get_fp32(name)
                vit_writer.write_array(
                    name=name,
                    arr=fp32_to_bf16_u16(arr_f32),
                    dtype_tag="BF16",
                    role="vision_tower",
                    layer_idx=-1,
                    shape_override=arr_f32.shape,
                )
            self.consumed.add(name)
        return vit_writer.finalize(), list(vit_writer.records)

    def _pack_token_embed(self) -> Tuple[Optional[Dict], List[TensorRecord]]:
        embed_name = "model.language_model.embed_tokens.weight"
        if embed_name not in self.weight_map:
            return None, []
        info = self.cache.get_info(embed_name)
        emb_writer = ShardWriter(self.out_dir, "host_embed_bf16.bin", "host_embed_bf16", gpu_id=-1)
        if info["dtype"] == "BF16":
            emb_writer.write_bytes(
                name="embed_tokens.weight",
                raw=self.cache.get_raw_bytes(embed_name),
                dtype="BF16",
                shape=info["shape"],
                role="token_embed",
                alignment=PACK_PAGE_ALIGNMENT,
            )
        else:
            arr = self.cache.get_fp32(embed_name)
            emb_writer.write_array(
                name="embed_tokens.weight",
                arr=fp32_to_bf16_u16(arr),
                dtype_tag="BF16",
                role="token_embed",
                alignment=PACK_PAGE_ALIGNMENT,
                shape_override=arr.shape,
            )
        self.consumed.add(embed_name)
        return emb_writer.finalize(), list(emb_writer.records)

    def pack_all(self) -> Dict:
        t0 = time.time()
        self.out_dir.mkdir(parents=True, exist_ok=True)

        qflags = QUANT_FLAG_SYMMETRIC_ZP8 | QUANT_FLAG_FP16_SCALES
        if self.calib_scales:
            qflags |= QUANT_FLAG_AWQ_SCALED

        gpu0 = ShardWriter(self.out_dir, "gpu0.bin", "gpu_moe", gpu_id=0, quant_flags=qflags)
        gpu1 = ShardWriter(self.out_dir, "gpu1.bin", "gpu_moe", gpu_id=1, quant_flags=qflags)
        w4_g0 = ShardWriter(self.out_dir, "dense_w4_gpu0.bin", "dense_w4", gpu_id=0, quant_flags=qflags)
        w4_g1 = ShardWriter(self.out_dir, "dense_w4_gpu1.bin", "dense_w4", gpu_id=1, quant_flags=qflags)
        w8_g0 = ShardWriter(self.out_dir, "dense_w8_gpu0.bin", "dense_w8", gpu_id=0, quant_flags=qflags)
        w8_g1 = ShardWriter(self.out_dir, "dense_w8_gpu1.bin", "dense_w8", gpu_id=1, quant_flags=qflags)

        gpu_writers = (gpu0, gpu1)
        w4_writers = (w4_g0, w4_g1)
        w8_writers = (w8_g0, w8_g1)

        shard_metas: List[Dict] = []
        all_records: List[TensorRecord] = []

        # 1. Tier-1 Host Lossless BF16 Token Embedding & Vision Tower
        emb_meta, emb_recs = self._pack_token_embed()
        if emb_meta:
            shard_metas.append(emb_meta)
            all_records.extend(emb_recs)

        vit_meta, vit_recs = self._pack_vision_tower()
        if vit_meta:
            shard_metas.append(vit_meta)
            all_records.extend(vit_recs)

        # 2. Layer-1 PLE/Engram 128-part embedding table
        eng_metas, eng_recs = self._pack_engram_shards([])
        shard_metas.extend(eng_metas)
        all_records.extend(eng_recs)

        # 3. Stream remaining LLM + MTP tensors grouped by safetensors shard (low RAM!)
        by_shard: Dict[str, List[str]] = {}
        for name, sfile in self.weight_map.items():
            if name in self.consumed:
                continue
            by_shard.setdefault(sfile, []).append(name)

        sorted_shards = sorted(by_shard.keys())
        for s_idx, sfile in enumerate(sorted_shards, start=1):
            print(f"[q4pack] Streaming shard {s_idx}/{len(sorted_shards)}: {sfile}", flush=True)
            for name in sorted(by_shard[sfile]):
                if name in self.consumed:
                    continue
                self._process_llm_tensor(name, gpu_writers, w4_writers, w8_writers)
            gc.collect()

        # Verify 100% tensor coverage!
        unmapped = sorted(set(self.weight_map.keys()) - self.consumed)
        if unmapped:
            raise RuntimeError(
                f"{len(unmapped)} checkpoint tensors were not mapped into .q4pack! "
                f"First 10: {unmapped[:10]}"
            )

        for writer in (gpu0, gpu1, w4_g0, w4_g1, w8_g0, w8_g1):
            shard_metas.append(writer.finalize())
            all_records.extend(writer.records)

        self.cache.close_all()

        # Copy metadata/tokenizer files into out_dir for standalone serving
        for meta_file in (
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "tiktoken.model",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja",
        ):
            src = self.hf_dir / meta_file
            if src.exists():
                shutil.copy2(src, self.out_dir / meta_file)

        manifest = {
            "format_version": PACK_FORMAT_VERSION,
            "packed_at_unix": int(time.time()),
            "pack_elapsed_sec": round(time.time() - t0, 2),
            "marlin_layout": {"tile_k": 16, "tile_n": 64, "nibble_order": [0, 2, 4, 6, 1, 3, 5, 7]},
            "model_config": {
                "num_hidden_layers": int(self.text_cfg.get("num_hidden_layers", 40)),
                "hidden_size": int(self.text_cfg.get("hidden_size", 2048)),
                "vocab_size": int(self.text_cfg.get("vocab_size", 248320)),
                "num_experts": int(self.text_cfg.get("num_experts", 256)),
                "num_experts_per_tok": int(self.text_cfg.get("num_experts_per_tok", 8)),
                "moe_intermediate_size": int(self.text_cfg.get("moe_intermediate_size", 512)),
                "shared_expert_intermediate_size": int(
                    self.text_cfg.get("shared_expert_intermediate_size", 512)
                ),
                "hc_count": int(self.text_cfg.get("hc_count", 4)),
                "hc_lowrank": int(self.text_cfg.get("hc_lowrank", 256)),
            },
            "engram_metadata": self.engram_meta,
            "quality_samples": self.quality_samples,
            "shards": shard_metas,
            "tensors": [r.to_dict() for r in all_records],
        }
        (self.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return manifest

    def _write_replicated_bf16(
        self,
        out_name: str,
        arr_bf16_u16: np.ndarray,
        role: str,
        layer_idx: int,
        gpu_writers: Tuple[ShardWriter, ShardWriter],
    ) -> None:
        for w in gpu_writers:
            w.write_array(out_name, arr_bf16_u16, "BF16", role=role, layer_idx=layer_idx)

    def _process_llm_tensor(
        self,
        name: str,
        gpu_writers: Tuple[ShardWriter, ShardWriter],
        w4_writers: Tuple[ShardWriter, ShardWriter],
        w8_writers: Tuple[ShardWriter, ShardWriter],
    ) -> None:
        short = _strip_prefix(name)
        is_mtp = short.startswith("mtp.")
        layer_idx = -1 if is_mtp else _extract_layer_idx(short)
        sample_q = self.verify_sample_metrics and (layer_idx in (0, 3) or short == "lm_head.weight")

        # 1. Routed MoE Experts (fused 3D: [E, 2*I, H] and [E, H, I]) -> EP=2 gpu0/gpu1
        if short.endswith(".mlp.experts.gate_up_proj"):
            self._pack_moe_3d_tensor(
                name,
                short[: -len("_proj")],
                "moe_gate_up_qweight",
                "moe_gate_up_scales",
                layer_idx,
                gpu_writers,
                group_size=128,
                record_quality=sample_q,
            )
            return
        if short.endswith(".mlp.experts.down_proj"):
            self._pack_moe_3d_tensor(
                name,
                short[: -len("_proj")],
                "moe_down_qweight",
                "moe_down_scales",
                layer_idx,
                gpu_writers,
                group_size=128,
                record_quality=sample_q,
            )
            return

        # 2. Shared Expert (fuse gate_proj + up_proj per GPU under TP=2!)
        if short.endswith(".mlp.shared_expert.gate_proj.weight"):
            up_name = name[: -len("gate_proj.weight")] + "up_proj.weight"
            gate_f32 = self.cache.get_fp32(name)  # [I_s, H]
            up_f32 = self.cache.get_fp32(up_name)  # [I_s, H]
            half = gate_f32.shape[0] // 2
            g0 = np.concatenate([gate_f32[:half], up_f32[:half]], axis=0)
            g1 = np.concatenate([gate_f32[half:], up_f32[half:]], axis=0)
            base = short[: -len("gate_proj.weight")] + "gate_up"
            self._write_dual_dense_linear(
                base, g0, g1, "shared_expert", layer_idx, w4_writers, w8_writers,
                record_quality=sample_q,
            )
            self.consumed.add(name)
            self.consumed.add(up_name)
            return
        if short.endswith(".mlp.shared_expert.up_proj.weight"):
            # Handled together with gate_proj when gate_proj is visited; if up_proj appeared first:
            gate_name = name[: -len("up_proj.weight")] + "gate_proj.weight"
            if gate_name not in self.consumed:
                self._process_llm_tensor(gate_name, gpu_writers, w4_writers, w8_writers)
            return
        if short.endswith(".mlp.shared_expert.down_proj.weight"):
            w = self.cache.get_fp32(name)  # [H, I_s] -> col-parallel TP=2
            half = w.shape[1] // 2
            self._write_dual_dense_linear(
                short[: -len(".weight")],
                w[:, :half],
                w[:, half:],
                "shared_expert",
                layer_idx,
                w4_writers,
                w8_writers,
            )
            self.consumed.add(name)
            return

        # 3. MoE Router & Shared Expert Gate (replicated BF16 on both GPUs for zero-dispatch EP=2)
        if short.endswith(".mlp.gate.weight") or short.endswith(".mlp.shared_expert_gate.weight"):
            self._write_replicated_bf16(
                short, self.cache.get_bf16_u16(name), "moe_router", layer_idx, gpu_writers
            )
            self.consumed.add(name)
            return

        # 4. Gated DeltaNet (linear_attn.*)
        if ".linear_attn.in_proj_qkv.weight" in short:
            w = self.cache.get_fp32(name)  # [8192, 2048]
            g0, g1 = _split_deltanet_qkv_tp2(w, self.dn_q_dim, self.dn_k_dim, self.dn_v_dim)
            self._write_dual_dense_linear(
                short[: -len(".weight")], g0, g1, "deltanet_weight", layer_idx,
                w4_writers, w8_writers, record_quality=sample_q,
            )
            self.consumed.add(name)
            return
        if ".linear_attn.conv1d.weight" in short:
            arr = self.cache.get_bf16_u16(name)  # [8192, 1, 4]
            g0, g1 = _split_deltanet_qkv_tp2(arr, self.dn_q_dim, self.dn_k_dim, self.dn_v_dim)
            gpu_writers[0].write_array(short, g0, "BF16", role="deltanet_weight", layer_idx=layer_idx)
            gpu_writers[1].write_array(short, g1, "BF16", role="deltanet_weight", layer_idx=layer_idx)
            self.consumed.add(name)
            return
        if ".linear_attn.in_proj_z.weight" in short:
            w = self.cache.get_fp32(name)  # [4096, 2048] row-parallel TP=2
            half = w.shape[0] // 2
            self._write_dual_dense_linear(
                short[: -len(".weight")], w[:half], w[half:], "deltanet_weight", layer_idx,
                w4_writers, w8_writers,
            )
            self.consumed.add(name)
            return
        if ".linear_attn.out_proj.weight" in short:
            w = self.cache.get_fp32(name)  # [2048, 4096] col-parallel TP=2
            half = w.shape[1] // 2
            self._write_dual_dense_linear(
                short[: -len(".weight")], w[:, :half], w[:, half:], "deltanet_weight", layer_idx,
                w4_writers, w8_writers,
            )
            self.consumed.add(name)
            return
        if ".linear_attn.in_proj_a.weight" in short or ".linear_attn.in_proj_b.weight" in short:
            arr = self.cache.get_bf16_u16(name)  # [32, 2048] TP=2 lossless BF16
            half = arr.shape[0] // 2
            gpu_writers[0].write_array(short, arr[:half], "BF16", role="deltanet_weight", layer_idx=layer_idx)
            gpu_writers[1].write_array(short, arr[half:], "BF16", role="deltanet_weight", layer_idx=layer_idx)
            self.consumed.add(name)
            return
        if ".linear_attn.A_log" in short or ".linear_attn.dt_bias" in short:
            arr_f32 = self.cache.get_fp32(name)  # [32] -> TP=2 FP32
            half = arr_f32.shape[0] // 2
            gpu_writers[0].write_array(short, arr_f32[:half], "FP32", role="deltanet_weight", layer_idx=layer_idx)
            gpu_writers[1].write_array(short, arr_f32[half:], "FP32", role="deltanet_weight", layer_idx=layer_idx)
            self.consumed.add(name)
            return
        if ".linear_attn.norm.weight" in short:
            self._write_replicated_bf16(
                short, self.cache.get_bf16_u16(name), "norm_weight", layer_idx, gpu_writers
            )
            self.consumed.add(name)
            return

        # 5. QSA Full Attention + Indexer (self_attn.*)
        if any(
            short.endswith(sfx)
            for sfx in (".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight")
        ):
            w = self.cache.get_fp32(name)  # Row-parallel TP=2 (q_proj is already per-head interleaved!)
            half = w.shape[0] // 2
            role = "mtp_weight" if is_mtp else "qsa_attn_weight"
            self._write_dual_dense_linear(
                short[: -len(".weight")], w[:half], w[half:], role, layer_idx,
                w4_writers, w8_writers, record_quality=(sample_q and short.endswith("q_proj.weight")),
            )
            self.consumed.add(name)
            return
        if short.endswith(".self_attn.o_proj.weight"):
            w = self.cache.get_fp32(name)  # Col-parallel TP=2
            half = w.shape[1] // 2
            role = "mtp_weight" if is_mtp else "qsa_attn_weight"
            self._write_dual_dense_linear(
                short[: -len(".weight")], w[:, :half], w[:, half:], role, layer_idx,
                w4_writers, w8_writers,
            )
            self.consumed.add(name)
            return
        if short.endswith(".self_attn.indexer.index_qk_proj.weight"):
            w = self.cache.get_fp32(name)  # Replicated on both GPUs so Top-512 selection is zero-comm
            role = "mtp_weight" if is_mtp else "qsa_indexer_weight"
            self._write_dual_dense_linear(
                short[: -len(".weight")], w, w, role, layer_idx, w4_writers, w8_writers,
            )
            self.consumed.add(name)
            return
        if any(
            short.endswith(sfx)
            for sfx in (
                ".self_attn.q_norm.weight",
                ".self_attn.k_norm.weight",
                ".self_attn.indexer.q_layernorm.weight",
                ".self_attn.indexer.k_layernorm.weight",
            )
        ):
            self._write_replicated_bf16(
                short, self.cache.get_bf16_u16(name), "norm_weight", layer_idx, gpu_writers
            )
            self.consumed.add(name)
            return

        # 6. 4-Stream Hyper-Connections (attn_hyper_connection, mlp_hyper_connection, hyper_connection_mixer)
        if "hyper_connection" in short:
            norm_short = short[: -len(".weight")] if short.endswith(".weight") else short
            if norm_short.endswith("input_mix_weight_down") or norm_short.endswith("input_mix_weight_up"):
                w = self.cache.get_fp32(name)  # Replicated on both GPUs (eliminates 80 AllReduces/tok!)
                role = "mtp_weight" if is_mtp else "hyper_connection"
                self._write_dual_dense_linear(
                    norm_short, w, w, role, layer_idx, w4_writers, w8_writers,
                    record_quality=(sample_q and "attn_hyper_connection.input_mix_weight_down" in norm_short),
                )
            else:
                # hc_norm[8192] or block_inject_weight[4, 8192] -> lossless BF16 replicated
                self._write_replicated_bf16(
                    norm_short, self.cache.get_bf16_u16(name), "hyper_connection", layer_idx, gpu_writers
                )
            self.consumed.add(name)
            return

        # 7. Layer-1 PLE GPU Projections & Hash Metadata (layers.1.ple.*)
        if ".ple." in short:
            if short.endswith(".key_proj.weight") or short.endswith(".value_proj.weight"):
                w = self.cache.get_fp32(name)  # Replicated on both GPUs
                self._write_dual_dense_linear(
                    short[: -len(".weight")], w, w, "ple_projection", layer_idx, w4_writers, w8_writers
                )
            elif any(
                short.endswith(k)
                for k in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
            ):
                arr_i64 = self.cache.get_int64(name)
                key_leaf = short.split(".")[-1]
                self.engram_meta[key_leaf] = [int(x) for x in arr_i64.tolist()]
                for w in gpu_writers:
                    w.write_array(short, arr_i64, "INT64", role="ple_projection", layer_idx=layer_idx)
            else:
                # ple.conv1d.weight[8192,1,4], ple.norm_{conv,key,query}.weight[8192] -> replicated BF16
                self._write_replicated_bf16(
                    short, self.cache.get_bf16_u16(name), "ple_projection", layer_idx, gpu_writers
                )
            self.consumed.add(name)
            return

        # 8. MTP top-level projections & norms (mtp.fc_embedding, mtp.fc_hidden, mtp.pre_fc_norm_*)
        if is_mtp:
            if short.endswith("fc_embedding.weight") or short.endswith("fc_hidden.weight"):
                w = self.cache.get_fp32(name)
                self._write_dual_dense_linear(
                    short[: -len(".weight")], w, w, "mtp_weight", -1, w4_writers, w8_writers
                )
            else:
                self._write_replicated_bf16(
                    short, self.cache.get_bf16_u16(name), "mtp_weight", -1, gpu_writers
                )
            self.consumed.add(name)
            return

        # 9. lm_head.weight [248320, 2048] -> TP=2 row-parallel [0:124160] / [124160:248320]
        if short == "lm_head.weight":
            w = self.cache.get_fp32(name)
            half = w.shape[0] // 2
            self._write_dual_dense_linear(
                "lm_head", w[:half], w[half:], "lm_head", -1,
                w4_writers, w8_writers, record_quality=True,
            )
            self.consumed.add(name)
            return

        raise KeyError(f"Unrecognized Qwen4 checkpoint tensor: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack Qwen4-35B-A3B BF16 Safetensors into dual-profile .q4pack"
    )
    parser.add_argument("--hf-dir", type=Path, required=True, help="HF BF16 checkpoint directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output .q4pack directory")
    parser.add_argument(
        "--engram-bf16",
        action="store_true",
        help="Also emit 4096B-aligned lossless engram_bf16.bin for --engram-mode nvme-bf16",
    )
    parser.add_argument("--calib-scales", type=Path, default=None, help="Optional AWQ scales .npz")
    parser.add_argument("--mse-grid", type=int, default=12, help="MSE clipping grid steps (default 12)")
    parser.add_argument("--torch-cuda", action="store_true", help="Accelerate quantization on CUDA")
    args = parser.parse_args()

    packer = Q4Packer(
        hf_dir=args.hf_dir,
        out_dir=args.out_dir,
        write_engram_bf16=args.engram_bf16,
        calib_scales_path=args.calib_scales,
        mse_clip_grid=args.mse_grid,
        use_torch_cuda=args.torch_cuda,
    )
    manifest = packer.pack_all()
    print(f"[q4pack] Packed {len(manifest['tensors'])} tensors into {args.out_dir} "
          f"in {manifest['pack_elapsed_sec']}s")
    for s in manifest["shards"]:
        gib = s["file_bytes"] / (1024 ** 3)
        print(f"  - {s['filename']:22s} ({s['kind']:16s}): {gib:6.3f} GiB  ({s['num_tensors']} tensors)")
    if manifest["quality_samples"]:
        print("[q4pack] Quantization quality spot-checks:")
        for q in manifest["quality_samples"]:
            print(" ", q)


if __name__ == "__main__":
    main()
