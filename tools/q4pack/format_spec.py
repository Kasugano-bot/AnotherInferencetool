"""Binary .q4pack shard specification, CRC64-ECMA, ShardWriter, and zero-copy Safetensors reader.

Matches include/ait/pack_format.h and src/core/pack_loader.cpp byte-for-byte.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PACK_MAGIC = b"Q4PK0001"
PACK_FORMAT_VERSION = 1
PACK_PAGE_ALIGNMENT = 4096
TENSOR_ALIGNMENT = 256
MARLIN_TILE_K = 16
MARLIN_TILE_N = 64

SHARD_KIND_IDS = {
    "gpu_moe": 0,
    "dense_w4": 1,
    "dense_w8": 2,
    "host_embed_bf16": 3,
    "host_vit_bf16": 4,
    "engram_fp8": 5,
    "engram_bf16": 6,
}

# Bit flags for PackShardHeader.quant_flags
QUANT_FLAG_AWQ_SCALED = 1 << 0
QUANT_FLAG_SYMMETRIC_ZP8 = 1 << 1
QUANT_FLAG_FP16_SCALES = 1 << 2

# Header prefix up to header_crc64 (64 bytes):
#   8s magic, I version, I shard_kind, i gpu_id, I alignment,
#   Q total_file_bytes, Q payload_offset, Q payload_bytes, Q num_tensors
_HEADER_PREFIX_FMT = "<8sIIiIQQQQ"
_HEADER_SUFFIX_FMT = "<QIIII"
_HEADER_PREFIX_SIZE = struct.calcsize(_HEADER_PREFIX_FMT)  # 56 bytes
assert _HEADER_PREFIX_SIZE == 56
assert _HEADER_PREFIX_SIZE + struct.calcsize(_HEADER_SUFFIX_FMT) == 80


def _make_crc64_table() -> List[int]:
    poly = 0x42F0E1EBA9EA3693
    table = []
    for byte in range(256):
        crc = byte << 56
        for _ in range(8):
            if crc & (1 << 63):
                crc = ((crc << 1) ^ poly) & 0xFFFFFFFFFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFFFFFFFFFF
        table.append(crc)
    return table


_CRC64_TABLE = _make_crc64_table()


def compute_crc64(data: bytes) -> int:
    """CRC64-ECMA matching C++ ait::compute_crc64() byte-for-byte."""
    crc = 0
    for b in data:
        idx = ((crc >> 56) ^ b) & 0xFF
        crc = (((crc << 8) & 0xFFFFFFFFFFFFFFFF) ^ _CRC64_TABLE[idx])
    return crc


def build_shard_header(
    shard_kind: str,
    gpu_id: int,
    payload_bytes: int,
    num_tensors: int,
    quant_flags: int = QUANT_FLAG_SYMMETRIC_ZP8 | QUANT_FLAG_FP16_SCALES,
) -> bytes:
    """Build a 4096-byte PackShardHeader matching include/ait/pack_format.h."""
    kind_id = SHARD_KIND_IDS[shard_kind]
    total_file_bytes = PACK_PAGE_ALIGNMENT + payload_bytes
    prefix = struct.pack(
        _HEADER_PREFIX_FMT,
        PACK_MAGIC,
        PACK_FORMAT_VERSION,
        kind_id,
        gpu_id,
        PACK_PAGE_ALIGNMENT,
        total_file_bytes,
        PACK_PAGE_ALIGNMENT,
        payload_bytes,
        num_tensors,
    )
    # NOTE: C++ struct PackShardHeader has 8-byte alignment for uint64_t fields:
    # magic(0..8), format_version(8..12), shard_kind(12..16), gpu_id(16..20), alignment(20..24),
    # total_file_bytes(24..32), payload_offset(32..40), payload_bytes(40..48),
    # num_tensors(48..56), header_crc64(56..64), marlin_tile_k(64..68), marlin_tile_n(68..72),
    # quant_flags(72..76), reserved_u32(76..80), reserved(80..4096).
    crc = compute_crc64(prefix)
    suffix = struct.pack(
        _HEADER_SUFFIX_FMT,
        crc,
        MARLIN_TILE_K,
        MARLIN_TILE_N,
        quant_flags,
        0,
    )
    raw = prefix + suffix
    assert len(raw) == 80
    return raw + b"\x00" * (PACK_PAGE_ALIGNMENT - len(raw))


def validate_shard_header_bytes(header_bytes: bytes, actual_file_size: int = 0) -> Dict[str, int]:
    """Validate a 4096-byte PackShardHeader read from disk."""
    if len(header_bytes) != PACK_PAGE_ALIGNMENT:
        raise ValueError(f"Expected 4096-byte header, got {len(header_bytes)}")
    prefix = header_bytes[:_HEADER_PREFIX_SIZE]
    (
        magic,
        ver,
        kind_id,
        gpu_id,
        align,
        total_bytes,
        payload_off,
        payload_bytes,
        num_tensors,
    ) = struct.unpack(_HEADER_PREFIX_FMT, prefix)
    crc, tile_k, tile_n, qflags, _ = struct.unpack(
        _HEADER_SUFFIX_FMT, header_bytes[_HEADER_PREFIX_SIZE:80]
    )
    if magic != PACK_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if ver != PACK_FORMAT_VERSION:
        raise ValueError(f"Unsupported format_version: {ver}")
    if align != PACK_PAGE_ALIGNMENT or payload_off != PACK_PAGE_ALIGNMENT:
        raise ValueError(f"Invalid alignment/payload_offset: {align}/{payload_off}")
    expected_crc = compute_crc64(prefix)
    if crc != expected_crc:
        raise ValueError(f"CRC64 mismatch: got {crc:#x}, expected {expected_crc:#x}")
    if actual_file_size and actual_file_size < payload_off + payload_bytes:
        raise ValueError(
            f"Truncated shard: file={actual_file_size}, expected>={payload_off + payload_bytes}"
        )
    return {
        "format_version": ver,
        "shard_kind": kind_id,
        "gpu_id": gpu_id,
        "total_file_bytes": total_bytes,
        "payload_offset": payload_off,
        "payload_bytes": payload_bytes,
        "num_tensors": num_tensors,
        "marlin_tile_k": tile_k,
        "marlin_tile_n": tile_n,
        "quant_flags": qflags,
    }


@dataclass
class TensorRecord:
    name: str
    shard: str
    offset: int
    nbytes: int
    dtype: str
    quant_scheme: str
    group_size: int
    shape: List[int]
    role: str
    layer_idx: int = -1
    gpu_id: int = -1

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "shard": self.shard,
            "offset": self.offset,
            "nbytes": self.nbytes,
            "dtype": self.dtype,
            "quant_scheme": self.quant_scheme,
            "group_size": self.group_size,
            "shape": list(self.shape),
            "role": self.role,
            "layer_idx": self.layer_idx,
            "gpu_id": self.gpu_id,
        }


class ShardWriter:
    """Streaming 4096B-header + aligned binary writer for a single .q4pack shard."""

    def __init__(
        self,
        out_dir: Path,
        filename: str,
        shard_kind: str,
        gpu_id: int = -1,
        quant_flags: int = QUANT_FLAG_SYMMETRIC_ZP8 | QUANT_FLAG_FP16_SCALES,
    ) -> None:
        self.path = Path(out_dir) / filename
        self.filename = filename
        self.shard_kind = shard_kind
        self.gpu_id = gpu_id
        self.quant_flags = quant_flags
        self.records: List[TensorRecord] = []
        self._fp = open(self.path, "wb")
        # Reserve 4096-byte header page
        self._fp.write(b"\x00" * PACK_PAGE_ALIGNMENT)
        self._offset = PACK_PAGE_ALIGNMENT

    def _pad_to(self, alignment: int) -> None:
        rem = self._offset % alignment
        if rem:
            pad = alignment - rem
            self._fp.write(b"\x00" * pad)
            self._offset += pad

    def write_bytes(
        self,
        name: str,
        raw: bytes | memoryview,
        dtype: str,
        shape: Sequence[int],
        role: str,
        quant_scheme: str = "none",
        group_size: int = 0,
        layer_idx: int = -1,
        alignment: int = TENSOR_ALIGNMENT,
    ) -> TensorRecord:
        self._pad_to(alignment)
        start = self._offset
        self._fp.write(raw)
        nbytes = len(raw)
        self._offset += nbytes
        rec = TensorRecord(
            name=name,
            shard=self.filename,
            offset=start,
            nbytes=nbytes,
            dtype=dtype,
            quant_scheme=quant_scheme,
            group_size=group_size,
            shape=[int(x) for x in shape],
            role=role,
            layer_idx=layer_idx,
            gpu_id=self.gpu_id,
        )
        self.records.append(rec)
        return rec

    def write_array(
        self,
        name: str,
        arr: np.ndarray,
        dtype_tag: str,
        role: str,
        quant_scheme: str = "none",
        group_size: int = 0,
        layer_idx: int = -1,
        alignment: int = TENSOR_ALIGNMENT,
        shape_override: Optional[Sequence[int]] = None,
    ) -> TensorRecord:
        contig = np.ascontiguousarray(arr)
        shape = shape_override if shape_override is not None else contig.shape
        return self.write_bytes(
            name=name,
            raw=memoryview(contig).cast("B"),
            dtype=dtype_tag,
            shape=shape,
            role=role,
            quant_scheme=quant_scheme,
            group_size=group_size,
            layer_idx=layer_idx,
            alignment=alignment,
        )

    def begin_streamed_tensor(self, alignment: int = PACK_PAGE_ALIGNMENT) -> int:
        self._pad_to(alignment)
        return self._offset

    def append_raw(self, raw: bytes | memoryview) -> None:
        self._fp.write(raw)
        self._offset += len(raw)

    def end_streamed_tensor(
        self,
        name: str,
        start_offset: int,
        dtype: str,
        shape: Sequence[int],
        role: str,
        quant_scheme: str = "none",
        group_size: int = 0,
        layer_idx: int = -1,
    ) -> TensorRecord:
        nbytes = self._offset - start_offset
        rec = TensorRecord(
            name=name,
            shard=self.filename,
            offset=start_offset,
            nbytes=nbytes,
            dtype=dtype,
            quant_scheme=quant_scheme,
            group_size=group_size,
            shape=[int(x) for x in shape],
            role=role,
            layer_idx=layer_idx,
            gpu_id=self.gpu_id,
        )
        self.records.append(rec)
        return rec

    def finalize(self) -> Dict:
        # Pad final file size to 4096B multiple so O_DIRECT works up to EOF.
        self._pad_to(PACK_PAGE_ALIGNMENT)
        payload_bytes = self._offset - PACK_PAGE_ALIGNMENT
        header = build_shard_header(
            shard_kind=self.shard_kind,
            gpu_id=self.gpu_id,
            payload_bytes=payload_bytes,
            num_tensors=len(self.records),
            quant_flags=self.quant_flags,
        )
        self._fp.seek(0)
        self._fp.write(header)
        self._fp.flush()
        self._fp.close()
        return {
            "filename": self.filename,
            "kind": self.shard_kind,
            "gpu_id": self.gpu_id,
            "file_bytes": self._offset,
            "payload_bytes": payload_bytes,
            "num_tensors": len(self.records),
            "checksum": f"{compute_crc64(header[:_HEADER_PREFIX_SIZE]):016x}",
        }


# ---------------------------------------------------------------------------
# Zero-dependency mmap Safetensors reader (streams tensors without loading shard)
# ---------------------------------------------------------------------------

def bf16_u16_to_fp32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bits to float32 via exact bit shift."""
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def fp32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert float32 to raw uint16 BF16 bits using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    # Preserve NaNs cleanly
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return np.where(is_nan, ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16), rounded)


class SafetensorsMmap:
    """Fast read-only mmap reader for HuggingFace .safetensors files."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        (header_len,) = struct.unpack_from("<Q", self._mm, 0)
        self._payload_base = 8 + header_len
        raw_hdr = self._mm[8 : 8 + header_len]
        hdr = json.loads(raw_hdr.decode("utf-8"))
        self.metadata = hdr.pop("__metadata__", {})
        self.tensors: Dict[str, Dict] = hdr

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "SafetensorsMmap":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def keys(self) -> List[str]:
        return list(self.tensors.keys())

    def get_raw_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        b0, b1 = info["data_offsets"]
        return memoryview(self._mm)[self._payload_base + b0 : self._payload_base + b1]

    def get_bf16_u16(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        if info["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 for {name}, got {info['dtype']}")
        raw = self.get_raw_bytes(name)
        return np.frombuffer(raw, dtype=np.uint16).reshape(info["shape"])

    def get_fp32(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        dtype = info["dtype"]
        shape = info["shape"]
        raw = self.get_raw_bytes(name)
        if dtype == "BF16":
            return bf16_u16_to_fp32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "I64":
            return np.frombuffer(raw, dtype=np.int64).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def get_int64(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        if info["dtype"] != "I64":
            raise ValueError(f"Expected I64 for {name}, got {info['dtype']}")
        raw = self.get_raw_bytes(name)
        return np.frombuffer(raw, dtype=np.int64).reshape(info["shape"]).copy()
