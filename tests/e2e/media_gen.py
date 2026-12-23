#!/usr/bin/env python3
"""Zero-dependency deterministic multimodal test media generator for AnotherInferencetool E2E.

Generates pixel-exact PNG (RGB, RGBA transparent, 1-ch Grayscale, Palette+tRNS),
JPEG (via PIL, macOS sips, or ffmpeg), and H.264 MP4 videos (via local or remote ffmpeg).
"""

from __future__ import annotations

import argparse
import base64
import os
import shlex
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# Crisp 5x7 uppercase/digit bitmap font (guaranteed identical across all OSes without system fonts)
FONT_5X7 = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png(
    width: int,
    height: int,
    rows: List[bytes],
    color_type: int = 2,
    bit_depth: int = 8,
    palette: Optional[bytes] = None,
    trns: Optional[bytes] = None,
) -> bytes:
    """Encode raw scanlines into a standards-compliant PNG file."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    raw = bytearray()
    for r in rows:
        raw.append(0)  # Filter type 0 (None)
        raw.extend(r)
    compressed = zlib.compress(bytes(raw), level=6)
    chunks = [_png_chunk(b"IHDR", ihdr)]
    if palette is not None:
        chunks.append(_png_chunk(b"PLTE", palette))
    if trns is not None:
        chunks.append(_png_chunk(b"tRNS", trns))
    chunks.append(_png_chunk(b"IDAT", compressed))
    chunks.append(_png_chunk(b"IEND", b""))
    return sig + b"".join(chunks)


def _draw_text_mask(
    width: int,
    height: int,
    text: str,
    scale: int = 10,
    y_offset: Optional[int] = None,
) -> bytearray:
    """Return a width*height mask (0=bg, 1=fg) with centered crisp bitmap text."""
    mask = bytearray(width * height)
    text = text.upper()
    char_w = 5 * scale
    char_h = 7 * scale
    gap = 2 * scale
    total_w = len(text) * char_w + max(0, len(text) - 1) * gap
    x0 = max(0, (width - total_w) // 2)
    y0 = max(0, (height - char_h) // 2) if y_offset is None else y_offset

    for ci, ch in enumerate(text):
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        cx = x0 + ci * (char_w + gap)
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                py0 = y0 + gy * scale
                px0 = cx + gx * scale
                for dy in range(scale):
                    py = py0 + dy
                    if not (0 <= py < height):
                        continue
                    row_off = py * width
                    for dx in range(scale):
                        px = px0 + dx
                        if 0 <= px < width:
                            mask[row_off + px] = 1
    return mask


def make_rgb_text_png(
    text: str,
    width: int = 640,
    height: int = 256,
    bg: Tuple[int, int, int] = (255, 255, 255),
    fg: Tuple[int, int, int] = (0, 0, 0),
    scale: int = 9,
) -> bytes:
    mask = _draw_text_mask(width, height, text, scale=scale)
    bg_b = bytes(bg)
    fg_b = bytes(fg)
    rows: List[bytes] = []
    for y in range(height):
        row = bytearray(width * 3)
        base = y * width
        for x in range(width):
            c = fg_b if mask[base + x] else bg_b
            row[x * 3 : x * 3 + 3] = c
        rows.append(bytes(row))
    return encode_png(width, height, rows, color_type=2)


def make_rgba_transparent_text_png(
    text: str,
    width: int = 640,
    height: int = 256,
    fg: Tuple[int, int, int] = (0, 0, 0),
    scale: int = 12,
) -> bytes:
    """4-channel RGBA PNG: fully transparent (0,0,0,0) bg + opaque black fg.
    If decoder blindly strips alpha without white-compositing, the whole image turns black!
    """
    mask = _draw_text_mask(width, height, text, scale=scale)
    bg_b = b"\x00\x00\x00\x00"
    fg_b = bytes((fg[0], fg[1], fg[2], 255))
    rows: List[bytes] = []
    for y in range(height):
        row = bytearray(width * 4)
        base = y * width
        for x in range(width):
            row[x * 4 : x * 4 + 4] = fg_b if mask[base + x] else bg_b
        rows.append(bytes(row))
    return encode_png(width, height, rows, color_type=6)


def make_grayscale_text_png(
    text: str,
    width: int = 640,
    height: int = 256,
    scale: int = 12,
) -> bytes:
    """1-channel Grayscale PNG (color_type=0, bit_depth=8)."""
    mask = _draw_text_mask(width, height, text, scale=scale)
    rows: List[bytes] = []
    for y in range(height):
        base = y * width
        row = bytes(0 if mask[base + x] else 255 for x in range(width))
        rows.append(row)
    return encode_png(width, height, rows, color_type=0)


def make_palette_trns_text_png(
    text: str,
    width: int = 640,
    height: int = 256,
    scale: int = 12,
) -> bytes:
    """Indexed Palette PNG (color_type=3) WITH tRNS chunk (index 0 transparent, index 1 opaque black).
    Specifically reproduces the libpng tRNS-to-alpha 4-byte row heap overflow!
    """
    mask = _draw_text_mask(width, height, text, scale=scale)
    palette = bytes([0, 0, 0, 0, 0, 0])  # idx 0: (0,0,0), idx 1: (0,0,0)
    trns = bytes([0, 255])               # idx 0: alpha=0, idx 1: alpha=255
    rows: List[bytes] = []
    for y in range(height):
        base = y * width
        rows.append(bytes(mask[base : base + width]))
    return encode_png(width, height, rows, color_type=3, palette=palette, trns=trns)


def make_split_color_rgb_png(
    width: int = 640,
    height: int = 320,
    left_rgb: Tuple[int, int, int] = (235, 25, 25),
    right_rgb: Tuple[int, int, int] = (25, 65, 235),
) -> bytes:
    half = width // 2
    row = bytes(left_rgb) * half + bytes(right_rgb) * (width - half)
    return encode_png(width, height, [row] * height, color_type=2)


def make_extreme_tall_png(width: int = 128, height: int = 768) -> bytes:
    """128x768 tall extreme-aspect PNG: top half bright green, bottom half bright yellow."""
    green_row = bytes((20, 210, 40)) * width
    yellow_row = bytes((245, 225, 20)) * width
    half = height // 2
    rows = [green_row] * half + [yellow_row] * (height - half)
    return encode_png(width, height, rows, color_type=2)


def make_ultra_wide_png(text: str = "WIDE 5193", width: int = 1024, height: int = 64) -> bytes:
    """1024x64 ultra-wide 16:1 aspect-ratio crisp high-contrast PNG for extreme ViT RoPE/grid tests."""
    return make_rgb_text_png(text, width=width, height=height, bg=(255, 255, 255), fg=(0, 0, 0), scale=6)


def png_to_jpeg(png_bytes: bytes, ffmpeg_cmd: Optional[List[str]] = None) -> bytes:
    """Convert PNG bytes to standard JPEG bytes using PIL, macOS sips, or ffmpeg."""
    try:
        from PIL import Image  # type: ignore
        import io

        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()
    except Exception:
        pass

    with tempfile.TemporaryDirectory(prefix="ait_jpg_") as td:
        in_p = Path(td) / "in.png"
        out_p = Path(td) / "out.jpg"
        in_p.write_bytes(png_bytes)

        if shutil.which("sips"):
            r = subprocess.run(
                ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "92", str(in_p), "--out", str(out_p)],
                capture_output=True,
                check=False,
            )
            if r.returncode == 0 and out_p.exists() and out_p.stat().st_size > 100:
                return out_p.read_bytes()

        ff = ffmpeg_cmd or (["ffmpeg"] if shutil.which("ffmpeg") else None)
        if ff:
            # Pipe PNG over stdin -> JPEG over stdout (works identically for local or SSH ffmpeg!)
            cmd = ff + [
                "-hide_banner", "-loglevel", "error",
                "-f", "image2pipe", "-vcodec", "png", "-i", "pipe:0",
                "-frames:v", "1", "-f", "mjpeg", "-q:v", "2", "pipe:1",
            ]
            r = subprocess.run(cmd, input=png_bytes, capture_output=True, check=False)
            if r.returncode == 0 and len(r.stdout) > 100 and r.stdout[:2] == b"\xff\xd8":
                return r.stdout

    raise RuntimeError("No JPEG encoder available (need PIL, macOS sips, or ffmpeg)")


def _make_ppm_frame(width: int, height: int, rgb_bytes: bytes) -> bytes:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + rgb_bytes


def encode_frames_to_mp4(
    ppm_frames: List[bytes],
    fps: int = 2,
    ffmpeg_cmd: Optional[List[str]] = None,
) -> bytes:
    """Encode a list of P6 PPM frames into an H.264 yuv420p MP4 using local or SSH ffmpeg."""
    ff = ffmpeg_cmd or (["ffmpeg"] if shutil.which("ffmpeg") else None)
    if not ff:
        raise RuntimeError(
            "ffmpeg not found in PATH; install ffmpeg or pass --ffmpeg-cmd (e.g. via SSH)"
        )

    stream = b"".join(ppm_frames)
    # Use fragmented MP4 (fast, pipe-safe over both local and SSH stdin/stdout!) or local file
    if len(ff) == 1 and os.path.basename(ff[0]) == "ffmpeg":
        with tempfile.TemporaryDirectory(prefix="ait_mp4_") as td:
            out_p = Path(td) / "out.mp4"
            cmd = ff + [
                "-hide_banner", "-loglevel", "error", "-y",
                "-f", "image2pipe", "-vcodec", "ppm", "-r", str(fps), "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out_p),
            ]
            r = subprocess.run(cmd, input=stream, capture_output=True, check=False)
            if r.returncode != 0 or not out_p.exists():
                raise RuntimeError(f"ffmpeg MP4 encode failed: {r.stderr.decode(errors='replace')}")
            return out_p.read_bytes()

    # Remote / custom ffmpeg command: use fragmented MP4 over stdout (100% FFmpeg AVIO readable!)
    cmd = ff + [
        "-hide_banner", "-loglevel", "error",
        "-f", "image2pipe", "-vcodec", "ppm", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1",
    ]
    r = subprocess.run(cmd, input=stream, capture_output=True, check=False)
    if r.returncode != 0 or len(r.stdout) < 256:
        raise RuntimeError(f"remote ffmpeg MP4 encode failed: {r.stderr.decode(errors='replace')}")
    return r.stdout


def make_video_4frame_red_to_green(ffmpeg_cmd: Optional[List[str]] = None) -> bytes:
    """4 frames @ 2fps (2.0s): frames 0-1 solid bright RED, frames 2-3 solid bright GREEN."""
    w, h = 320, 240
    red = bytes((235, 25, 25)) * (w * h)
    green = bytes((25, 210, 45)) * (w * h)
    frames = [
        _make_ppm_frame(w, h, red),
        _make_ppm_frame(w, h, red),
        _make_ppm_frame(w, h, green),
        _make_ppm_frame(w, h, green),
    ]
    return encode_frames_to_mp4(frames, fps=2, ffmpeg_cmd=ffmpeg_cmd)


def make_video_12frame_moving_square(ffmpeg_cmd: Optional[List[str]] = None) -> bytes:
    """12 frames @ 2fps (6.0s): bright white square moving left->right; background shifts red->blue->green."""
    w, h = 320, 240
    sq = 72
    frames: List[bytes] = []
    for fi in range(12):
        if fi < 4:
            bg = (190, 30, 30)
        elif fi < 8:
            bg = (30, 50, 200)
        else:
            bg = (25, 175, 45)
        sx0 = 16 + int((w - 32 - sq) * (fi / 11.0))
        sy0 = (h - sq) // 2
        buf = bytearray(bytes(bg) * (w * h))
        white_row = b"\xff\xff\xff" * sq
        for y in range(sy0, sy0 + sq):
            off = (y * w + sx0) * 3
            buf[off : off + sq * 3] = white_row
        frames.append(_make_ppm_frame(w, h, bytes(buf)))
    return encode_frames_to_mp4(frames, fps=2, ffmpeg_cmd=ffmpeg_cmd)


def to_data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate deterministic E2E test media")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated assets")
    ap.add_argument("--ffmpeg-cmd", default="", help="Optional ffmpeg command prefix")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ff = shlex.split(args.ffmpeg_cmd) if args.ffmpeg_cmd else None

    code_png = make_rgb_text_png("CODE 9427", width=640, height=256, scale=10)
    (out / "code_9427.png").write_bytes(code_png)
    (out / "rgba_7319.png").write_bytes(make_rgba_transparent_text_png("7319"))
    (out / "gray_5821.png").write_bytes(make_grayscale_text_png("5821"))
    (out / "palette_trns_4608.png").write_bytes(make_palette_trns_text_png("4608"))
    (out / "tall_128x768.png").write_bytes(make_extreme_tall_png())

    shapes_jpg = png_to_jpeg(make_split_color_rgb_png(), ffmpeg_cmd=ff)
    (out / "shapes_red_blue.jpg").write_bytes(shapes_jpg)

    hd_png = make_rgb_text_png("HD 8042", width=1920, height=1080, scale=28)
    (out / "hd_1920x1080.jpg").write_bytes(png_to_jpeg(hd_png, ffmpeg_cmd=ff))

    if ff or shutil.which("ffmpeg"):
        (out / "vid_4f.mp4").write_bytes(make_video_4frame_red_to_green(ff))
        (out / "vid_12f.mp4").write_bytes(make_video_12frame_moving_square(ff))

    print(f"Generated deterministic media assets in {out}")


if __name__ == "__main__":
    main()
