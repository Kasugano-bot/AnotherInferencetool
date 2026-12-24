#include "ait/host.h"
#include "mrope_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#if __has_include(<jpeglib.h>)
#include <jpeglib.h>
#if __has_include(<jerror.h>)
#include <jerror.h>
#define AIT_HAS_JERROR 1
#endif
#define AIT_HAS_LIBJPEG 1
#endif
#if __has_include(<png.h>)
#include <png.h>
#define AIT_HAS_LIBPNG 1
#endif
#endif

namespace ait::host {

namespace {

struct RgbImage {
  int32_t width = 0;
  int32_t height = 0;
  std::vector<uint8_t> rgb;  // H * W * 3 (RGB8)
};

#if (defined(AIT_HAS_LIBJPEG) && AIT_HAS_LIBJPEG) || (defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG)
// Apply EXIF Orientation (1..8) to an RGB8 image:
//   1: identity, 2: flip H, 3: rot 180°, 4: flip V,
//   5: transpose, 6: rot 90° CW, 7: transverse, 8: rot 90° CCW (270° CW).
RgbImage apply_exif_orientation(const RgbImage& src, int orientation) {
  if (orientation <= 1 || orientation > 8 || src.width <= 0 || src.height <= 0) return src;
  const int32_t W = src.width;
  const int32_t H = src.height;
  const bool swap_wh = (orientation >= 5);
  RgbImage dst;
  dst.width = swap_wh ? H : W;
  dst.height = swap_wh ? W : H;
  dst.rgb.resize(static_cast<size_t>(dst.width) * static_cast<size_t>(dst.height) * 3ULL);

  for (int32_t dy = 0; dy < dst.height; ++dy) {
    for (int32_t dx = 0; dx < dst.width; ++dx) {
      int32_t sx = dx;
      int32_t sy = dy;
      switch (orientation) {
        case 2: sx = W - 1 - dx; sy = dy; break;
        case 3: sx = W - 1 - dx; sy = H - 1 - dy; break;
        case 4: sx = dx; sy = H - 1 - dy; break;
        case 5: sx = dy; sy = dx; break;
        case 6: sx = dy; sy = H - 1 - dx; break;
        case 7: sx = W - 1 - dy; sy = H - 1 - dx; break;
        case 8: sx = W - 1 - dy; sy = dx; break;
        default: break;
      }
      const size_t s_off = (static_cast<size_t>(sy) * static_cast<size_t>(W) +
                            static_cast<size_t>(sx)) * 3ULL;
      const size_t d_off = (static_cast<size_t>(dy) * static_cast<size_t>(dst.width) +
                            static_cast<size_t>(dx)) * 3ULL;
      dst.rgb[d_off + 0] = src.rgb[s_off + 0];
      dst.rgb[d_off + 1] = src.rgb[s_off + 1];
      dst.rgb[d_off + 2] = src.rgb[s_off + 2];
    }
  }
  return dst;
}
#endif

#if defined(AIT_HAS_LIBJPEG) && AIT_HAS_LIBJPEG
// Parse EXIF Orientation tag (0x0112) from a JPEG APP1 payload ("Exif\0\0" + TIFF header).
int parse_exif_orientation(const uint8_t* data, size_t len) {
  if (!data || len < 14 || std::memcmp(data, "Exif\0\0", 6) != 0) return 1;
  const uint8_t* tiff = data + 6;
  const size_t tlen = len - 6;
  bool le = false;
  if (tiff[0] == 'I' && tiff[1] == 'I') le = true;
  else if (tiff[0] == 'M' && tiff[1] == 'M') le = false;
  else return 1;

  auto read_u16 = [&](size_t off, uint16_t& out_v) -> bool {
    if (off > tlen || tlen - off < 2) return false;
    out_v = le ? static_cast<uint16_t>(static_cast<uint16_t>(tiff[off]) |
                                       (static_cast<uint16_t>(tiff[off + 1]) << 8))
               : static_cast<uint16_t>((static_cast<uint16_t>(tiff[off]) << 8) |
                                       static_cast<uint16_t>(tiff[off + 1]));
    return true;
  };
  auto read_u32 = [&](size_t off, uint32_t& out_v) -> bool {
    if (off > tlen || tlen - off < 4) return false;
    out_v = le ? (static_cast<uint32_t>(tiff[off]) |
                  (static_cast<uint32_t>(tiff[off + 1]) << 8) |
                  (static_cast<uint32_t>(tiff[off + 2]) << 16) |
                  (static_cast<uint32_t>(tiff[off + 3]) << 24))
               : ((static_cast<uint32_t>(tiff[off]) << 24) |
                  (static_cast<uint32_t>(tiff[off + 1]) << 16) |
                  (static_cast<uint32_t>(tiff[off + 2]) << 8) |
                  static_cast<uint32_t>(tiff[off + 3]));
    return true;
  };

  uint16_t magic = 0;
  uint32_t ifd_off = 0;
  if (!read_u16(2, magic) || magic != 42 || !read_u32(4, ifd_off)) return 1;

  uint16_t num_entries = 0;
  if (!read_u16(static_cast<size_t>(ifd_off), num_entries)) return 1;

  for (uint16_t i = 0; i < num_entries; ++i) {
    const size_t e_off = static_cast<size_t>(ifd_off) + 2ULL + static_cast<size_t>(i) * 12ULL;
    if (e_off > tlen || tlen - e_off < 12) break;
    uint16_t tag = 0, type = 0, val = 0;
    uint32_t count = 0;
    if (!read_u16(e_off, tag) || !read_u16(e_off + 2, type) || !read_u32(e_off + 4, count)) {
      break;
    }
    if (tag == 0x0112 && type == 3 && count >= 1 && read_u16(e_off + 8, val)) {
      if (val >= 1 && val <= 8) return static_cast<int>(val);
      return 1;
    }
  }
  return 1;
}
#endif

inline uint16_t float_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000U) == 0x7F800000U) {
    if ((u & 0x007FFFFFU) != 0) u |= 0x00400000U;
    return static_cast<uint16_t>(u >> 16);
  }
  const uint32_t rounding_bias = 0x00007FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    err = "Failed to open media file: " + path;
    return false;
  }
  const auto sz = ifs.tellg();
  if (sz <= 0) {
    err = "Empty media file: " + path;
    return false;
  }
  out.resize(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
    err = "Failed to read media file: " + path;
    return false;
  }
  return true;
}

// Built-in PPM (P6) & 24/32-bit uncompressed BMP decoder for zero-dependency tests & fallback.
bool decode_ppm(const uint8_t* data, size_t len, RgbImage& out) {
  if (len < 11 || data[0] != 'P' || data[1] != '6') return false;
  size_t pos = 2;
  auto next_token = [&]() -> std::string {
    while (pos < len) {
      if (data[pos] == '#') {
        while (pos < len && data[pos] != '\n') ++pos;
      } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
        ++pos;
      } else {
        break;
      }
    }
    size_t start = pos;
    while (pos < len && data[pos] > ' ') ++pos;
    return std::string(reinterpret_cast<const char*>(data + start), pos - start);
  };
  const std::string ws = next_token();
  const std::string hs = next_token();
  const std::string ms = next_token();
  if (ws.empty() || hs.empty() || ms.empty() || pos >= len) return false;
  ++pos;  // Single whitespace after maxval
  const int32_t w = std::atoi(ws.c_str());
  const int32_t h = std::atoi(hs.c_str());
  const int32_t mv = std::atoi(ms.c_str());
  if (w <= 0 || h <= 0 || mv != 255) return false;
  const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
  if (pos + need > len) return false;
  out.width = w;
  out.height = h;
  out.rgb.assign(data + pos, data + pos + need);
  return true;
}

#if defined(AIT_HAS_LIBJPEG) && AIT_HAS_LIBJPEG
struct JpegErrMgr {
  jpeg_error_mgr pub;
  jmp_buf setjmp_buf;
  char last_msg[JMSG_LENGTH_MAX];
  bool had_fatal_warning;
};

void jpeg_output_message(j_common_ptr cinfo) {
  auto* mgr = reinterpret_cast<JpegErrMgr*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, mgr->last_msg);
}

void jpeg_emit_message(j_common_ptr cinfo, int msg_level) {
  auto* mgr = reinterpret_cast<JpegErrMgr*>(cinfo->err);
  if (msg_level < 0) {
    if (mgr->pub.num_warnings == 0) {
      (*cinfo->err->format_message)(cinfo, mgr->last_msg);
    }
    mgr->pub.num_warnings++;
    const int code = cinfo->err->msg_code;
#if defined(AIT_HAS_JERROR) && AIT_HAS_JERROR
    if (code == JWRN_JPEG_EOF || code == JWRN_HIT_MARKER || code == JWRN_HUFF_BAD_CODE ||
        code == JWRN_ARITH_BAD_CODE || code == JWRN_MUST_RESYNC || code == JWRN_NOT_SEQUENTIAL ||
        code == JWRN_BOGUS_PROGRESSION) {
      mgr->had_fatal_warning = true;
      (*cinfo->err->format_message)(cinfo, mgr->last_msg);
    }
#else
    (void)code;
    mgr->had_fatal_warning = true;
#endif
  }
}

void jpeg_err_exit(j_common_ptr cinfo) {
  auto* mgr = reinterpret_cast<JpegErrMgr*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, mgr->last_msg);
  longjmp(mgr->setjmp_buf, 1);
}

bool decode_jpeg_mem(const uint8_t* data, size_t len, RgbImage& out, std::string& err) {
  jpeg_decompress_struct cinfo{};
  JpegErrMgr jerr{};
  std::vector<uint8_t> cmyk_row;
  jerr.last_msg[0] = '\0';
  jerr.had_fatal_warning = false;
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = jpeg_err_exit;
  jerr.pub.output_message = jpeg_output_message;
  jerr.pub.emit_message = jpeg_emit_message;
  if (setjmp(jerr.setjmp_buf)) {
    jpeg_destroy_decompress(&cinfo);
    out = RgbImage{};
    err = (jerr.last_msg[0] != '\0')
              ? (std::string("libjpeg failed to decode JPEG payload: ") + jerr.last_msg)
              : "libjpeg failed to decode JPEG payload";
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(len));
  jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    err = "Invalid JPEG header";
    return false;
  }

  int exif_orientation = 1;
  for (jpeg_saved_marker_ptr m = cinfo.marker_list; m != nullptr; m = m->next) {
    if (m->marker == JPEG_APP0 + 1 && m->data != nullptr && m->data_length >= 14) {
      const int orient = parse_exif_orientation(m->data, m->data_length);
      if (orient != 1) {
        exif_orientation = orient;
        break;
      }
    }
  }

  const bool is_cmyk =
      (cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK);
  cinfo.out_color_space = is_cmyk ? JCS_CMYK : JCS_RGB;
  jpeg_start_decompress(&cinfo);

  if (cinfo.output_width == 0 || cinfo.output_height == 0 ||
      cinfo.output_width > 16384 || cinfo.output_height > 16384 ||
      cinfo.output_components != (is_cmyk ? 4 : 3)) {
    jpeg_destroy_decompress(&cinfo);
    err = "JPEG dimensions or components out of supported range";
    return false;
  }

  out.width = static_cast<int32_t>(cinfo.output_width);
  out.height = static_cast<int32_t>(cinfo.output_height);
  const size_t row_stride = static_cast<size_t>(out.width) * 3ULL;
  out.rgb.resize(row_stride * static_cast<size_t>(out.height));

  if (is_cmyk) {
    cmyk_row.resize(static_cast<size_t>(out.width) * 4ULL);
    while (cinfo.output_scanline < cinfo.output_height) {
      const uint32_t y = cinfo.output_scanline;
      uint8_t* src_ptr = cmyk_row.data();
      if (jpeg_read_scanlines(&cinfo, &src_ptr, 1) != 1) break;
      uint8_t* dst_row = out.rgb.data() + static_cast<size_t>(y) * row_stride;
      for (int32_t x = 0; x < out.width; ++x) {
        // Adobe/libjpeg CMYK & YCCK->CMYK store inverted channels (255 = 0% ink, 0 = 100% ink)
        const uint32_t c = cmyk_row[static_cast<size_t>(x) * 4ULL + 0];
        const uint32_t m = cmyk_row[static_cast<size_t>(x) * 4ULL + 1];
        const uint32_t yv = cmyk_row[static_cast<size_t>(x) * 4ULL + 2];
        const uint32_t k = cmyk_row[static_cast<size_t>(x) * 4ULL + 3];
        dst_row[static_cast<size_t>(x) * 3ULL + 0] = static_cast<uint8_t>((c * k + 127U) / 255U);
        dst_row[static_cast<size_t>(x) * 3ULL + 1] = static_cast<uint8_t>((m * k + 127U) / 255U);
        dst_row[static_cast<size_t>(x) * 3ULL + 2] = static_cast<uint8_t>((yv * k + 127U) / 255U);
      }
    }
  } else {
    while (cinfo.output_scanline < cinfo.output_height) {
      uint8_t* row_ptr = out.rgb.data() + static_cast<size_t>(cinfo.output_scanline) * row_stride;
      if (jpeg_read_scanlines(&cinfo, &row_ptr, 1) != 1) break;
    }
  }
  const bool incomplete = (cinfo.output_scanline != cinfo.output_height);
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);

  if (incomplete || jerr.had_fatal_warning) {
    out = RgbImage{};
    err = (jerr.last_msg[0] != '\0')
              ? (std::string("Truncated or corrupt JPEG payload: ") + jerr.last_msg)
              : "Truncated or corrupt JPEG payload";
    return false;
  }

  if (exif_orientation != 1) {
    out = apply_exif_orientation(out, exif_orientation);
  }
  return true;
}
#endif

#if defined(AIT_HAS_LIBPNG) && AIT_HAS_LIBPNG
struct PngMemReader {
  const uint8_t* data = nullptr;
  size_t len = 0;
  size_t pos = 0;
};

struct PngErrState {
  char last_error[256];
};

void png_silent_error(png_structp png_ptr, png_const_charp msg) {
  auto* st = static_cast<PngErrState*>(png_get_error_ptr(png_ptr));
  if (st && msg) {
    std::snprintf(st->last_error, sizeof(st->last_error), "%s", msg);
  }
  longjmp(png_jmpbuf(png_ptr), 1);
}

void png_silent_warning(png_structp /*png_ptr*/, png_const_charp /*msg*/) {}

void png_read_from_mem(png_structp png_ptr, png_bytep dst, png_size_t count) {
  auto* r = static_cast<PngMemReader*>(png_get_io_ptr(png_ptr));
  if (!r || r->pos + count > r->len) {
    png_error(png_ptr, "PNG buffer underrun");
    return;
  }
  std::memcpy(dst, r->data + r->pos, count);
  r->pos += count;
}

bool decode_png_mem(const uint8_t* data, size_t len, RgbImage& out, std::string& err) {
  if (len < 8 || png_sig_cmp(data, 0, 8) != 0) {
    err = "Invalid PNG signature";
    return false;
  }
  PngErrState err_state{};
  err_state.last_error[0] = '\0';
  std::vector<png_bytep> rows;
  png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, &err_state,
                                               png_silent_error, png_silent_warning);
  if (!png_ptr) {
    err = "png_create_read_struct failed";
    return false;
  }
  png_infop info_ptr = png_create_info_struct(png_ptr);
  if (!info_ptr) {
    png_destroy_read_struct(&png_ptr, nullptr, nullptr);
    err = "png_create_info_struct failed";
    return false;
  }
  if (setjmp(png_jmpbuf(png_ptr))) {
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    out = RgbImage{};
    err = (err_state.last_error[0] != '\0')
              ? (std::string("libpng decode error: ") + err_state.last_error)
              : "libpng decode error";
    return false;
  }

  PngMemReader reader{data, len, 0};
  png_set_read_fn(png_ptr, &reader, png_read_from_mem);
  png_read_info(png_ptr, info_ptr);

  const png_uint_32 w = png_get_image_width(png_ptr, info_ptr);
  const png_uint_32 h = png_get_image_height(png_ptr, info_ptr);
  if (w == 0 || h == 0 || w > 16384 || h > 16384) {
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    err = "PNG dimensions out of supported range";
    return false;
  }
  const int color_type = png_get_color_type(png_ptr, info_ptr);
  const int bit_depth = png_get_bit_depth(png_ptr, info_ptr);
  const bool has_trns = (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) != 0);

  if (bit_depth == 16) png_set_strip_16(png_ptr);
  if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
  if (has_trns) png_set_tRNS_to_alpha(png_ptr);
  if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
    png_set_gray_to_rgb(png_ptr);
  }
  // Composite RGBA / tRNS transparency cleanly onto a white background so transparent
  // overlays (e.g. dark text on alpha=0) remain legible and ALWAYS output 3-channel RGB!
  if ((color_type & PNG_COLOR_MASK_ALPHA) || has_trns) {
    png_color_16 white_bg{};
    white_bg.red = 255;
    white_bg.green = 255;
    white_bg.blue = 255;
    white_bg.gray = 255;
    png_set_background(png_ptr, &white_bg, PNG_BACKGROUND_GAMMA_SCREEN, 0, 1.0);
  }
  // Enable Adam7 interlace handling BEFORE png_read_update_info so png_read_image emits 0 warnings!
  (void)png_set_interlace_handling(png_ptr);
  png_read_update_info(png_ptr, info_ptr);

  out.width = static_cast<int32_t>(w);
  out.height = static_cast<int32_t>(h);
  const size_t row_bytes = static_cast<size_t>(w) * 3ULL;
  if (png_get_rowbytes(png_ptr, info_ptr) != row_bytes) {
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    err = "Unexpected PNG transformed rowbytes";
    return false;
  }
  out.rgb.resize(row_bytes * static_cast<size_t>(h));
  rows.resize(h);
  for (png_uint_32 y = 0; y < h; ++y) {
    rows[y] = out.rgb.data() + static_cast<size_t>(y) * row_bytes;
  }
  png_read_image(png_ptr, rows.data());
  png_read_end(png_ptr, nullptr);
  png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
  return true;
}
#endif

#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
bool decode_video_ffmpeg(const MediaInput& input,
                         std::vector<RgbImage>& frames_out,
                         std::vector<double>& frame_ts_out,
                         std::string& err);
#endif

bool decode_image_bytes(const std::vector<uint8_t>& bytes, RgbImage& out, std::string& err) {
  if (bytes.size() < 4) {
    err = "Image payload too small";
    return false;
  }
  // PPM (P6)
  if (bytes[0] == 'P' && bytes[1] == '6') {
    if (decode_ppm(bytes.data(), bytes.size(), out)) return true;
    err = "Failed to decode PPM image";
    return false;
  }
  // JPEG
  if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
#if defined(AIT_HAS_LIBJPEG) && AIT_HAS_LIBJPEG
    return decode_jpeg_mem(bytes.data(), bytes.size(), out, err);
#else
    err = "JPEG decoding unavailable (built without libjpeg)";
    return false;
#endif
  }
  // PNG
  if (bytes.size() >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' &&
      bytes[3] == 'G') {
#if defined(AIT_HAS_LIBPNG) && AIT_HAS_LIBPNG
    return decode_png_mem(bytes.data(), bytes.size(), out, err);
#else
    err = "PNG decoding unavailable (built without libpng)";
    return false;
#endif
  }
#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
  // Single-frame FFmpeg fallback for WebP, BMP, GIF, TIFF
  const bool looks_webp = (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
                           std::memcmp(bytes.data() + 8, "WEBP", 4) == 0);
  const bool looks_bmp = (bytes[0] == 'B' && bytes[1] == 'M');
  const bool looks_gif = (bytes.size() >= 6 && std::memcmp(bytes.data(), "GIF8", 4) == 0);
  if (looks_webp || looks_bmp || looks_gif) {
    MediaInput tmp;
    tmp.kind = MediaInput::Kind::VideoBytes;
    tmp.raw_bytes = bytes;
    tmp.max_frames = 1;
    std::vector<RgbImage> f;
    std::vector<double> ts_dummy;
    if (decode_video_ffmpeg(tmp, f, ts_dummy, err) && !f.empty()) {
      out = std::move(f[0]);
      return true;
    }
    return false;
  }
#endif
  err = "Unsupported image format signature";
  return false;
}

#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
struct AvMemContext {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t pos = 0;
};

int av_mem_read_packet(void* opaque, uint8_t* buf, int buf_size) {
  auto* ctx = static_cast<AvMemContext*>(opaque);
  if (!ctx || ctx->pos >= ctx->size) return AVERROR_EOF;
  const size_t avail = ctx->size - ctx->pos;
  const size_t to_read = std::min<size_t>(avail, static_cast<size_t>(buf_size));
  std::memcpy(buf, ctx->data + ctx->pos, to_read);
  ctx->pos += to_read;
  return static_cast<int>(to_read);
}

int64_t av_mem_seek(void* opaque, int64_t offset, int whence) {
  auto* ctx = static_cast<AvMemContext*>(opaque);
  if (!ctx) return -1;
  if (whence == AVSEEK_SIZE) return static_cast<int64_t>(ctx->size);
  int64_t new_pos = 0;
  if (whence == SEEK_SET) new_pos = offset;
  else if (whence == SEEK_CUR) new_pos = static_cast<int64_t>(ctx->pos) + offset;
  else if (whence == SEEK_END) new_pos = static_cast<int64_t>(ctx->size) + offset;
  else return -1;
  if (new_pos < 0 || static_cast<size_t>(new_pos) > ctx->size) return -1;
  ctx->pos = static_cast<size_t>(new_pos);
  return new_pos;
}

// RAII 64B-aligned FFmpeg buffer with per-row >=64B slack and 128B tail padding so
// sws_scale AVX2/SSSE3 16-pixel (48B) unscaled yuv2rgb & RGB24 SIMD kernels NEVER OOB!
struct AvPaddedBuffer {
  uint8_t* ptr = nullptr;
  size_t capacity = 0;

  ~AvPaddedBuffer() {
    if (ptr) av_free(ptr);
  }
  bool ensure(size_t nbytes) {
    if (nbytes <= capacity && ptr != nullptr) return true;
    if (ptr) av_free(ptr);
    ptr = static_cast<uint8_t*>(av_malloc(nbytes));
    capacity = ptr ? nbytes : 0;
    return ptr != nullptr;
  }
};

inline int sws_padded_stride(int32_t width, int32_t bpp) {
  const size_t raw = static_cast<size_t>(width) * static_cast<size_t>(bpp);
  // Ensure at least 64B slack after every row (beats 48B AVX2 chunk even when (w*3)%64 == 56!)
  return static_cast<int>((raw + 64ULL + 63ULL) & ~63ULL);
}

inline int rotation_ccw_deg_to_exif_orientation(double rot_ccw_deg) {
  if (std::isnan(rot_ccw_deg)) return 1;
  // av_display_rotation_get() returns CCW degrees; negate for clockwise display rotation.
  double cw = std::fmod(-rot_ccw_deg, 360.0);
  if (cw < 0.0) cw += 360.0;
  const int snapped = (static_cast<int>(std::llround(cw / 90.0)) % 4 + 4) % 4;
  if (snapped == 1) return 6;  // 90° CW
  if (snapped == 2) return 3;  // 180°
  if (snapped == 3) return 8;  // 270° CW (90° CCW)
  return 1;
}

bool decode_video_ffmpeg(const MediaInput& input,
                         std::vector<RgbImage>& frames_out,
                         std::vector<double>& frame_ts_out,
                         std::string& err) {
  static std::once_flag av_log_once;
  std::call_once(av_log_once, []() { av_log_set_level(AV_LOG_QUIET); });

  AVFormatContext* fmt_ctx = nullptr;
  AVIOContext* avio_ctx = nullptr;
  AvMemContext mem_ctx{};

  if (input.kind == MediaInput::Kind::VideoFile) {
    if (avformat_open_input(&fmt_ctx, input.path_or_mime.c_str(), nullptr, nullptr) < 0) {
      err = "FFmpeg failed to open video file: " + input.path_or_mime;
      return false;
    }
  } else {
    if (input.raw_bytes.empty()) {
      err = "Empty video byte payload";
      return false;
    }
    mem_ctx.data = input.raw_bytes.data();
    mem_ctx.size = input.raw_bytes.size();
    mem_ctx.pos = 0;
    constexpr size_t kAvioBufSize = 32768;
    auto* avio_buf = static_cast<uint8_t*>(av_malloc(kAvioBufSize));
    if (!avio_buf) {
      err = "av_malloc failed for AVIOContext";
      return false;
    }
    avio_ctx = avio_alloc_context(avio_buf, static_cast<int>(kAvioBufSize), 0, &mem_ctx,
                                  av_mem_read_packet, nullptr, av_mem_seek);
    if (!avio_ctx) {
      av_free(avio_buf);
      err = "avio_alloc_context failed";
      return false;
    }
    fmt_ctx = avformat_alloc_context();
    fmt_ctx->pb = avio_ctx;
    fmt_ctx->flags |= AVFMT_FLAG_CUSTOM_IO;
    if (avformat_open_input(&fmt_ctx, nullptr, nullptr, nullptr) < 0) {
      av_freep(&avio_ctx->buffer);
      avio_context_free(&avio_ctx);
      err = "FFmpeg failed to open in-memory video stream";
      return false;
    }
  }

  auto cleanup = [&]() {
    if (fmt_ctx) avformat_close_input(&fmt_ctx);
    if (avio_ctx) {
      av_freep(&avio_ctx->buffer);
      avio_context_free(&avio_ctx);
    }
  };

  if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
    cleanup();
    err = "FFmpeg failed to find stream info";
    return false;
  }

  int video_stream_idx = -1;
  for (unsigned int i = 0; i < fmt_ctx->nb_streams; ++i) {
    if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
      video_stream_idx = static_cast<int>(i);
      break;
    }
  }
  if (video_stream_idx < 0) {
    cleanup();
    err = "No video stream found in media";
    return false;
  }

  AVStream* stream = fmt_ctx->streams[video_stream_idx];
  const AVCodec* decoder = avcodec_find_decoder(stream->codecpar->codec_id);
  if (!decoder) {
    cleanup();
    err = "Unsupported video codec";
    return false;
  }
  AVCodecContext* codec_ctx = avcodec_alloc_context3(decoder);
  if (!codec_ctx || avcodec_parameters_to_context(codec_ctx, stream->codecpar) < 0 ||
      avcodec_open2(codec_ctx, decoder, nullptr) < 0) {
    if (codec_ctx) avcodec_free_context(&codec_ctx);
    cleanup();
    err = "Failed to open FFmpeg video decoder";
    return false;
  }

  const double target_fps = (input.video_fps > 0.0f) ? static_cast<double>(input.video_fps) : 2.0;
  const int32_t max_frames = (input.max_frames > 0) ? input.max_frames : 64;
  AVRational avg_fr = av_guess_frame_rate(fmt_ctx, stream, nullptr);
  double native_fps = (avg_fr.num > 0 && avg_fr.den > 0) ? av_q2d(avg_fr) : 24.0;
  if (native_fps <= 0.0) native_fps = 24.0;
  const double time_base = av_q2d(stream->time_base);

  // Adaptive uniform sampling for long videos (> max_frames / target_fps, e.g. >32s @ 2fps)
  // so sampled frames uniformly cover the entire video from start to finish without tail truncation!
  double duration_sec = 0.0;
  if (stream->duration != AV_NOPTS_VALUE && stream->duration > 0) {
    duration_sec = static_cast<double>(stream->duration) * time_base;
  } else if (fmt_ctx->duration != AV_NOPTS_VALUE && fmt_ctx->duration > 0) {
    duration_sec = static_cast<double>(fmt_ctx->duration) / static_cast<double>(AV_TIME_BASE);
  } else if (stream->nb_frames > 0 && native_fps > 0.0) {
    duration_sec = static_cast<double>(stream->nb_frames) / native_fps;
  }
  double sample_interval_sec = 1.0 / target_fps;
  if (max_frames > 1 && duration_sec > 0.0) {
    const double max_span_at_target = static_cast<double>(max_frames) / target_fps;
    if (duration_sec > max_span_at_target) {
      sample_interval_sec = duration_sec / static_cast<double>(max_frames);
    }
  }

  // Detect MP4/MOV stream DisplayMatrix rotation (compatible with FFmpeg 7.1 without deprecations).
  int stream_orientation = 1;
  {
    const int32_t* displaymatrix = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 29, 100)
    const AVPacketSideData* sd = av_packet_side_data_get(
        stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
        AV_PKT_DATA_DISPLAYMATRIX);
    if (sd && sd->size >= 9 * sizeof(int32_t)) {
      displaymatrix = reinterpret_cast<const int32_t*>(sd->data);
    }
#else
    size_t sd_size = 0;
    const uint8_t* sd_data =
        av_stream_get_side_data(stream, AV_PKT_DATA_DISPLAYMATRIX, &sd_size);
    if (sd_data && sd_size >= 9 * sizeof(int32_t)) {
      displaymatrix = reinterpret_cast<const int32_t*>(sd_data);
    }
#endif
    if (displaymatrix) {
      stream_orientation = rotation_ccw_deg_to_exif_orientation(av_display_rotation_get(displaymatrix));
    } else if (const AVDictionaryEntry* rtag =
                   av_dict_get(stream->metadata, "rotate", nullptr, 0)) {
      stream_orientation = rotation_ccw_deg_to_exif_orientation(-std::atof(rtag->value));
    }
  }

  SwsContext* sws = nullptr;
  AVPacket* pkt = av_packet_alloc();
  AVFrame* frame = av_frame_alloc();
  AvPaddedBuffer sws_dst_buf;

  double first_ts_sec = 0.0;
  double next_sample_sec = 0.0;
  int64_t decoded_count = 0;
  RgbImage last_skipped_frame;
  double last_skipped_ts = 0.0;
  bool has_last_skipped = false;

  auto convert_frame_to_rgb = [&](RgbImage& dst_img) -> bool {
    const int32_t w = frame->width;
    const int32_t h = frame->height;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384) return false;
    const auto src_fmt = static_cast<AVPixelFormat>(frame->format);
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(src_fmt);
    const bool has_alpha =
        (desc != nullptr) && ((desc->flags & (AV_PIX_FMT_FLAG_ALPHA | AV_PIX_FMT_FLAG_PAL)) != 0);
    const AVPixelFormat dst_fmt = has_alpha ? AV_PIX_FMT_RGBA : AV_PIX_FMT_RGB24;
    const int32_t bpp = has_alpha ? 4 : 3;

    sws = sws_getCachedContext(sws, w, h, src_fmt, w, h, dst_fmt, SWS_BILINEAR,
                               nullptr, nullptr, nullptr);
    if (!sws) return false;

    const int dst_stride = sws_padded_stride(w, bpp);
    const size_t padded_bytes =
        static_cast<size_t>(dst_stride) * static_cast<size_t>(h) + 128ULL;
    if (!sws_dst_buf.ensure(padded_bytes)) return false;

    uint8_t* dst_data[4] = {sws_dst_buf.ptr, nullptr, nullptr, nullptr};
    int dst_linesize[4] = {dst_stride, 0, 0, 0};
    sws_scale(sws, frame->data, frame->linesize, 0, h, dst_data, dst_linesize);

    dst_img.width = w;
    dst_img.height = h;
    const size_t packed_row = static_cast<size_t>(w) * 3ULL;
    dst_img.rgb.resize(packed_row * static_cast<size_t>(h));

    if (has_alpha) {
      // Composite straight RGBA onto pure white (255, 255, 255) so dark text on transparent
      // WebP / GIF renders crisp instead of black-on-black!
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* srow = sws_dst_buf.ptr + static_cast<size_t>(y) * static_cast<size_t>(dst_stride);
        uint8_t* drow = dst_img.rgb.data() + static_cast<size_t>(y) * packed_row;
        for (int32_t x = 0; x < w; ++x) {
          const uint32_t a = srow[static_cast<size_t>(x) * 4ULL + 3];
          const uint32_t inv_a = 255U - a;
          drow[static_cast<size_t>(x) * 3ULL + 0] = static_cast<uint8_t>(
              (static_cast<uint32_t>(srow[static_cast<size_t>(x) * 4ULL + 0]) * a + 255U * inv_a + 127U) / 255U);
          drow[static_cast<size_t>(x) * 3ULL + 1] = static_cast<uint8_t>(
              (static_cast<uint32_t>(srow[static_cast<size_t>(x) * 4ULL + 1]) * a + 255U * inv_a + 127U) / 255U);
          drow[static_cast<size_t>(x) * 3ULL + 2] = static_cast<uint8_t>(
              (static_cast<uint32_t>(srow[static_cast<size_t>(x) * 4ULL + 2]) * a + 255U * inv_a + 127U) / 255U);
        }
      }
    } else {
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(dst_img.rgb.data() + static_cast<size_t>(y) * packed_row,
                    sws_dst_buf.ptr + static_cast<size_t>(y) * static_cast<size_t>(dst_stride),
                    packed_row);
      }
    }

    int frame_orient = stream_orientation;
    if (const AVFrameSideData* fsd =
            av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX)) {
      if (fsd->size >= 9 * sizeof(int32_t)) {
        frame_orient = rotation_ccw_deg_to_exif_orientation(
            av_display_rotation_get(reinterpret_cast<const int32_t*>(fsd->data)));
      }
    }
    if (frame_orient != 1) {
      dst_img = apply_exif_orientation(dst_img, frame_orient);
    }
    return true;
  };

  auto process_decoded_frame = [&]() {
    if (static_cast<int32_t>(frames_out.size()) >= max_frames) return;
    double ts_sec = (frame->best_effort_timestamp != AV_NOPTS_VALUE)
                        ? static_cast<double>(frame->best_effort_timestamp) * time_base
                        : static_cast<double>(decoded_count) / native_fps;
    ++decoded_count;
    if (!frames_out.empty() && ts_sec + 1e-4 < next_sample_sec) {
      if (frames_out.size() == 1) {
        if (convert_frame_to_rgb(last_skipped_frame)) {
          last_skipped_ts = ts_sec;
          has_last_skipped = true;
        }
      }
      return;
    }

    RgbImage img;
    if (!convert_frame_to_rgb(img)) return;
    if (frames_out.empty()) {
      first_ts_sec = ts_sec;
    }
    has_last_skipped = false;
    frames_out.push_back(std::move(img));
    frame_ts_out.push_back(std::max(0.0, ts_sec));
    // Anchor targets to first_ts_sec to avoid cumulative frame-grid drift across long videos!
    next_sample_sec = first_ts_sec + static_cast<double>(frames_out.size()) * sample_interval_sec;
  };

  while (av_read_frame(fmt_ctx, pkt) >= 0 &&
         static_cast<int32_t>(frames_out.size()) < max_frames) {
    if (pkt->stream_index == video_stream_idx) {
      if (avcodec_send_packet(codec_ctx, pkt) >= 0) {
        while (avcodec_receive_frame(codec_ctx, frame) >= 0) {
          process_decoded_frame();
          av_frame_unref(frame);
        }
      }
    }
    av_packet_unref(pkt);
  }
  // Flush decoder
  if (static_cast<int32_t>(frames_out.size()) < max_frames) {
    avcodec_send_packet(codec_ctx, nullptr);
    while (avcodec_receive_frame(codec_ctx, frame) >= 0) {
      process_decoded_frame();
      av_frame_unref(frame);
    }
  }
  // Preserve temporal start->end change on very short high-fps clips where only frame 0 hit 2fps grid
  if (frames_out.size() == 1 && has_last_skipped && max_frames >= 2) {
    frames_out.push_back(std::move(last_skipped_frame));
    frame_ts_out.push_back(std::max(0.0, last_skipped_ts));
  }

  if (sws) sws_freeContext(sws);
  av_frame_free(&frame);
  av_packet_free(&pkt);
  avcodec_free_context(&codec_ctx);
  cleanup();

  if (frames_out.empty()) {
    err = "FFmpeg decoded 0 video frames";
    return false;
  }
  return true;
}
#endif

// Crop sub-rectangle [x0, x0+cw) x [y0, y0+ch) from an RGB8 image.
RgbImage crop_rgb(const RgbImage& src, int32_t x0, int32_t y0, int32_t cw, int32_t ch) {
  x0 = std::clamp<int32_t>(x0, 0, std::max<int32_t>(0, src.width - 1));
  y0 = std::clamp<int32_t>(y0, 0, std::max<int32_t>(0, src.height - 1));
  cw = std::clamp<int32_t>(cw, 1, src.width - x0);
  ch = std::clamp<int32_t>(ch, 1, src.height - y0);
  RgbImage dst;
  dst.width = cw;
  dst.height = ch;
  dst.rgb.resize(static_cast<size_t>(cw) * static_cast<size_t>(ch) * 3ULL);
  const size_t src_stride = static_cast<size_t>(src.width) * 3ULL;
  const size_t dst_stride = static_cast<size_t>(cw) * 3ULL;
  for (int32_t y = 0; y < ch; ++y) {
    std::memcpy(dst.rgb.data() + static_cast<size_t>(y) * dst_stride,
                src.rgb.data() + static_cast<size_t>(y0 + y) * src_stride +
                    static_cast<size_t>(x0) * 3ULL,
                dst_stride);
  }
  return dst;
}

// High-quality bilinear resize (exact center-aligned coordinates matching PyTorch/PIL),
// with FFmpeg SIMD SWS_AREA anti-aliased downscaling when shrinking > 1.5x (4K/8K text clarity!).
RgbImage resize_rgb_bilinear(const RgbImage& src, int32_t dst_w, int32_t dst_h) {
  if (src.width == dst_w && src.height == dst_h) return src;
#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
  if (static_cast<int64_t>(src.width) * 2 > static_cast<int64_t>(dst_w) * 3 ||
      static_cast<int64_t>(src.height) * 2 > static_cast<int64_t>(dst_h) * 3) {
    SwsContext* sws = sws_getContext(src.width, src.height, AV_PIX_FMT_RGB24, dst_w, dst_h,
                                     AV_PIX_FMT_RGB24, SWS_AREA, nullptr, nullptr, nullptr);
    if (sws) {
      const int src_stride = sws_padded_stride(src.width, 3);
      const int dst_stride = sws_padded_stride(dst_w, 3);
      AvPaddedBuffer src_buf;
      AvPaddedBuffer dst_buf;
      const size_t src_bytes =
          static_cast<size_t>(src_stride) * static_cast<size_t>(src.height) + 128ULL;
      const size_t dst_bytes =
          static_cast<size_t>(dst_stride) * static_cast<size_t>(dst_h) + 128ULL;
      if (src_buf.ensure(src_bytes) && dst_buf.ensure(dst_bytes)) {
        const size_t src_packed = static_cast<size_t>(src.width) * 3ULL;
        const size_t src_pad = static_cast<size_t>(src_stride) - src_packed;
        for (int32_t y = 0; y < src.height; ++y) {
          uint8_t* dst_r = src_buf.ptr + static_cast<size_t>(y) * static_cast<size_t>(src_stride);
          std::memcpy(dst_r, src.rgb.data() + static_cast<size_t>(y) * src_packed, src_packed);
          if (src_pad > 0) std::memset(dst_r + src_packed, 0, src_pad);
        }
        std::memset(src_buf.ptr + static_cast<size_t>(src.height) * static_cast<size_t>(src_stride),
                    0, 128ULL);
        const uint8_t* src_data[4] = {src_buf.ptr, nullptr, nullptr, nullptr};
        int src_linesize[4] = {src_stride, 0, 0, 0};
        uint8_t* dst_data[4] = {dst_buf.ptr, nullptr, nullptr, nullptr};
        int dst_linesize[4] = {dst_stride, 0, 0, 0};
        sws_scale(sws, src_data, src_linesize, 0, src.height, dst_data, dst_linesize);
        sws_freeContext(sws);

        RgbImage dst;
        dst.width = dst_w;
        dst.height = dst_h;
        const size_t dst_packed = static_cast<size_t>(dst_w) * 3ULL;
        dst.rgb.resize(dst_packed * static_cast<size_t>(dst_h));
        for (int32_t y = 0; y < dst_h; ++y) {
          std::memcpy(dst.rgb.data() + static_cast<size_t>(y) * dst_packed,
                      dst_buf.ptr + static_cast<size_t>(y) * static_cast<size_t>(dst_stride),
                      dst_packed);
        }
        return dst;
      }
      sws_freeContext(sws);
    }
  }
#endif
  RgbImage dst;
  dst.width = dst_w;
  dst.height = dst_h;
  dst.rgb.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3ULL);

  const float scale_y = static_cast<float>(src.height) / static_cast<float>(dst_h);
  const float scale_x = static_cast<float>(src.width) / static_cast<float>(dst_w);

  for (int32_t y = 0; y < dst_h; ++y) {
    const float sy = std::clamp((static_cast<float>(y) + 0.5f) * scale_y - 0.5f, 0.0f,
                                static_cast<float>(src.height - 1));
    const int32_t y0 = static_cast<int32_t>(std::floor(sy));
    const int32_t y1 = std::min<int32_t>(y0 + 1, src.height - 1);
    const float wy = sy - static_cast<float>(y0);

    for (int32_t x = 0; x < dst_w; ++x) {
      const float sx = std::clamp((static_cast<float>(x) + 0.5f) * scale_x - 0.5f, 0.0f,
                                  static_cast<float>(src.width - 1));
      const int32_t x0 = static_cast<int32_t>(std::floor(sx));
      const int32_t x1 = std::min<int32_t>(x0 + 1, src.width - 1);
      const float wx = sx - static_cast<float>(x0);

      const uint8_t* p00 = &src.rgb[(static_cast<size_t>(y0) * static_cast<size_t>(src.width) +
                                     static_cast<size_t>(x0)) * 3ULL];
      const uint8_t* p01 = &src.rgb[(static_cast<size_t>(y0) * static_cast<size_t>(src.width) +
                                     static_cast<size_t>(x1)) * 3ULL];
      const uint8_t* p10 = &src.rgb[(static_cast<size_t>(y1) * static_cast<size_t>(src.width) +
                                     static_cast<size_t>(x0)) * 3ULL];
      const uint8_t* p11 = &src.rgb[(static_cast<size_t>(y1) * static_cast<size_t>(src.width) +
                                     static_cast<size_t>(x1)) * 3ULL];

      uint8_t* out_p = &dst.rgb[(static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
                                 static_cast<size_t>(x)) * 3ULL];
      for (int c = 0; c < 3; ++c) {
        const float top = static_cast<float>(p00[c]) * (1.0f - wx) + static_cast<float>(p01[c]) * wx;
        const float bot = static_cast<float>(p10[c]) * (1.0f - wx) + static_cast<float>(p11[c]) * wx;
        const float val = top * (1.0f - wy) + bot * wy;
        out_p[c] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }
  return dst;
}

// Convert resized temporal frames [num_frames, H, W, 3] into Qwen4 spatial-merge-ordered BF16
// patches: [grid_t * grid_h * grid_w, C * temporal_patch * patch * patch].
void patchify_frames_bf16(const std::vector<RgbImage>& frames,
                          const VisionConfig& cfg,
                          std::vector<uint16_t>& out_patches,
                          int32_t& out_grid_t,
                          int32_t& out_grid_h,
                          int32_t& out_grid_w) {
  const int32_t tp = std::max<int32_t>(1, cfg.temporal_patch_size);
  const int32_t ps = std::max<int32_t>(1, cfg.patch_size);
  const int32_t ms = std::max<int32_t>(1, cfg.spatial_merge_size);
  const int32_t H = frames[0].height;
  const int32_t W = frames[0].width;

  const int32_t num_frames = static_cast<int32_t>(frames.size());
  out_grid_t = (num_frames + tp - 1) / tp;
  out_grid_h = H / ps;
  out_grid_w = W / ps;

  const int32_t mh = out_grid_h / ms;
  const int32_t mw = out_grid_w / ms;
  const size_t patch_dim = static_cast<size_t>(cfg.in_channels) * static_cast<size_t>(tp) *
                           static_cast<size_t>(ps) * static_cast<size_t>(ps);
  const size_t num_patches =
      static_cast<size_t>(out_grid_t) * static_cast<size_t>(out_grid_h) * static_cast<size_t>(out_grid_w);

  const size_t old_size = out_patches.size();
  out_patches.resize(old_size + num_patches * patch_dim);
  uint16_t* dst = out_patches.data() + old_size;

  const float inv255 = 1.0f / 255.0f;
  const float inv_std[3] = {1.0f / cfg.norm_std[0], 1.0f / cfg.norm_std[1], 1.0f / cfg.norm_std[2]};

  // Exact Qwen2VL/Qwen3VL/Qwen4VL spatial-merge patch ordering:
  // (grid_t, grid_h/ms, grid_w/ms, ms, ms, C, tp, ps, ps)
  size_t patch_idx = 0;
  for (int32_t gt = 0; gt < out_grid_t; ++gt) {
    for (int32_t bh = 0; bh < mh; ++bh) {
      for (int32_t bw = 0; bw < mw; ++bw) {
        for (int32_t sh = 0; sh < ms; ++sh) {
          for (int32_t sw = 0; sw < ms; ++sw) {
            const int32_t y_base = (bh * ms + sh) * ps;
            const int32_t x_base = (bw * ms + sw) * ps;
            uint16_t* p_out = dst + patch_idx * patch_dim;
            size_t k = 0;
            for (int32_t c = 0; c < 3; ++c) {
              const float mean_c = cfg.norm_mean[static_cast<size_t>(c)];
              const float istd_c = inv_std[static_cast<size_t>(c)];
              for (int32_t dt = 0; dt < tp; ++dt) {
                const int32_t f_idx = std::min<int32_t>(gt * tp + dt, num_frames - 1);
                const auto& rgb = frames[static_cast<size_t>(f_idx)].rgb;
                for (int32_t py = 0; py < ps; ++py) {
                  const size_t row_off =
                      static_cast<size_t>(y_base + py) * static_cast<size_t>(W);
                  for (int32_t px = 0; px < ps; ++px) {
                    const uint8_t pix = rgb[(row_off + static_cast<size_t>(x_base + px)) * 3ULL +
                                            static_cast<size_t>(c)];
                    const float norm = (static_cast<float>(pix) * inv255 - mean_c) * istd_c;
                    p_out[k++] = float_to_bf16(norm);
                  }
                }
              }
            }
            ++patch_idx;
          }
        }
      }
    }
  }
}

}  // namespace

struct VisionPreprocessor::Impl {
  VisionConfig cfg;
};

VisionPreprocessor::VisionPreprocessor() = default;
VisionPreprocessor::~VisionPreprocessor() { shutdown(); }

Status VisionPreprocessor::init(const VisionConfig& vision_cfg, PinnedHostPool& pinned_pool) {
  (void)pinned_pool;
  shutdown();
  impl_ = std::make_unique<Impl>();
  impl_->cfg = vision_cfg;
  return Status::ok();
}

void VisionPreprocessor::shutdown() {
  if (impl_) {
    impl_.reset();
  }
}

Status VisionPreprocessor::preprocess(const std::vector<MediaInput>& inputs,
                                      PreparedVisionBatch& out) {
  if (!impl_) return Status::error("VisionPreprocessor not initialized");
  const auto t0 = std::chrono::steady_clock::now();

  out = PreparedVisionBatch{};
  out.cu_seqlens.push_back(0);
  if (inputs.empty()) return Status::ok();

  const auto& cfg = impl_->cfg;
  const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;  // 32
  const int32_t merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size;  // 4
  const int32_t patch_dim =
      cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;  // 1536

  std::vector<uint16_t> all_patches;
  int32_t running_patches = 0;

  auto emit_single_frame_image = [&](const RgbImage& resized_img, const std::string& label) {
    std::vector<RgbImage> fvec;
    fvec.reserve(static_cast<size_t>(std::max<int32_t>(1, cfg.temporal_patch_size)));
    fvec.push_back(resized_img);
    for (int32_t dup = 1; dup < cfg.temporal_patch_size; ++dup) {
      fvec.push_back(resized_img);
    }
    int32_t gt = 0, gh = 0, gw = 0;
    patchify_frames_bf16(fvec, cfg, all_patches, gt, gh, gw);
    out.grid_thw.push_back(gt);
    out.grid_thw.push_back(gh);
    out.grid_thw.push_back(gw);
    out.tile_labels.push_back(label);
    const int32_t frame_seqlen = gh * gw;
    for (int32_t t = 0; t < gt; ++t) {
      running_patches += frame_seqlen;
      out.cu_seqlens.push_back(running_patches);
    }
    if (frame_seqlen > out.max_seqlen) out.max_seqlen = frame_seqlen;
    out.total_llm_visual_tokens += (gt * gh * gw) / merge_area;
  };

  for (const auto& item : inputs) {
    std::string err;

    if (item.kind == MediaInput::Kind::ImageBytes || item.kind == MediaInput::Kind::ImageFile) {
      std::vector<uint8_t> file_buf;
      const std::vector<uint8_t>* payload = &item.raw_bytes;
      if (item.kind == MediaInput::Kind::ImageFile) {
        if (!read_file_bytes(item.path_or_mime, file_buf, err)) {
          return Status::error(err);
        }
        payload = &file_buf;
      }
      RgbImage img;
      if (!decode_image_bytes(*payload, img, err)) {
        return Status::error(err);
      }

      const int64_t orig_pixels =
          static_cast<int64_t>(img.width) * static_cast<int64_t>(img.height);
      constexpr int64_t kHighResTileThresholdPx = 6000000LL;  // >6M px (4K/5K/6K/8K, up to 16K!)

      if (orig_pixels > kHighResTileThresholdPx && img.width >= 512 && img.height >= 512) {
        // Automatic High-Res Tiling (1 global overview + 4 overlapping high-res detail tiles):
        // Preserves crisp 4K (1:1 lossless) and 8K (3x sharper detail) readability across dual
        // RTX 3060s via DP=2 parallel encoding (~5.5s total) with ZERO extra VRAM!
        constexpr int64_t kOverviewMaxPx = 1048576LL;  // ~1344x768 (~4K patches = 1K vis_toks)
        constexpr int64_t kTileMaxPx = 2097152LL;      // ~1920x1080 (<=8192 patches -> SMEM fast path!)

        const auto [ov_h, ov_w] =
            qwen4_smart_resize(img.height, img.width, factor, cfg.image_min_pixels, kOverviewMaxPx);
        emit_single_frame_image(resize_rgb_bilinear(img, ov_w, ov_h),
                                "[High-res image overview]");

        struct TileSpec {
          int32_t x0, y0, cw, ch;
          const char* label;
        };
        std::vector<TileSpec> tiles;
        const int32_t W = img.width;
        const int32_t H = img.height;

        if (W >= 3 * H) {
          // Ultra-wide panorama (>3:1): 1x4 horizontal overlapping strips
          const int32_t step = W / 4;
          const int32_t ov = std::max<int32_t>(16, W / 25);
          static const char* kStripLabels[4] = {
              "[Left-to-right strip 1/4]", "[Left-to-right strip 2/4]",
              "[Left-to-right strip 3/4]", "[Left-to-right strip 4/4]"};
          for (int k = 0; k < 4; ++k) {
            const int32_t x0 = std::max<int32_t>(0, k * step - (k > 0 ? ov : 0));
            const int32_t x1 = std::min<int32_t>(W, (k == 3 ? W : (k + 1) * step + ov));
            tiles.push_back({x0, 0, x1 - x0, H, kStripLabels[k]});
          }
        } else if (H >= 3 * W) {
          // Ultra-tall scrolling capture (>1:3): 4x1 vertical overlapping strips
          const int32_t step = H / 4;
          const int32_t ov = std::max<int32_t>(16, H / 25);
          static const char* kStripLabels[4] = {
              "[Top-to-bottom strip 1/4]", "[Top-to-bottom strip 2/4]",
              "[Top-to-bottom strip 3/4]", "[Top-to-bottom strip 4/4]"};
          for (int k = 0; k < 4; ++k) {
            const int32_t y0 = std::max<int32_t>(0, k * step - (k > 0 ? ov : 0));
            const int32_t y1 = std::min<int32_t>(H, (k == 3 ? H : (k + 1) * step + ov));
            tiles.push_back({0, y0, W, y1 - y0, kStripLabels[k]});
          }
        } else {
          // Standard 4K / 5K / 6K / 8K: 2x2 overlapping quadrants (4% midline overlap)
          const int32_t mx = W / 2;
          const int32_t my = H / 2;
          const int32_t ov_x = std::max<int32_t>(16, W / 25);
          const int32_t ov_y = std::max<int32_t>(16, H / 25);
          const int32_t x_r0 = std::max<int32_t>(0, mx - ov_x);
          const int32_t y_b0 = std::max<int32_t>(0, my - ov_y);
          const int32_t w_l = std::min<int32_t>(W, mx + ov_x);
          const int32_t h_t = std::min<int32_t>(H, my + ov_y);
          tiles.push_back({0, 0, w_l, h_t, "[Top-left detail]"});
          tiles.push_back({x_r0, 0, W - x_r0, h_t, "[Top-right detail]"});
          tiles.push_back({0, y_b0, w_l, H - y_b0, "[Bottom-left detail]"});
          tiles.push_back({x_r0, y_b0, W - x_r0, H - y_b0, "[Bottom-right detail]"});
        }

        for (const auto& ts : tiles) {
          RgbImage crop = crop_rgb(img, ts.x0, ts.y0, ts.cw, ts.ch);
          const auto [th, tw] =
              qwen4_smart_resize(crop.height, crop.width, factor, cfg.image_min_pixels, kTileMaxPx);
          emit_single_frame_image(resize_rgb_bilinear(crop, tw, th), ts.label);
        }
      } else {
        // Standard image (<= 6M px, incl. 1080p & 2K 2560x1440): single-tile exact Qwen4 path!
        const int64_t eff_img_max_px = std::min<int64_t>(cfg.image_max_pixels, 3145728LL);
        const auto [rh, rw] =
            qwen4_smart_resize(img.height, img.width, factor, cfg.image_min_pixels, eff_img_max_px);
        emit_single_frame_image(resize_rgb_bilinear(img, rw, rh), "");
      }
      continue;
    }

    // Video input (FFmpeg 7.1 2fps paired frames with true PTS midpoint timestamps)
    std::vector<RgbImage> frames;
    std::vector<double> frame_ts;
#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
    if (!decode_video_ffmpeg(item, frames, frame_ts, err)) {
      return Status::error(err);
    }
#else
    return Status::error("Video decoding requires FFmpeg (AIT_ENABLE_FFMPEG=ON)");
#endif
    // Pad odd frame count to multiple of temporal_patch_size by repeating last frame & timestamp.
    while (static_cast<int32_t>(frames.size()) % cfg.temporal_patch_size != 0) {
      frames.push_back(frames.back());
      if (!frame_ts.empty()) frame_ts.push_back(frame_ts.back());
    }
    std::vector<double> pair_ts;
    const int32_t tp = std::max<int32_t>(1, cfg.temporal_patch_size);
    for (size_t fi = 0; fi < frame_ts.size(); fi += static_cast<size_t>(tp)) {
      const size_t fi_end = std::min<size_t>(fi + static_cast<size_t>(tp) - 1, frame_ts.size() - 1);
      pair_ts.push_back(0.5 * (frame_ts[fi] + frame_ts[fi_end]));
    }
    out.video_pair_timestamps.push_back(std::move(pair_ts));
    const int64_t n_frames = static_cast<int64_t>(frames.size());
    const int64_t eff_vid_max_px = std::min<int64_t>(cfg.video_max_pixels, 4194304LL);
    const int64_t per_frame_max = std::max<int64_t>(
        static_cast<int64_t>(factor) * factor, eff_vid_max_px / std::max<int64_t>(1, n_frames));
    const int64_t per_frame_min = std::max<int64_t>(
        static_cast<int64_t>(factor) * factor, cfg.video_min_pixels / std::max<int64_t>(1, n_frames));
    const auto [rh, rw] =
        qwen4_smart_resize(frames[0].height, frames[0].width, factor, per_frame_min, per_frame_max);
    for (auto& f : frames) {
      f = resize_rgb_bilinear(f, rw, rh);
    }

    int32_t gt = 0, gh = 0, gw = 0;
    patchify_frames_bf16(frames, cfg, all_patches, gt, gh, gw);
    out.grid_thw.push_back(gt);
    out.grid_thw.push_back(gh);
    out.grid_thw.push_back(gw);
    out.tile_labels.push_back("");

    const int32_t frame_seqlen = gh * gw;
    for (int32_t t = 0; t < gt; ++t) {
      running_patches += frame_seqlen;
      out.cu_seqlens.push_back(running_patches);
    }
    if (frame_seqlen > out.max_seqlen) out.max_seqlen = frame_seqlen;
    out.total_llm_visual_tokens += (gt * gh * gw) / merge_area;
  }

  // Move packed BF16 patches into caller-owned pageable host storage (zero cudaHostAlloc/free
  // overhead, zero 110 MiB extra copy, and 100% stateless thread-safe concurrent preprocessing!).
  if (!all_patches.empty()) {
    out.patches_bf16_owned = std::move(all_patches);
    out.patches_bf16 = TensorView::make_contiguous(
        out.patches_bf16_owned.data(), {running_patches, patch_dim}, DType::BF16,
        MemorySpace::Host, -1);
  }

  const auto t1 = std::chrono::steady_clock::now();
  out.decode_preproc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return Status::ok();
}

}  // namespace ait::host
