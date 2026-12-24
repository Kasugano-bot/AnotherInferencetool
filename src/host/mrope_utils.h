#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "ait/config.h"

namespace ait::host {

// Qwen4VL dynamic resolution smart_resize matching Qwen2VL/Qwen3VL/Qwen4VL processor:
// Ensures height & width are divisible by factor = patch_size * spatial_merge_size (32),
// aspect ratio <= 200, and total pixels in [min_pixels, max_pixels].
inline std::pair<int32_t, int32_t> qwen4_smart_resize(int32_t height,
                                                      int32_t width,
                                                      int32_t factor,
                                                      int64_t min_pixels,
                                                      int64_t max_pixels) {
  if (height <= 0) height = factor;
  if (width <= 0) width = factor;
  if (factor <= 0) factor = 32;

  double h_d = static_cast<double>(height);
  double w_d = static_cast<double>(width);
  if (h_d > w_d * 200.0) h_d = w_d * 200.0;
  if (w_d > h_d * 200.0) w_d = h_d * 200.0;
  const double f_d = static_cast<double>(factor);

  int32_t h_bar = std::max<int32_t>(factor, static_cast<int32_t>(std::llround(h_d / f_d)) * factor);
  int32_t w_bar = std::max<int32_t>(factor, static_cast<int32_t>(std::llround(w_d / f_d)) * factor);

  const int64_t area_bar = static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar);
  if (max_pixels > 0 && area_bar > max_pixels) {
    const double beta = std::sqrt((h_d * w_d) / static_cast<double>(max_pixels));
    h_bar = std::max<int32_t>(factor, static_cast<int32_t>(std::floor(h_d / beta / f_d)) * factor);
    w_bar = std::max<int32_t>(factor, static_cast<int32_t>(std::floor(w_d / beta / f_d)) * factor);
  } else if (min_pixels > 0 && area_bar < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) / std::max(1.0, h_d * w_d));
    h_bar = std::max<int32_t>(factor, static_cast<int32_t>(std::ceil(h_d * beta / f_d)) * factor);
    w_bar = std::max<int32_t>(factor, static_cast<int32_t>(std::ceil(w_d * beta / f_d)) * factor);
  }
  if (max_pixels > 0) {
    const int64_t min_possible = static_cast<int64_t>(factor) * static_cast<int64_t>(factor);
    const int64_t eff_max = std::max<int64_t>(max_pixels, min_possible);
    while (static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar) > eff_max) {
      if (h_bar == factor && w_bar == factor) break;
      const int64_t cur_area = static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar);
      if (h_bar == factor) {
        const int32_t max_w = static_cast<int32_t>((eff_max / factor) / factor) * factor;
        w_bar = std::max<int32_t>(factor, max_w);
        break;
      }
      if (w_bar == factor) {
        const int32_t max_h = static_cast<int32_t>((eff_max / factor) / factor) * factor;
        h_bar = std::max<int32_t>(factor, max_h);
        break;
      }
      const double beta =
          std::sqrt(static_cast<double>(cur_area) / static_cast<double>(eff_max));
      int32_t next_h =
          std::max<int32_t>(factor, static_cast<int32_t>(std::floor(h_bar / beta / f_d)) * factor);
      int32_t next_w =
          std::max<int32_t>(factor, static_cast<int32_t>(std::floor(w_bar / beta / f_d)) * factor);
      if (next_h == h_bar && next_w == w_bar) {
        if (h_bar >= w_bar && h_bar > factor) next_h -= factor;
        else if (w_bar > factor) next_w -= factor;
        else break;
      }
      h_bar = next_h;
      w_bar = next_w;
    }
  }
  return {h_bar, w_bar};
}

// Compute Qwen4 video frame-pair midpoint timestamps matching Qwen4VLProcessor._calculate_timestamps.
inline std::vector<double> compute_video_pair_timestamps(const std::vector<int32_t>& frame_indices,
                                                         double native_fps,
                                                         int32_t temporal_patch_size = 2) {
  if (frame_indices.empty()) return {};
  if (native_fps <= 0.0) native_fps = 24.0;
  if (temporal_patch_size <= 0) temporal_patch_size = 2;

  std::vector<int32_t> padded = frame_indices;
  const int32_t rem = static_cast<int32_t>(padded.size()) % temporal_patch_size;
  if (rem != 0) {
    const int32_t pad = temporal_patch_size - rem;
    for (int32_t i = 0; i < pad; ++i) padded.push_back(padded.back());
  }

  std::vector<double> out;
  out.reserve(padded.size() / static_cast<size_t>(temporal_patch_size));
  for (size_t i = 0; i < padded.size(); i += static_cast<size_t>(temporal_patch_size)) {
    const double t0 = static_cast<double>(padded[i]) / native_fps;
    const double t1 = static_cast<double>(padded[i + static_cast<size_t>(temporal_patch_size) - 1]) /
                      native_fps;
    out.push_back(0.5 * (t0 + t1));
  }
  return out;
}

// Exact 3D mRoPE position ID generator matching Qwen4MoeModel.get_rope_index():
//   - input_ids: expanded token sequence [seq_len]
//   - image_grid_thw: flattened [num_images * 3] (T, H, W)
//   - video_grid_thw: flattened [num_videos * 3] (T, H, W) — each video's T is split into T
//     separate (1, H, W) grids because Qwen4 separates video frames with `<t.d seconds>` timestamps!
// Outputs:
//   - out_pos_ids_3xT: [3 * seq_len] row-major [dim (0=T,1=H,2=W), pos]
//   - out_mrope_delta: max_pos + 1 - seq_len (added to decode step pos for text tokens)
inline void compute_mrope_position_ids(const std::vector<int32_t>& input_ids,
                                       const std::vector<int32_t>& image_grid_thw,
                                       const std::vector<int32_t>& video_grid_thw,
                                       const ModelConfig& cfg,
                                       std::vector<int32_t>& out_pos_ids_3xT,
                                       int32_t& out_mrope_delta) {
  const int32_t seq_len = static_cast<int32_t>(input_ids.size());
  out_pos_ids_3xT.assign(static_cast<size_t>(seq_len) * 3ULL, 0);
  out_mrope_delta = 0;
  if (seq_len == 0) return;

  const int32_t spatial_merge = std::max<int32_t>(1, cfg.vision.spatial_merge_size);

  // Split video_grid_thw into per-temporal-slice (1, H, W) grids exactly like HF get_rope_index.
  std::vector<std::array<int32_t, 3>> img_grids;
  for (size_t i = 0; i + 2 < image_grid_thw.size(); i += 3) {
    img_grids.push_back({image_grid_thw[i], image_grid_thw[i + 1], image_grid_thw[i + 2]});
  }
  std::vector<std::array<int32_t, 3>> vid_grids;
  for (size_t i = 0; i + 2 < video_grid_thw.size(); i += 3) {
    const int32_t t = std::max<int32_t>(1, video_grid_thw[i]);
    const int32_t h = video_grid_thw[i + 1];
    const int32_t w = video_grid_thw[i + 2];
    for (int32_t ti = 0; ti < t; ++ti) {
      vid_grids.push_back({1, h, w});
    }
  }

  // Classify each token into modality: 0=text, 1=image_pad, 2=video_pad.
  std::vector<uint8_t> mm_type(static_cast<size_t>(seq_len), 0);
  for (int32_t i = 0; i < seq_len; ++i) {
    if (input_ids[static_cast<size_t>(i)] == cfg.image_token_id) {
      mm_type[static_cast<size_t>(i)] = 1;
    } else if (input_ids[static_cast<size_t>(i)] == cfg.video_token_id) {
      mm_type[static_cast<size_t>(i)] = 2;
    }
  }

  size_t img_cursor = 0;
  size_t vid_cursor = 0;
  int32_t current_pos = 0;
  int32_t max_pos = -1;

  int32_t idx = 0;
  while (idx < seq_len) {
    const uint8_t m = mm_type[static_cast<size_t>(idx)];
    int32_t end = idx + 1;
    while (end < seq_len && mm_type[static_cast<size_t>(end)] == m) ++end;
    const int32_t run_len = end - idx;

    if (m == 0) {
      for (int32_t k = 0; k < run_len; ++k) {
        const int32_t p = current_pos + k;
        out_pos_ids_3xT[static_cast<size_t>(idx + k)] = p;
        out_pos_ids_3xT[static_cast<size_t>(seq_len + idx + k)] = p;
        out_pos_ids_3xT[static_cast<size_t>(2 * seq_len + idx + k)] = p;
        if (p > max_pos) max_pos = p;
      }
      current_pos += run_len;
    } else {
      std::array<int32_t, 3> grid = {1, spatial_merge, run_len * spatial_merge};
      if (m == 1 && img_cursor < img_grids.size()) {
        grid = img_grids[img_cursor++];
      } else if (m == 2 && vid_cursor < vid_grids.size()) {
        grid = vid_grids[vid_cursor++];
      }
      const int32_t llm_t = std::max<int32_t>(1, grid[0]);
      const int32_t llm_h = std::max<int32_t>(1, grid[1] / spatial_merge);
      const int32_t llm_w = std::max<int32_t>(1, grid[2] / spatial_merge);

      int32_t local_max = current_pos;
      int32_t k = 0;
      for (int32_t ti = 0; ti < llm_t && k < run_len; ++ti) {
        for (int32_t hi = 0; hi < llm_h && k < run_len; ++hi) {
          for (int32_t wi = 0; wi < llm_w && k < run_len; ++wi) {
            const int32_t pt = current_pos + ti;
            const int32_t ph = current_pos + hi;
            const int32_t pw = current_pos + wi;
            out_pos_ids_3xT[static_cast<size_t>(idx + k)] = pt;
            out_pos_ids_3xT[static_cast<size_t>(seq_len + idx + k)] = ph;
            out_pos_ids_3xT[static_cast<size_t>(2 * seq_len + idx + k)] = pw;
            local_max = std::max({local_max, pt, ph, pw});
            ++k;
          }
        }
      }
      // Fallback fill if run_len exceeded grid product
      while (k < run_len) {
        ++local_max;
        out_pos_ids_3xT[static_cast<size_t>(idx + k)] = local_max;
        out_pos_ids_3xT[static_cast<size_t>(seq_len + idx + k)] = local_max;
        out_pos_ids_3xT[static_cast<size_t>(2 * seq_len + idx + k)] = local_max;
        ++k;
      }
      if (local_max > max_pos) max_pos = local_max;
      current_pos = local_max + 1;
    }
    idx = end;
  }

  out_mrope_delta = (max_pos + 1) - seq_len;
}

}  // namespace ait::host
