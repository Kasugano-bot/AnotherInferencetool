#include "ait/kernels.h"

namespace ait::kernels::vit {

// Scaffold stubs for @kernels to replace with lossless BF16 Streaming ViT kernels.
Status vit_patch_embed_bf16(const TensorView&, const TensorView&, const TensorView&,
                            TensorView&, void*) {
  return Status::error("vit::vit_patch_embed_bf16 not yet implemented (owned by @kernels)");
}

Status vit_add_pos_embed_bf16(TensorView&, const TensorView&, const TensorView&, int32_t, void*) {
  return Status::error("vit::vit_add_pos_embed_bf16 not yet implemented (owned by @kernels)");
}

Status vit_layernorm_bf16(const TensorView&, const TensorView&, const TensorView&, TensorView&,
                          float, void*) {
  return Status::error("vit::vit_layernorm_bf16 not yet implemented (owned by @kernels)");
}

Status vit_gelu_tanh_bf16(const TensorView&, TensorView&, void*) {
  return Status::error("vit::vit_gelu_tanh_bf16 not yet implemented (owned by @kernels)");
}

Status vit_rotary_2d_bf16(TensorView&, TensorView&, const TensorView&, const TensorView&, void*) {
  return Status::error("vit::vit_rotary_2d_bf16 not yet implemented (owned by @kernels)");
}

Status vit_varlen_flash_attn_bf16(const TensorView&, const TensorView&, const TensorView&,
                                  const TensorView&, int32_t, TensorView&, float, bool,
                                  void*, size_t, void*) {
  return Status::error("vit::vit_varlen_flash_attn_bf16 not yet implemented (owned by @kernels)");
}

Status vit_linear_bf16(const TensorView&, const TensorView&, const TensorView&, TensorView&,
                       bool, void*) {
  return Status::error("vit::vit_linear_bf16 not yet implemented (owned by @kernels)");
}

Status vit_spatial_merger_bf16(const TensorView&, const TensorView&, const TensorView&,
                               const TensorView&, const TensorView&, const TensorView&,
                               const TensorView&, int32_t, TensorView&, void*, size_t, void*) {
  return Status::error("vit::vit_spatial_merger_bf16 not yet implemented (owned by @kernels)");
}

}  // namespace ait::kernels::vit
