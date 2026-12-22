#include "ait/kernels.h"

namespace ait::kernels::qsa {

// Scaffold stubs for @kernels to replace with QSA Sparse Attention & Warp-Parallel FP8 Indexer.
Status qsa_indexer_compress_k_bf16(const TensorView&, const TensorView&, const TensorView&,
                                   double, const std::array<int32_t, 3>&, float,
                                   QsaLayerCacheView&, int32_t, void*) {
  return Status::error("qsa::qsa_indexer_compress_k_bf16 not yet implemented (owned by @kernels)");
}

Status qsa_kv_append(const TensorView&, const TensorView&, const TensorView&,
                     QsaLayerCacheView&, int32_t, void*) {
  return Status::error("qsa::qsa_kv_append not yet implemented (owned by @kernels)");
}

Status qsa_indexer_topk(const TensorView&, const QsaLayerCacheView&, TensorView&,
                        TensorView&, TensorView&, void*, size_t, void*) {
  return Status::error("qsa::qsa_indexer_topk not yet implemented (owned by @kernels)");
}

Status qsa_sparse_decode_attn(const TensorView&, const TensorView&, const QsaLayerCacheView&,
                              const TensorView&, TensorView&, float, void*, size_t, void*) {
  return Status::error("qsa::qsa_sparse_decode_attn not yet implemented (owned by @kernels)");
}

Status qsa_prefill_attn(const TensorView&, const TensorView&, const TensorView&,
                        const TensorView&, const QsaLayerCacheView&, const TensorView&,
                        int32_t, TensorView&, float, void*, size_t, void*) {
  return Status::error("qsa::qsa_prefill_attn not yet implemented (owned by @kernels)");
}

}  // namespace ait::kernels::qsa
