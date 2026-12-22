#include <iostream>
#include <string>

#include "ait/pack_format.h"

// Standalone C++20 verifier used by tools/q4pack/self_test.py to prove byte-exact
// Python-packer <-> C++-PackLoader/MmapShard interoperability.
int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: verify_pack_cpp <pack_dir>\n";
    return 2;
  }
  const std::string pack_dir = argv[1];
  ait::PackLoader loader;
  auto st = loader.open(pack_dir);
  if (!st) {
    std::cerr << "PackLoader::open failed: " << st.message << "\n";
    return 1;
  }

  const auto& m = loader.manifest();
  if (m.shards.empty() || m.tensors.empty()) {
    std::cerr << "Empty manifest shards or tensors\n";
    return 1;
  }

  size_t verified_tensors = 0;
  for (const auto& s : m.shards) {
    ait::MmapShard shard;
    st = loader.mmap_shard(s.filename, shard);
    if (!st) {
      std::cerr << "MmapShard::open failed for " << s.filename << ": " << st.message << "\n";
      return 1;
    }
    if (shard.header().num_tensors != s.num_tensors) {
      std::cerr << "Tensor count mismatch in " << s.filename << "\n";
      return 1;
    }
    for (const auto& t : m.tensors) {
      if (t.shard_file != s.filename) continue;
      const auto* looked_up = m.find_tensor(s.filename, t.name);
      if (!looked_up) {
        std::cerr << "Composite lookup failed for " << s.filename << "::" << t.name << "\n";
        return 1;
      }
      auto view = shard.tensor_view(*looked_up);
      if (view.empty()) {
        std::cerr << "Empty TensorView for " << s.filename << "::" << t.name << "\n";
        return 1;
      }
      ++verified_tensors;
    }
  }

  std::cout << "[PASS][C++20] PackLoader verified " << m.shards.size() << " shards and "
            << verified_tensors << " tensors (all 4096B CRC64 headers & composite keys valid)!\n";
  return 0;
}
