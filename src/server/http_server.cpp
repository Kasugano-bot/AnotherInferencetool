#include "ait/host.h"
#include "ait/runtime.h"

#include <iostream>

namespace ait::server {

// Scaffold stub for @runtime-host (OpenAI multimodal + Telemetry HTTP/SSE server).
int run_http_server(const RuntimeConfig& cfg,
                    runtime::ModelRunner&,
                    host::TelemetryCollector&) {
  std::cout << "[ait-server] Scaffold stub ready for http://" << cfg.host << ":" << cfg.port
            << " (profile=" << profile_name(cfg.profile)
            << ", kv=" << kv_mode_name(cfg.kv_mode)
            << ", engram=" << engram_mode_name(cfg.engram_mode)
            << ", mtp=" << cfg.mtp_steps << ")\n";
  return 0;
}

}  // namespace ait::server
