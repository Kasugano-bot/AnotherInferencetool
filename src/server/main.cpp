#include <iostream>
#include <string>

#include "ait/config.h"
#include "ait/host.h"
#include "ait/runtime.h"

namespace ait::server {
int run_http_server(const RuntimeConfig& cfg,
                    runtime::ModelRunner& runner,
                    host::TelemetryCollector& telemetry);
}  // namespace ait::server

int main(int argc, char** argv) {
  ait::RuntimeConfig cfg;
  std::string err;
  if (!ait::parse_cli_args(argc, argv, cfg, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }

  ait::ModelConfig model_cfg;
  model_cfg.ensure_default_layer_types();
  const auto budget = ait::estimate_vram_budget(model_cfg, cfg);
  std::cout << "[ait-server] Estimated per-GPU VRAM: " << budget.total_per_gpu_gib
            << " GiB / " << ait::VramBudgetEstimate::kUsableVramCapGiB
            << " GiB usable (headroom: " << budget.headroom_usable_gib << " GiB)\n";
  if (budget.exceeds_usable_vram) {
    std::cerr << "Error: Configuration exceeds RTX 3060 usable VRAM ("
              << ait::VramBudgetEstimate::kUsableVramCapGiB
              << " GiB). Use --kv-mode fp8-tiered or fp4-vram.\n";
    return 1;
  }

  ait::host::TelemetryCollector telemetry;
  auto tst = telemetry.start(model_cfg, cfg);
  if (!tst) {
    std::cerr << "TelemetryCollector start warning: " << tst.message << "\n";
  }

  ait::runtime::ModelRunner runner;
  auto st = runner.init(cfg, &telemetry);
  if (!st) {
    std::cerr << "ModelRunner init failed: " << st.message << "\n";
    telemetry.stop();
    return 1;
  }

  int rc = ait::server::run_http_server(cfg, runner, telemetry);
  runner.shutdown();
  telemetry.stop();
  return rc;
}
