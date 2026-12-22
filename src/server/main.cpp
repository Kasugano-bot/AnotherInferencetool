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

  ait::host::TelemetryCollector telemetry;
  telemetry.start(model_cfg, cfg);

  ait::runtime::ModelRunner runner;
  auto st = runner.init(cfg, &telemetry);
  if (!st) {
    std::cerr << "ModelRunner init failed: " << st.message << "\n";
    return 1;
  }

  int rc = ait::server::run_http_server(cfg, runner, telemetry);
  runner.shutdown();
  telemetry.stop();
  return rc;
}
