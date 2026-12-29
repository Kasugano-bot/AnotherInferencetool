#include "ait/host.h"
#include "telemetry_ext.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/statvfs.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ait::host {

namespace {

using nvmlReturn_t = int;
using nvmlDevice_t = void*;
constexpr nvmlReturn_t kNvmlSuccess = 0;
constexpr int kNvmlTempGpu = 0;
constexpr int kNvmlClockSm = 1;
constexpr int kNvmlClockMem = 2;
constexpr int kNvmlPcieUtilTxBytes = 0;
constexpr int kNvmlPcieUtilRxBytes = 1;

struct NvmlUtilization {
  unsigned int gpu;
  unsigned int memory;
};

struct NvmlMemory {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};

struct NvmlPciInfo {
  char busIdLegacy[16];
  unsigned int domain;
  unsigned int bus;
  unsigned int device;
  unsigned int pciDeviceId;
  unsigned int pciSubSystemId;
  char busId[32];
};

struct NvmlApi {
  void* lib = nullptr;
  bool initialized = false;

  nvmlReturn_t (*init_v2)() = nullptr;
  nvmlReturn_t (*shutdown)() = nullptr;
  nvmlReturn_t (*device_get_count)(unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_handle)(unsigned int, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*device_get_name)(nvmlDevice_t, char*, unsigned int) = nullptr;
  nvmlReturn_t (*device_get_pci_info)(nvmlDevice_t, NvmlPciInfo*) = nullptr;
  nvmlReturn_t (*device_get_util)(nvmlDevice_t, NvmlUtilization*) = nullptr;
  nvmlReturn_t (*device_get_mem)(nvmlDevice_t, NvmlMemory*) = nullptr;
  nvmlReturn_t (*device_get_temp)(nvmlDevice_t, int, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_power)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_power_limit)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_fan)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_clock)(nvmlDevice_t, int, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_pstate)(nvmlDevice_t, int*) = nullptr;
  nvmlReturn_t (*device_get_pcie_gen)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_pcie_max_gen)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_pcie_width)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_pcie_tp)(nvmlDevice_t, int, unsigned int*) = nullptr;
  nvmlReturn_t (*device_get_throttle)(nvmlDevice_t, unsigned long long*) = nullptr;

  bool load() {
    const char* candidates[] = {"libnvidia-ml.so.1",
                                "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
                                "libnvidia-ml.so"};
    for (const char* name : candidates) {
      lib = ::dlopen(name, RTLD_LAZY);
      if (lib) break;
    }
    if (!lib) return false;

    auto sym = [this](const char* n) -> void* { return ::dlsym(lib, n); };
    init_v2 = reinterpret_cast<decltype(init_v2)>(sym("nvmlInit_v2"));
    if (!init_v2) init_v2 = reinterpret_cast<decltype(init_v2)>(sym("nvmlInit"));
    shutdown = reinterpret_cast<decltype(shutdown)>(sym("nvmlShutdown"));
    device_get_count = reinterpret_cast<decltype(device_get_count)>(sym("nvmlDeviceGetCount_v2"));
    device_get_handle =
        reinterpret_cast<decltype(device_get_handle)>(sym("nvmlDeviceGetHandleByIndex_v2"));
    device_get_name = reinterpret_cast<decltype(device_get_name)>(sym("nvmlDeviceGetName"));
    device_get_pci_info =
        reinterpret_cast<decltype(device_get_pci_info)>(sym("nvmlDeviceGetPciInfo_v3"));
    if (!device_get_pci_info) {
      device_get_pci_info =
          reinterpret_cast<decltype(device_get_pci_info)>(sym("nvmlDeviceGetPciInfo_v2"));
    }
    device_get_util =
        reinterpret_cast<decltype(device_get_util)>(sym("nvmlDeviceGetUtilizationRates"));
    device_get_mem = reinterpret_cast<decltype(device_get_mem)>(sym("nvmlDeviceGetMemoryInfo"));
    device_get_temp = reinterpret_cast<decltype(device_get_temp)>(sym("nvmlDeviceGetTemperature"));
    device_get_power = reinterpret_cast<decltype(device_get_power)>(sym("nvmlDeviceGetPowerUsage"));
    device_get_power_limit = reinterpret_cast<decltype(device_get_power_limit)>(
        sym("nvmlDeviceGetEnforcedPowerLimit"));
    device_get_fan = reinterpret_cast<decltype(device_get_fan)>(sym("nvmlDeviceGetFanSpeed"));
    device_get_clock = reinterpret_cast<decltype(device_get_clock)>(sym("nvmlDeviceGetClockInfo"));
    device_get_pstate =
        reinterpret_cast<decltype(device_get_pstate)>(sym("nvmlDeviceGetPerformanceState"));
    device_get_pcie_gen = reinterpret_cast<decltype(device_get_pcie_gen)>(
        sym("nvmlDeviceGetCurrPcieLinkGeneration"));
    device_get_pcie_max_gen = reinterpret_cast<decltype(device_get_pcie_max_gen)>(
        sym("nvmlDeviceGetMaxPcieLinkGeneration"));
    device_get_pcie_width = reinterpret_cast<decltype(device_get_pcie_width)>(
        sym("nvmlDeviceGetCurrPcieLinkWidth"));
    device_get_pcie_tp =
        reinterpret_cast<decltype(device_get_pcie_tp)>(sym("nvmlDeviceGetPcieThroughput"));
    device_get_throttle = reinterpret_cast<decltype(device_get_throttle)>(
        sym("nvmlDeviceGetCurrentClocksThrottleReasons"));

    if (!init_v2 || !device_get_handle) {
      unload();
      return false;
    }
    if (init_v2() != kNvmlSuccess) {
      unload();
      return false;
    }
    initialized = true;
    return true;
  }

  void unload() {
    if (initialized && shutdown) shutdown();
    initialized = false;
    if (lib) {
      ::dlclose(lib);
      lib = nullptr;
    }
  }
};

std::vector<std::string> decode_throttle_reasons(uint64_t mask) {
  std::vector<std::string> flags;
  if (mask & 0x0000000000000001ULL) flags.emplace_back("gpu_idle");
  if (mask & 0x0000000000000002ULL) flags.emplace_back("app_clocks");
  if (mask & 0x0000000000000004ULL) flags.emplace_back("sw_power_cap");
  if (mask & 0x0000000000000008ULL) flags.emplace_back("hw_slowdown");
  if (mask & 0x0000000000000010ULL) flags.emplace_back("sync_boost");
  if (mask & 0x0000000000000020ULL) flags.emplace_back("sw_thermal");
  if (mask & 0x0000000000000040ULL) flags.emplace_back("hw_thermal");
  if (mask & 0x0000000000000080ULL) flags.emplace_back("hw_power_brake");
  return flags;
}

struct CpuTimes {
  uint64_t busy = 0;
  uint64_t total = 0;
};

struct DiskTimes {
  uint64_t read_sectors = 0;
  uint64_t write_sectors = 0;
  uint64_t read_ios = 0;
  uint64_t write_ios = 0;
  std::chrono::steady_clock::time_point ts;
  bool valid = false;
};

bool read_first_line(const std::string& path, std::string& out) {
  std::ifstream ifs(path);
  if (!ifs) return false;
  if (!std::getline(ifs, out)) return false;
  while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == ' ')) {
    out.pop_back();
  }
  return true;
}

double read_hwmon_temp_by_name(const std::string& target_name) {
  std::error_code ec;
  const std::string base = "/sys/class/hwmon";
  if (!std::filesystem::exists(base, ec)) return 0.0;
  for (const auto& entry : std::filesystem::directory_iterator(base, ec)) {
    std::string name;
    if (!read_first_line((entry.path() / "name").string(), name)) continue;
    if (name != target_name) continue;
    std::string val;
    if (read_first_line((entry.path() / "temp1_input").string(), val)) {
      return std::stod(val) / 1000.0;
    }
  }
  return 0.0;
}

struct TelemetryState {
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  std::chrono::steady_clock::time_point start_time;

  mutable std::mutex mu;
  TelemetrySnapshot snap;

  NvmlApi nvml;
  std::array<nvmlDevice_t, 2> nvml_devs = {nullptr, nullptr};
  std::array<double, 2> usable_vram_mb = {11930.0, 11930.0};

  CpuTimes prev_total_cpu;
  std::vector<CpuTimes> prev_threads_cpu;
  bool has_prev_cpu = false;
  DiskTimes prev_disk;
  std::string nvme_dev_name = "nvme0n1";

  std::atomic<bool> stop_flag{false};
  std::thread poll_thread;
};

std::mutex g_collector_registry_mu;
std::unordered_map<const TelemetryCollector*, TelemetryState*> g_collector_registry;

}  // namespace

struct TelemetryCollector::Impl : TelemetryState {

  void init_hardware() {
    start_time = std::chrono::steady_clock::now();

    for (int i = 0; i < 2; ++i) {
      CudaDeviceInfo info;
      if (cuda_get_device_info(rt_cfg.gpu_ids[static_cast<size_t>(i)], info).is_ok() &&
          info.total_vram_bytes > 0) {
        usable_vram_mb[static_cast<size_t>(i)] =
            static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0);
        snap.gpus[static_cast<size_t>(i)].name = info.name;
        snap.gpus[static_cast<size_t>(i)].pci_bus_id = info.pci_bus_id;
        snap.gpus[static_cast<size_t>(i)].vram_usable_mb = usable_vram_mb[static_cast<size_t>(i)];
      }
    }

    if (nvml.load()) {
      unsigned int count = 0;
      if (nvml.device_get_count && nvml.device_get_count(&count) == kNvmlSuccess) {
        for (int i = 0; i < 2; ++i) {
          const unsigned int idx = static_cast<unsigned int>(rt_cfg.gpu_ids[static_cast<size_t>(i)]);
          if (idx < count &&
              nvml.device_get_handle(idx, &nvml_devs[static_cast<size_t>(i)]) == kNvmlSuccess) {
            char name_buf[96] = {0};
            if (nvml.device_get_name &&
                nvml.device_get_name(nvml_devs[static_cast<size_t>(i)], name_buf, sizeof(name_buf)) ==
                    kNvmlSuccess) {
              snap.gpus[static_cast<size_t>(i)].name = name_buf;
            }
            NvmlPciInfo pci{};
            if (nvml.device_get_pci_info &&
                nvml.device_get_pci_info(nvml_devs[static_cast<size_t>(i)], &pci) == kNvmlSuccess) {
              snap.gpus[static_cast<size_t>(i)].pci_bus_id = pci.busId;
            }
          }
        }
      }
    }
  }

  void poll_nvml(TelemetrySnapshot& s) {
    if (!nvml.initialized) return;
    for (int i = 0; i < 2; ++i) {
      nvmlDevice_t dev = nvml_devs[static_cast<size_t>(i)];
      if (!dev) continue;
      auto& g = s.gpus[static_cast<size_t>(i)];
      g.vram_usable_mb = usable_vram_mb[static_cast<size_t>(i)];

      NvmlUtilization util{};
      if (nvml.device_get_util && nvml.device_get_util(dev, &util) == kNvmlSuccess) {
        g.gpu_util_pct = static_cast<double>(util.gpu);
        g.mem_util_pct = static_cast<double>(util.memory);
      }
      NvmlMemory mem{};
      if (nvml.device_get_mem && nvml.device_get_mem(dev, &mem) == kNvmlSuccess) {
        g.vram_used_mb = static_cast<double>(mem.used) / (1024.0 * 1024.0);
        g.vram_total_mb = static_cast<double>(mem.total) / (1024.0 * 1024.0);
      }
      unsigned int val = 0;
      if (nvml.device_get_temp && nvml.device_get_temp(dev, kNvmlTempGpu, &val) == kNvmlSuccess) {
        g.temp_c = static_cast<double>(val);
      }
      if (nvml.device_get_fan && nvml.device_get_fan(dev, &val) == kNvmlSuccess) {
        g.fan_pct = static_cast<double>(val);
      }
      if (nvml.device_get_power && nvml.device_get_power(dev, &val) == kNvmlSuccess) {
        g.power_w = static_cast<double>(val) / 1000.0;
      }
      if (nvml.device_get_power_limit && nvml.device_get_power_limit(dev, &val) == kNvmlSuccess) {
        g.power_limit_w = static_cast<double>(val) / 1000.0;
      }
      if (nvml.device_get_clock && nvml.device_get_clock(dev, kNvmlClockSm, &val) == kNvmlSuccess) {
        g.sm_clock_mhz = val;
      }
      if (nvml.device_get_clock && nvml.device_get_clock(dev, kNvmlClockMem, &val) == kNvmlSuccess) {
        g.mem_clock_mhz = val;
      }
      if (nvml.device_get_pcie_tp &&
          nvml.device_get_pcie_tp(dev, kNvmlPcieUtilTxBytes, &val) == kNvmlSuccess) {
        g.pcie_tx_mbps = static_cast<double>(val) / 1024.0;
      }
      if (nvml.device_get_pcie_tp &&
          nvml.device_get_pcie_tp(dev, kNvmlPcieUtilRxBytes, &val) == kNvmlSuccess) {
        g.pcie_rx_mbps = static_cast<double>(val) / 1024.0;
      }
      int pstate = 0;
      if (nvml.device_get_pstate && nvml.device_get_pstate(dev, &pstate) == kNvmlSuccess) {
        g.pstate = "P" + std::to_string(pstate);
      }
      if (nvml.device_get_pcie_gen && nvml.device_get_pcie_gen(dev, &val) == kNvmlSuccess) {
        g.pcie_gen = val;
      }
      if (nvml.device_get_pcie_max_gen && nvml.device_get_pcie_max_gen(dev, &val) == kNvmlSuccess) {
        g.pcie_max_gen = val;
      }
      if (nvml.device_get_pcie_width && nvml.device_get_pcie_width(dev, &val) == kNvmlSuccess) {
        g.pcie_width = val;
      }
      unsigned long long throttle = 0;
      if (nvml.device_get_throttle && nvml.device_get_throttle(dev, &throttle) == kNvmlSuccess) {
        g.throttle_reasons = decode_throttle_reasons(static_cast<uint64_t>(throttle));
      }
    }
  }

  void poll_linux_host(TelemetrySnapshot& s) {
    // 1. /proc/stat -> aggregate CPU % and all 16 logical threads %
    {
      std::ifstream ifs("/proc/stat");
      if (ifs) {
        std::string line;
        CpuTimes cur_total{};
        std::vector<CpuTimes> cur_threads;
        while (std::getline(ifs, line)) {
          if (line.rfind("cpu", 0) != 0) break;
          std::istringstream iss(line);
          std::string label;
          uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0,
                   steal = 0;
          iss >> label >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal;
          CpuTimes ct;
          ct.busy = user + nice + sys + irq + softirq + steal;
          ct.total = ct.busy + idle + iowait;
          if (label == "cpu") {
            cur_total = ct;
          } else {
            cur_threads.push_back(ct);
          }
        }
        if (has_prev_cpu) {
          const uint64_t dt = cur_total.total - prev_total_cpu.total;
          const uint64_t db = cur_total.busy - prev_total_cpu.busy;
          s.host.cpu_util_pct = (dt > 0) ? (100.0 * static_cast<double>(db) / static_cast<double>(dt))
                                         : 0.0;
          s.host.cpu_threads_util_pct.resize(cur_threads.size(), 0.0);
          for (size_t i = 0; i < cur_threads.size() && i < prev_threads_cpu.size(); ++i) {
            const uint64_t tdt = cur_threads[i].total - prev_threads_cpu[i].total;
            const uint64_t tdb = cur_threads[i].busy - prev_threads_cpu[i].busy;
            s.host.cpu_threads_util_pct[i] =
                (tdt > 0) ? (100.0 * static_cast<double>(tdb) / static_cast<double>(tdt)) : 0.0;
          }
        } else {
          s.host.cpu_threads_util_pct.assign(cur_threads.size(), 0.0);
        }
        prev_total_cpu = cur_total;
        prev_threads_cpu = std::move(cur_threads);
        has_prev_cpu = true;
      }
    }

    // 2. cpufreq MHz & CPB boost flag
    {
      double sum_khz = 0.0;
      int cnt = 0;
      const int n_threads = std::max<int>(1, static_cast<int>(s.host.cpu_threads_util_pct.size()));
      for (int c = 0; c < n_threads; ++c) {
        std::string val;
        if (read_first_line("/sys/devices/system/cpu/cpu" + std::to_string(c) +
                                "/cpufreq/scaling_cur_freq",
                            val)) {
          sum_khz += std::stod(val);
          ++cnt;
        }
      }
      if (cnt > 0) s.host.cpu_clock_mhz = (sum_khz / cnt) / 1000.0;
      std::string boost_s;
      if (read_first_line("/sys/devices/system/cpu/cpufreq/boost", boost_s)) {
        s.host.cpu_boost_enabled = (boost_s == "1");
      }
    }

    // 3. /proc/loadavg
    {
      std::ifstream ifs("/proc/loadavg");
      if (ifs) {
        ifs >> s.host.load_avg[0] >> s.host.load_avg[1] >> s.host.load_avg[2];
      }
    }

    // 4. hwmon temperatures (k10temp & nvme)
    s.host.cpu_temp_c = read_hwmon_temp_by_name("k10temp");
    if (s.host.cpu_temp_c <= 0.0) s.host.cpu_temp_c = read_hwmon_temp_by_name("coretemp");
    s.host.nvme_temp_c = read_hwmon_temp_by_name("nvme");

    // 5. /proc/meminfo (RAM + Swap)
    {
      std::ifstream ifs("/proc/meminfo");
      if (ifs) {
        double mem_total_kb = 0, mem_avail_kb = 0, swap_total_kb = 0, swap_free_kb = 0;
        std::string key;
        double val_kb = 0;
        std::string unit;
        while (ifs >> key >> val_kb) {
          std::getline(ifs, unit);
          if (key == "MemTotal:") mem_total_kb = val_kb;
          else if (key == "MemAvailable:") mem_avail_kb = val_kb;
          else if (key == "SwapTotal:") swap_total_kb = val_kb;
          else if (key == "SwapFree:") swap_free_kb = val_kb;
        }
        if (mem_total_kb > 0) {
          s.host.ram_total_mb = mem_total_kb / 1024.0;
          s.host.ram_used_mb = std::max(0.0, (mem_total_kb - mem_avail_kb) / 1024.0);
        }
        s.host.swap_total_mb = swap_total_kb / 1024.0;
        s.host.swap_used_mb = std::max(0.0, (swap_total_kb - swap_free_kb) / 1024.0);
      }
    }

    // 6. /proc/diskstats (NVMe live Read/Write MB/s & IOPS)
    {
      std::ifstream ifs("/proc/diskstats");
      if (ifs) {
        std::string line;
        while (std::getline(ifs, line)) {
          std::istringstream iss(line);
          int major = 0, minor = 0;
          std::string dev;
          uint64_t r_ios = 0, r_merges = 0, r_sec = 0, r_ms = 0;
          uint64_t w_ios = 0, w_merges = 0, w_sec = 0, w_ms = 0;
          iss >> major >> minor >> dev >> r_ios >> r_merges >> r_sec >> r_ms >> w_ios >> w_merges >>
              w_sec >> w_ms;
          if (dev == nvme_dev_name) {
            const auto now = std::chrono::steady_clock::now();
            if (prev_disk.valid) {
              const double dt = std::chrono::duration<double>(now - prev_disk.ts).count();
              if (dt > 0.01) {
                const double r_bytes = static_cast<double>(r_sec - prev_disk.read_sectors) * 512.0;
                const double w_bytes = static_cast<double>(w_sec - prev_disk.write_sectors) * 512.0;
                const double ios =
                    static_cast<double>((r_ios - prev_disk.read_ios) + (w_ios - prev_disk.write_ios));
                s.host.nvme_read_mbps = (r_bytes / (1024.0 * 1024.0)) / dt;
                s.host.nvme_write_mbps = (w_bytes / (1024.0 * 1024.0)) / dt;
                s.host.nvme_iops = ios / dt;
              }
            }
            prev_disk.read_sectors = r_sec;
            prev_disk.write_sectors = w_sec;
            prev_disk.read_ios = r_ios;
            prev_disk.write_ios = w_ios;
            prev_disk.ts = now;
            prev_disk.valid = true;
            break;
          }
        }
      }
    }

    // 7. statvfs (NVMe disk capacity used/total GB)
    {
      const char* check_path =
          (!rt_cfg.radix_nvme_dir.empty() && std::filesystem::exists(rt_cfg.radix_nvme_dir))
              ? rt_cfg.radix_nvme_dir.c_str()
              : "/";
      struct statvfs sv{};
      if (::statvfs(check_path, &sv) == 0 && sv.f_blocks > 0) {
        const double total_b = static_cast<double>(sv.f_blocks) * static_cast<double>(sv.f_frsize);
        const double avail_b = static_cast<double>(sv.f_bavail) * static_cast<double>(sv.f_frsize);
        const double used_b = std::max(0.0, total_b - avail_b);
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        s.host.nvme_total_gb = total_b / kGiB;
        s.host.nvme_used_gb = used_b / kGiB;
      }
    }
  }

  void poll_once() {
    TelemetrySnapshot local_snap;
    {
      std::lock_guard<std::mutex> lock(mu);
      local_snap = snap;
    }

    const auto now_sys = std::chrono::system_clock::now();
    local_snap.timestamp_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now_sys.time_since_epoch()).count();
    local_snap.engine.uptime_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();

    poll_nvml(local_snap);
    poll_linux_host(local_snap);

    {
      std::lock_guard<std::mutex> lock(mu);
      snap.timestamp_ms = local_snap.timestamp_ms;
      snap.engine.uptime_sec = local_snap.engine.uptime_sec;
      for (size_t i = 0; i < 2; ++i) {
        const auto saved_bd = snap.gpus[i].vram_breakdown;
        snap.gpus[i] = local_snap.gpus[i];
        snap.gpus[i].vram_breakdown = saved_bd;
      }
      const auto saved_ram_bd = snap.host.ram_breakdown;
      const double saved_pinned = snap.host.pinned_ram_mb;
      const double saved_l2_used = snap.host.radix_l2_used_gb;
      const double saved_l2_max = snap.host.radix_l2_max_gb;
      const double saved_io_hit = snap.host.io_uring_hit_rate;
      snap.host = local_snap.host;
      snap.host.ram_breakdown = saved_ram_bd;
      snap.host.pinned_ram_mb = saved_pinned;
      snap.host.radix_l2_used_gb = saved_l2_used;
      snap.host.radix_l2_max_gb = saved_l2_max;
      snap.host.io_uring_hit_rate = saved_io_hit;
    }
  }
};

TelemetryCollector::TelemetryCollector() = default;
TelemetryCollector::~TelemetryCollector() { stop(); }

Status TelemetryCollector::start(const ModelConfig& model_cfg, const RuntimeConfig& rt_cfg) {
  stop();
  impl_ = std::make_unique<Impl>();
  impl_->model_cfg = model_cfg;
  impl_->rt_cfg = rt_cfg;

  impl_->snap.engine.model_id = model_cfg.hf_repo_id;
  impl_->snap.engine.profile = profile_name(rt_cfg.profile);
  impl_->snap.engine.kv_mode = kv_mode_name(rt_cfg.kv_mode);
  impl_->snap.engine.engram_mode = engram_mode_name(rt_cfg.engram_mode);
  impl_->snap.engine.mtp_steps = rt_cfg.mtp_steps;
  impl_->snap.engine.max_context = rt_cfg.max_context;
  impl_->snap.engine.max_batch_size = rt_cfg.max_batch_size;
  impl_->snap.engine.active_batch_size = 0;
  impl_->snap.engine.p2p_enabled = rt_cfg.enable_p2p;
  impl_->snap.engine.transport = rt_cfg.enable_p2p ? "p2p" : "pinned_wc";
  impl_->snap.engine.optimizations.frspec_available = (rt_cfg.draft_vocab_size > 0);
  impl_->snap.engine.optimizations.frspec_enabled = (rt_cfg.draft_vocab_size > 0);
  impl_->snap.engine.optimizations.draft_vocab_size = rt_cfg.draft_vocab_size;
  impl_->snap.engine.optimizations.suffix_spec = rt_cfg.enable_suffix_spec;
  impl_->snap.engine.optimizations.suffix_burst = rt_cfg.enable_suffix_burst;
  impl_->snap.engine.optimizations.int8_prefill = get_int8_prefill_policy().enabled;
  impl_->snap.engine.optimizations.deltanet_fast_scan = (get_deltanet_fast_scan_mode() > 0);
  impl_->snap.gpus[0].id = rt_cfg.gpu_ids[0];
  impl_->snap.gpus[1].id = rt_cfg.gpu_ids[1];
  impl_->snap.host.radix_l2_max_gb =
      static_cast<double>(rt_cfg.radix_nvme_max_bytes) / (1024.0 * 1024.0 * 1024.0);
  impl_->snap.host.io_uring_hit_rate = 1.0;

  impl_->init_hardware();
  impl_->poll_once();

  {
    std::lock_guard<std::mutex> lock(g_collector_registry_mu);
    g_collector_registry[this] = impl_.get();
  }

  const uint32_t interval_ms = std::clamp<uint32_t>(rt_cfg.telemetry_interval_ms, 50, 5000);
  impl_->stop_flag.store(false);
  impl_->poll_thread = std::thread([impl = impl_.get(), interval_ms]() {
    while (!impl->stop_flag.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
      if (impl->stop_flag.load()) break;
      impl->poll_once();
    }
  });
  return Status::ok();
}

void TelemetryCollector::stop() {
  if (!impl_) return;
  {
    std::lock_guard<std::mutex> lock(g_collector_registry_mu);
    g_collector_registry.erase(this);
  }
  impl_->stop_flag.store(true);
  if (impl_->poll_thread.joinable()) impl_->poll_thread.join();
  impl_->nvml.unload();
  impl_.reset();
}

void TelemetryCollector::update_engine_state(const EngineTelemetry& engine) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  const double uptime = impl_->snap.engine.uptime_sec;
  const uint64_t total_reqs = std::max(impl_->snap.engine.total_requests, engine.total_requests);
  impl_->snap.engine = engine;
  impl_->snap.engine.uptime_sec = uptime;
  impl_->snap.engine.total_requests = total_reqs;
}

void TelemetryCollector::update_engine_optimizations(const EngineOptimizations& opt) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.engine.optimizations = opt;
}

void TelemetryCollector::update_vram_breakdown(int gpu_id, const GpuVramBreakdown& breakdown) {
  if (!impl_ || gpu_id < 0 || gpu_id > 1) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.gpus[static_cast<size_t>(gpu_id)].vram_breakdown = breakdown;
}

void TelemetryCollector::update_ram_breakdown(const HostRamBreakdown& breakdown) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.host.ram_breakdown = breakdown;
  impl_->snap.host.pinned_ram_mb = breakdown.engram_mb + breakdown.embed_mb + breakdown.vit_mb +
                                   breakdown.cold_kv_mb + breakdown.radix_l1_mb;
  if (breakdown.radix_l2_used_gb >= 0.0) {
    impl_->snap.host.radix_l2_used_gb = breakdown.radix_l2_used_gb;
  }
}

void TelemetryCollector::update_inference_metrics(const InferenceTelemetry& inf) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.inference = inf;
  if (inf.raw_tps_no_mtp > 0.0 && inf.decode_tps > 0.0) {
    impl_->snap.inference.mtp_speedup = inf.decode_tps / inf.raw_tps_no_mtp;
  } else if (inf.mtp_avg_accepted_tokens > 1.0) {
    impl_->snap.inference.mtp_speedup = inf.mtp_avg_accepted_tokens;
  } else {
    impl_->snap.inference.mtp_speedup = 1.0;
  }
}

void TelemetryCollector::update_tier_metrics(const TierTelemetry& tiers) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.tiers = tiers;
}

TelemetrySnapshot TelemetryCollector::snapshot() const {
  if (!impl_) return TelemetrySnapshot{};
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->snap;
}

void telemetry_record_request(TelemetryCollector& collector) {
  TelemetryState* st = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_collector_registry_mu);
    auto it = g_collector_registry.find(&collector);
    if (it != g_collector_registry.end()) st = it->second;
  }
  if (!st) return;
  std::lock_guard<std::mutex> lock(st->mu);
  st->snap.engine.total_requests += 1;
}

void telemetry_update_io_uring_hit_rate(TelemetryCollector& collector, double hit_rate) {
  TelemetryState* st = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_collector_registry_mu);
    auto it = g_collector_registry.find(&collector);
    if (it != g_collector_registry.end()) st = it->second;
  }
  if (!st) return;
  std::lock_guard<std::mutex> lock(st->mu);
  st->snap.host.io_uring_hit_rate = hit_rate;
}

JsonValue telemetry_snapshot_enriched_json(const TelemetryCollector& collector) {
  return telemetry_to_json(collector.snapshot());
}

}  // namespace ait::host
