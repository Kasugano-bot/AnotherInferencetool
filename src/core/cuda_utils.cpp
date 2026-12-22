#include "ait/tensor.h"

#include <cstring>
#include <sstream>

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ait {

const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::FP32: return "FP32";
    case DType::FP16: return "FP16";
    case DType::BF16: return "BF16";
    case DType::FP8_E4M3: return "FP8_E4M3";
    case DType::FP8_E5M2: return "FP8_E5M2";
    case DType::FP4_E2M1: return "FP4_E2M1";
    case DType::INT8: return "INT8";
    case DType::INT4_PACKED: return "INT4_PACKED";
    case DType::UINT32: return "UINT32";
    case DType::INT32: return "INT32";
    case DType::INT64: return "INT64";
    case DType::UINT8: return "UINT8";
  }
  return "UNKNOWN";
}

const char* quant_scheme_name(QuantScheme q) {
  switch (q) {
    case QuantScheme::None: return "none";
    case QuantScheme::MarlinW4A16_G128: return "marlin_w4a16_g128";
    case QuantScheme::MarlinW4A16_G64: return "marlin_w4a16_g64";
    case QuantScheme::W8A16_PerChannel: return "w8a16_per_channel";
    case QuantScheme::W8A16_G128: return "w8a16_g128";
    case QuantScheme::Fp8E4M3_Block: return "fp8_e4m3_block";
    case QuantScheme::Fp4E2M1_QatG16: return "fp4_e2m1_qat_g16";
  }
  return "none";
}

bool parse_dtype(const std::string& s, DType& out) {
  if (s == "FP32" || s == "F32" || s == "float32") { out = DType::FP32; return true; }
  if (s == "FP16" || s == "F16" || s == "float16") { out = DType::FP16; return true; }
  if (s == "BF16" || s == "bfloat16") { out = DType::BF16; return true; }
  if (s == "FP8_E4M3" || s == "F8_E4M3" || s == "float8_e4m3fn") { out = DType::FP8_E4M3; return true; }
  if (s == "FP8_E5M2" || s == "F8_E5M2" || s == "float8_e5m2") { out = DType::FP8_E5M2; return true; }
  if (s == "FP4_E2M1" || s == "fp4_e2m1") { out = DType::FP4_E2M1; return true; }
  if (s == "INT8" || s == "I8" || s == "int8") { out = DType::INT8; return true; }
  if (s == "INT4_PACKED" || s == "int4_packed") { out = DType::INT4_PACKED; return true; }
  if (s == "UINT32" || s == "U32" || s == "uint32") { out = DType::UINT32; return true; }
  if (s == "INT32" || s == "I32" || s == "int32") { out = DType::INT32; return true; }
  if (s == "INT64" || s == "I64" || s == "int64") { out = DType::INT64; return true; }
  if (s == "UINT8" || s == "U8" || s == "uint8") { out = DType::UINT8; return true; }
  return false;
}

bool parse_quant_scheme(const std::string& s, QuantScheme& out) {
  if (s == "none" || s.empty()) { out = QuantScheme::None; return true; }
  if (s == "marlin_w4a16_g128") { out = QuantScheme::MarlinW4A16_G128; return true; }
  if (s == "marlin_w4a16_g64") { out = QuantScheme::MarlinW4A16_G64; return true; }
  if (s == "w8a16_per_channel") { out = QuantScheme::W8A16_PerChannel; return true; }
  if (s == "w8a16_g128") { out = QuantScheme::W8A16_G128; return true; }
  if (s == "fp8_e4m3_block") { out = QuantScheme::Fp8E4M3_Block; return true; }
  if (s == "fp4_e2m1_qat_g16") { out = QuantScheme::Fp4E2M1_QatG16; return true; }
  return false;
}

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA

namespace {
Status cuda_err(cudaError_t err, const char* op) {
  if (err == cudaSuccess) return Status::ok();
  return Status::error(std::string(op) + " failed: " + cudaGetErrorString(err),
                       static_cast<int32_t>(err));
}
}  // namespace

CudaStream::~CudaStream() { destroy(); }
CudaStream::CudaStream(CudaStream&& other) noexcept
    : handle_(other.handle_), device_id_(other.device_id_) {
  other.handle_ = nullptr;
  other.device_id_ = -1;
}
CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
  if (this != &other) {
    destroy();
    handle_ = other.handle_;
    device_id_ = other.device_id_;
    other.handle_ = nullptr;
    other.device_id_ = -1;
  }
  return *this;
}

Status CudaStream::create(int device_id, bool high_priority) {
  destroy();
  auto st = cuda_err(cudaSetDevice(device_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = nullptr;
  if (high_priority) {
    int least_prio = 0, greatest_prio = 0;
    st = cuda_err(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio),
                  "cudaDeviceGetStreamPriorityRange");
    if (!st) return st;
    st = cuda_err(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_prio),
                  "cudaStreamCreateWithPriority");
  } else {
    st = cuda_err(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
  }
  if (!st) return st;
  handle_ = reinterpret_cast<void*>(stream);
  device_id_ = device_id;
  return Status::ok();
}

void CudaStream::destroy() {
  if (handle_) {
    cudaSetDevice(device_id_);
    cudaStreamDestroy(reinterpret_cast<cudaStream_t>(handle_));
    handle_ = nullptr;
    device_id_ = -1;
  }
}

Status CudaStream::synchronize() const {
  if (!handle_) return Status::ok();
  return cuda_err(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(handle_)),
                  "cudaStreamSynchronize");
}

CudaEvent::~CudaEvent() { destroy(); }
CudaEvent::CudaEvent(CudaEvent&& other) noexcept
    : handle_(other.handle_), device_id_(other.device_id_) {
  other.handle_ = nullptr;
  other.device_id_ = -1;
}
CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept {
  if (this != &other) {
    destroy();
    handle_ = other.handle_;
    device_id_ = other.device_id_;
    other.handle_ = nullptr;
    other.device_id_ = -1;
  }
  return *this;
}

Status CudaEvent::create(int device_id, bool enable_timing) {
  destroy();
  auto st = cuda_err(cudaSetDevice(device_id), "cudaSetDevice");
  if (!st) return st;
  unsigned int flags = enable_timing ? cudaEventDefault : cudaEventDisableTiming;
  cudaEvent_t ev = nullptr;
  st = cuda_err(cudaEventCreateWithFlags(&ev, flags), "cudaEventCreateWithFlags");
  if (!st) return st;
  handle_ = reinterpret_cast<void*>(ev);
  device_id_ = device_id;
  return Status::ok();
}

void CudaEvent::destroy() {
  if (handle_) {
    cudaSetDevice(device_id_);
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(handle_));
    handle_ = nullptr;
    device_id_ = -1;
  }
}

Status CudaEvent::record(const CudaStream& stream) {
  return record_raw(stream.native_handle());
}

Status CudaEvent::record_raw(void* raw_cuda_stream) {
  if (!handle_) return Status::error("CudaEvent not created");
  return cuda_err(cudaEventRecord(reinterpret_cast<cudaEvent_t>(handle_),
                                  reinterpret_cast<cudaStream_t>(raw_cuda_stream)),
                  "cudaEventRecord");
}

Status CudaEvent::synchronize() const {
  if (!handle_) return Status::ok();
  return cuda_err(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(handle_)),
                  "cudaEventSynchronize");
}

Status CudaEvent::wait_on(const CudaStream& stream) const {
  if (!handle_) return Status::error("CudaEvent not created");
  return cuda_err(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream.native_handle()),
                                      reinterpret_cast<cudaEvent_t>(handle_), 0),
                  "cudaStreamWaitEvent");
}

float CudaEvent::elapsed_ms(const CudaEvent& start, const CudaEvent& end) {
  if (!start.handle_ || !end.handle_) return 0.0f;
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, reinterpret_cast<cudaEvent_t>(start.handle_),
                       reinterpret_cast<cudaEvent_t>(end.handle_));
  return ms;
}

CudaGraph::~CudaGraph() { destroy(); }
CudaGraph::CudaGraph(CudaGraph&& other) noexcept
    : graph_(other.graph_), exec_(other.exec_), device_id_(other.device_id_) {
  other.graph_ = nullptr;
  other.exec_ = nullptr;
  other.device_id_ = -1;
}
CudaGraph& CudaGraph::operator=(CudaGraph&& other) noexcept {
  if (this != &other) {
    destroy();
    graph_ = other.graph_;
    exec_ = other.exec_;
    device_id_ = other.device_id_;
    other.graph_ = nullptr;
    other.exec_ = nullptr;
    other.device_id_ = -1;
  }
  return *this;
}

Status CudaGraph::begin_capture(const CudaStream& stream) {
  destroy();
  device_id_ = stream.device_id();
  return cuda_err(cudaStreamBeginCapture(reinterpret_cast<cudaStream_t>(stream.native_handle()),
                                         cudaStreamCaptureModeRelaxed),
                  "cudaStreamBeginCapture");
}

Status CudaGraph::end_capture(const CudaStream& stream) {
  cudaGraph_t g = nullptr;
  auto st = cuda_err(cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(stream.native_handle()), &g),
                     "cudaStreamEndCapture");
  if (!st) return st;
  cudaGraphExec_t exec = nullptr;
  st = cuda_err(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "cudaGraphInstantiate");
  if (!st) {
    cudaGraphDestroy(g);
    return st;
  }
  graph_ = reinterpret_cast<void*>(g);
  exec_ = reinterpret_cast<void*>(exec);
  return Status::ok();
}

Status CudaGraph::launch(const CudaStream& stream) const {
  if (!exec_) return Status::error("CudaGraph not instantiated");
  return cuda_err(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec_),
                                  reinterpret_cast<cudaStream_t>(stream.native_handle())),
                  "cudaGraphLaunch");
}

void CudaGraph::destroy() {
  if (exec_) {
    cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec_));
    exec_ = nullptr;
  }
  if (graph_) {
    cudaGraphDestroy(reinterpret_cast<cudaGraph_t>(graph_));
    graph_ = nullptr;
  }
  device_id_ = -1;
}

Status cuda_get_device_count(int& count) {
  return cuda_err(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
}

Status cuda_get_device_info(int device_id, CudaDeviceInfo& out) {
  cudaDeviceProp prop{};
  auto st = cuda_err(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");
  if (!st) return st;
  st = cuda_err(cudaSetDevice(device_id), "cudaSetDevice");
  if (!st) return st;
  size_t free_b = 0, total_b = 0;
  st = cuda_err(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  if (!st) return st;

  out.device_id = device_id;
  out.name = prop.name;
  char bus_id[32];
  std::snprintf(bus_id, sizeof(bus_id), "%04x:%02x:%02x.0",
                prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
  out.pci_bus_id = bus_id;
  out.sm_major = prop.major;
  out.sm_minor = prop.minor;
  out.total_vram_bytes = total_b;
  out.free_vram_bytes = free_b;
  out.multiprocessor_count = prop.multiProcessorCount;
  return Status::ok();
}

Status cuda_set_device(int device_id) {
  return cuda_err(cudaSetDevice(device_id), "cudaSetDevice");
}

Status cuda_can_access_peer(int src_dev, int dst_dev, bool& can_access) {
  int val = 0;
  auto st = cuda_err(cudaDeviceCanAccessPeer(&val, src_dev, dst_dev), "cudaDeviceCanAccessPeer");
  can_access = (val != 0);
  return st;
}

Status cuda_enable_peer_access(int src_dev, int dst_dev) {
  auto st = cuda_err(cudaSetDevice(src_dev), "cudaSetDevice");
  if (!st) return st;
  cudaError_t err = cudaDeviceEnablePeerAccess(dst_dev, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return Status::ok();
  }
  return cuda_err(err, "cudaDeviceEnablePeerAccess");
}

Status cuda_memcpy_async(void* dst, const void* src, size_t nbytes,
                         MemorySpace dst_space, MemorySpace src_space,
                         void* cuda_stream) {
  cudaMemcpyKind kind = cudaMemcpyDefault;
  const bool dst_dev = (dst_space == MemorySpace::Device);
  const bool src_dev = (src_space == MemorySpace::Device);
  if (dst_dev && src_dev) kind = cudaMemcpyDeviceToDevice;
  else if (dst_dev && !src_dev) kind = cudaMemcpyHostToDevice;
  else if (!dst_dev && src_dev) kind = cudaMemcpyDeviceToHost;
  else kind = cudaMemcpyHostToHost;
  return cuda_err(cudaMemcpyAsync(dst, src, nbytes, kind,
                                  reinterpret_cast<cudaStream_t>(cuda_stream)),
                  "cudaMemcpyAsync");
}

Status cuda_stream_synchronize(void* raw_cuda_stream) {
  return cuda_err(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(raw_cuda_stream)),
                  "cudaStreamSynchronize");
}

#else  // Host-only build (AIT_ENABLE_CUDA=OFF, e.g. macOS syntax & unit test verification)

CudaStream::~CudaStream() { destroy(); }
CudaStream::CudaStream(CudaStream&& other) noexcept
    : handle_(other.handle_), device_id_(other.device_id_) {
  other.handle_ = nullptr;
  other.device_id_ = -1;
}
CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
  if (this != &other) {
    destroy();
    handle_ = other.handle_;
    device_id_ = other.device_id_;
    other.handle_ = nullptr;
    other.device_id_ = -1;
  }
  return *this;
}
Status CudaStream::create(int device_id, bool) {
  handle_ = reinterpret_cast<void*>(static_cast<uintptr_t>(device_id + 1));
  device_id_ = device_id;
  return Status::ok();
}
void CudaStream::destroy() { handle_ = nullptr; device_id_ = -1; }
Status CudaStream::synchronize() const { return Status::ok(); }

CudaEvent::~CudaEvent() { destroy(); }
CudaEvent::CudaEvent(CudaEvent&& other) noexcept
    : handle_(other.handle_), device_id_(other.device_id_) {
  other.handle_ = nullptr;
  other.device_id_ = -1;
}
CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept {
  if (this != &other) {
    destroy();
    handle_ = other.handle_;
    device_id_ = other.device_id_;
    other.handle_ = nullptr;
    other.device_id_ = -1;
  }
  return *this;
}
Status CudaEvent::create(int device_id, bool) {
  handle_ = reinterpret_cast<void*>(static_cast<uintptr_t>(device_id + 1));
  device_id_ = device_id;
  return Status::ok();
}
void CudaEvent::destroy() { handle_ = nullptr; device_id_ = -1; }
Status CudaEvent::record(const CudaStream&) { return Status::ok(); }
Status CudaEvent::record_raw(void*) { return Status::ok(); }
Status CudaEvent::synchronize() const { return Status::ok(); }
Status CudaEvent::wait_on(const CudaStream&) const { return Status::ok(); }
float CudaEvent::elapsed_ms(const CudaEvent&, const CudaEvent&) { return 0.0f; }

CudaGraph::~CudaGraph() { destroy(); }
CudaGraph::CudaGraph(CudaGraph&& other) noexcept
    : graph_(other.graph_), exec_(other.exec_), device_id_(other.device_id_) {
  other.graph_ = nullptr;
  other.exec_ = nullptr;
  other.device_id_ = -1;
}
CudaGraph& CudaGraph::operator=(CudaGraph&& other) noexcept {
  if (this != &other) {
    destroy();
    graph_ = other.graph_;
    exec_ = other.exec_;
    device_id_ = other.device_id_;
    other.graph_ = nullptr;
    other.exec_ = nullptr;
    other.device_id_ = -1;
  }
  return *this;
}
Status CudaGraph::begin_capture(const CudaStream& stream) {
  device_id_ = stream.device_id();
  return Status::ok();
}
Status CudaGraph::end_capture(const CudaStream&) {
  exec_ = reinterpret_cast<void*>(1);
  return Status::ok();
}
Status CudaGraph::launch(const CudaStream&) const { return Status::ok(); }
void CudaGraph::destroy() { graph_ = nullptr; exec_ = nullptr; device_id_ = -1; }

Status cuda_get_device_count(int& count) { count = 0; return Status::ok(); }
Status cuda_get_device_info(int device_id, CudaDeviceInfo& out) {
  out.device_id = device_id;
  out.name = "HostStubDevice";
  return Status::ok();
}
Status cuda_set_device(int) { return Status::ok(); }
Status cuda_can_access_peer(int, int, bool& can_access) { can_access = false; return Status::ok(); }
Status cuda_enable_peer_access(int, int) { return Status::ok(); }
Status cuda_memcpy_async(void* dst, const void* src, size_t nbytes,
                         MemorySpace, MemorySpace, void*) {
  if (nbytes > 0) std::memcpy(dst, src, nbytes);
  return Status::ok();
}
Status cuda_stream_synchronize(void*) { return Status::ok(); }

#endif

}  // namespace ait
