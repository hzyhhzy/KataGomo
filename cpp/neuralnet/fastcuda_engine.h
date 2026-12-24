#ifndef NEURALNET_FASTCUDA_ENGINE_H_
#define NEURALNET_FASTCUDA_ENGINE_H_

#include "fastcuda_tuning.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

namespace fc {

enum class FastCudaMode {
  AUTO = -1,                // Prefer the packed trunk for compatible B24/B36 models.
  MXFP8 = 0,                // Zero-calib all-MXFP8 + FP16 MegaAttn-V3
  PERF_DN_NVFP4 = 1,        // 36L DOWN GPTQ-NVFP4 + MXFP8 + FP16 MegaAttn-V3 (C384)
  PERF_HYB16_NVFP4 = 2,     // Mid-16L Fused Dual-FFN NVFP4 + 36L DOWN NVFP4 + FP16 MegaAttn-V3 (C384)
  PERF_HYB20_NVFP4 = 3,     // Mid-20L Fused Dual-FFN NVFP4 + 36L DOWN NVFP4 + FP16 MegaAttn-V3 (C384)
  HYB_FFN_NVFP4 = 4,        // All-L Fused Dual-FFN NVFP4 + DOWN NVFP4 + FP16 MegaAttn-V3 (C384)
  HYB_FFN_NVFP4_FP8A = 5,   // All-L Fused Dual-FFN NVFP4 + DOWN NVFP4 + FP8 MegaAttn-V3 (C384)
  INT8 = 6,                 // Zero-calib all-Fused INT8 + FP16 MegaAttn-V3 (PERFECT <=0.005 on C256 & C384)
  PERF_INT8_MX8 = 7,        // Zero-calib Fused INT8 (QKV + Dual-FFN) + MXFP8 (OUT + DN) + FP16 Attn (unified PERFECT default!)
  PERF_INT8_MX8_FP8A = 8,   // Same as PERF_INT8_MX8 + FP8 MegaAttn-V3
  MXFP8_FP8A = 9,           // Zero-calib all-MXFP8 + FP8 MegaAttn-V3
  PERF_INT8_DN4 = 10,       // Zero-calib Fused INT8 (QKV + Dual-FFN->NVFP4) + MXFP8/INT8 OUT + RTN NVFP4 DOWN + FP16 Attn
  PERF_INT8_NV4 = 11,       // Zero-calib Fused INT8 QKV + Hybrid OUT + RTN NVFP4 Dual-FFN V2 + RTN NVFP4/MXFP8 DOWN + FP16 Attn
  PERF_NV4_ALL = 12,        // Zero-calib RHT16 NVFP4 QKV (edge INT8) + Hybrid OUT + RTN NVFP4 Dual-FFN V2 + RTN NVFP4 DOWN + FP16 Attn
  B36 = 13,                 // Resolved AUTO path for clipped B36, 15x15 only.
  B24 = 14,                 // Resolved AUTO path for unclipped B24, 15x15 or 19x19.
};

const char* modeToString(FastCudaMode mode);
FastCudaMode parseModeString(const std::string& s, bool& ok);

struct QuantSidecarLayer {
  float g_ug = 0.0f;
  float g_dn = 0.0f;
  std::vector<uint8_t> w_ug;
  std::vector<uint8_t> s_ug;
  std::vector<uint8_t> w_dn;
  std::vector<uint8_t> s_dn;
};

struct QuantSidecarData {
  bool loaded = false;
  std::string path;
  uint32_t numLayers = 0;
  uint32_t trunkChannels = 0;
  uint32_t ffnChannels = 0;
  std::vector<QuantSidecarLayer> layers;
};

bool loadQuantSidecar(const std::string& path, QuantSidecarData& out, std::string& errMsg);

struct HostLayerDesc {
  std::vector<float> norm1Gamma; // [C]
  float norm1Eps = 1e-6f;
  bool useQKNorm = true;
  std::vector<float> qGamma;     // [32] if useQKNorm
  float qEps = 1e-6f;
  std::vector<float> kGamma;     // [32] if useQKNorm
  float kEps = 1e-6f;
  std::vector<float> norm2Gamma; // [C]
  float norm2Eps = 1e-6f;

  // Row-major [outC, inC] FP32 weights (already transposed from KataGo's [inC, outC])
  std::vector<float> wQkv;   // [3*C, C]
  std::vector<float> wOut;   // [C, C]
  std::vector<float> wUg;    // [2*FFN, C] (0..FFN-1 = linear1, FFN..2*FFN-1 = linearGate)
  std::vector<float> wDown;  // [C, FFN]
  float swigluClip = 0.0f;
};

struct HostModelData {
  TuneSettings tuning;
  std::string modelSha256;  // Empty disables sharing between handles.
  int numInputChannels = 22;
  int numGlobalChannels = 39;
  int trunkChannels = 384;   // Supported: 256 or 384
  int numHeads = 12;         // Supported: 8 (C=256) or 12 (C=384)
  int headDim = 32;
  int ffnChannels = 1024;    // Supported: 768 (C=256) or 1024 (C=384)
  int numLayers = 36;
  bool useQKNorm = true;

  // Stem combined [C, 256] FP32 (0..197 = 3x3 conv patch, 198..236 = global linear, 237..255 = 0)
  std::vector<float> wStem; // [C * 256]

  // Trunk layers
  std::vector<HostLayerDesc> layers;

  // Trunk tip BN + activation
  std::vector<float> tipScale; // [C]
  std::vector<float> tipBias;  // [C]
  int tipAct = 3;

  // Policy head
  int p1Channels = 48;
  int g1Channels = 48;
  std::vector<float> wP1;          // [p1, C]
  std::vector<float> wG1;          // [g1, C]
  std::vector<float> g1Scale;      // [g1]
  std::vector<float> g1Bias;       // [g1]
  int g1Act = 3;
  std::vector<float> wGpoolToBias; // [3*g1, p1] (input-major)
  std::vector<float> p1Scale;      // [p1]
  std::vector<float> p1Bias;       // [p1]
  int p1Act = 3;
  std::vector<float> wP2;          // [p1]
  std::vector<float> wGpoolToPass; // [3*g1]

  // Value head
  int v1Channels = 96;
  int v2Channels = 128;
  int numValueChannels = 3;
  int numScoreValueChannels = 6;
  std::vector<float> wV1;    // [v1, C]
  std::vector<float> v1Scale;// [v1]
  std::vector<float> v1Bias; // [v1]
  int v1Act = 3;
  std::vector<float> wOwn;   // [v1]
  std::vector<float> wV2;    // [3*v1, v2]
  std::vector<float> bV2;    // [v2]
  int v2Act = 3;
  std::vector<float> wV3;    // [v2, numValue]
  std::vector<float> bV3;    // [numValue]
  std::vector<float> wSV3;   // [v2, numScoreValue]
  std::vector<float> bSV3;   // [numScoreValue]
};

struct FastCudaFullEngineImpl;

class FastCudaFullEngine {
 public:
  FastCudaFullEngine();
  ~FastCudaFullEngine();

  FastCudaFullEngine(const FastCudaFullEngine&) = delete;
  FastCudaFullEngine& operator=(const FastCudaFullEngine&) = delete;

  void init(
    int gpuIdx,
    int boardLen,
    int batchSize,
    bool inputsUseNHWC,
    bool hasMask,
    FastCudaMode mode,
    const HostModelData& model,
    const std::vector<std::vector<float>>& ropeCosSinPerLayer,
    const QuantSidecarData* sidecar,
    int concurrentStreams = 1
  );

  void runFullIO(
    int actualBatchSize,
    const float* hostSpatial,
    const float* hostGlobal,
    float* hostPolicy,
    float* hostValue,
    float* hostScoreValue,
    float* hostOwnership
  );

  void uploadInputsAsync(
    int actualBatchSize,
    const float* hostSpatial,
    const float* hostGlobal
  );

  void uploadInputsSliceAsync(
    int bOff,
    int bCount,
    const float* hostSpatialSlice,
    const float* hostGlobalSlice
  );

  void uploadGlobalAsync(int actualBatchSize, const float* hostGlobal);
  void uploadSpatialSliceAsync(int bOff, int bCount, const float* hostSpatialSlice);
  void uploadChunkAsync(int chunkIdx, const float* hostSpatialChunk, const float* hostGlobalChunk);
  void launchChunkGraphAsync(int chunkIdx);
  void downloadChunkOutputsAsync(
    int chunkIdx,
    float* hostPolicy,
    float* hostValue,
    float* hostScoreValue,
    float* hostOwnership
  );
  void waitChunkD2h(int chunkIdx);
  void launchGraphAsync(int actualBatchSize);
  void poisonDeviceOutputsAsync(int actualBatchSize);

  void downloadOutputsAsync(
    int actualBatchSize,
    float* hostPolicy,
    float* hostValue,
    float* hostScoreValue,
    float* hostOwnership
  );

  void downloadOutputsBlobAsync(float* hostOutBlob, size_t totalBytes);

  void synchronizeStream();
  cudaStream_t getStream() const;
  int getMaxBatchSize() const;
  int getNumChunks() const;
  int getMicroBatchSize() const;
  size_t getOutputBlobBytes() const;
  int getAttnVariant() const;
  const char* getAttnVariantName() const;
  FastCudaMode getMode() const;
  bool usesQuantSidecar() const;
  bool isMasked() const;

 private:
  FastCudaFullEngineImpl* impl;
};

} // namespace fc

#endif // NEURALNET_FASTCUDA_ENGINE_H_
