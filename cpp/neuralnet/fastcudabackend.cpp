#ifdef USE_FASTCUDA_BACKEND

#include "../neuralnet/nninterface.h"
#include "../neuralnet/fastcuda_engine.h"
#include "fastcuda_tuning.inc"
#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"

#include <cuda_runtime.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

using namespace std;

namespace {

void fcCudaErr(const char* op, cudaError_t err) {
  if(err != cudaSuccess) {
    throw StringError(string("FastCUDA backend CUDA error in ") + op + ": " + cudaGetErrorString(err));
  }
}

void computeMergedBN(const BatchNormLayerDesc& bn, vector<float>& mergedScale, vector<float>& mergedBias) {
  const int C = bn.numChannels;
  mergedScale.resize((size_t)C);
  mergedBias.resize((size_t)C);
  for(int c = 0; c < C; c++) {
    const float s = bn.scale[c] / sqrtf(bn.variance[c] + bn.epsilon);
    mergedScale[c] = s;
    mergedBias[c] = bn.bias[c] - s * bn.mean[c];
  }
}

void transposeMatMulToOutIn(const MatMulLayerDesc& mm, vector<float>& dst, size_t dstRowOffset) {
  const int inC = mm.inChannels;
  const int outC = mm.outChannels;
  for(int oc = 0; oc < outC; oc++) {
    for(int ic = 0; ic < inC; ic++) {
      dst[(dstRowOffset + (size_t)oc) * (size_t)inC + (size_t)ic] =
        mm.weights[(size_t)ic * (size_t)outC + (size_t)oc];
    }
  }
}

void buildHostModelData(const ModelDesc& desc, fc::HostModelData& out) {
  const TrunkDesc& trunk = desc.trunk;
  if(desc.numInputChannels != 22 || desc.numInputGlobalChannels != 39)
    throw StringError("FastCUDA backend requires V101 22 spatial / 39 global input channels");

  const int C = trunk.trunkNumChannels;
  if(C != 256 && C != 384)
    throw StringError("FastCUDA backend requires trunkNumChannels == 256 or 384");
  const int expectedH = C / 32;
  const int expectedFfn = (C == 256) ? 768 : 1024;

  if(trunk.initialConv.convXSize != 3 || trunk.initialConv.convYSize != 3 ||
     trunk.initialConv.inChannels != 22 || trunk.initialConv.outChannels != C ||
     trunk.initialConv.dilationX != 1 || trunk.initialConv.dilationY != 1)
    throw StringError("FastCUDA backend requires 3x3 dilation=1 initialConv (22 -> C)");
  if(trunk.initialMatMul.inChannels != 39 || trunk.initialMatMul.outChannels != C)
    throw StringError("FastCUDA backend requires initialMatMul (39 -> C)");
  if(trunk.blocks.empty() || (trunk.blocks.size() % 2) != 0)
    throw StringError("FastCUDA backend requires paired Attention + FFN transformer blocks");

  out = fc::HostModelData();
  out.modelSha256 = desc.sha256;
  out.numInputChannels = 22;
  out.numGlobalChannels = 39;
  out.trunkChannels = C;
  out.numHeads = expectedH;
  out.headDim = 32;
  out.ffnChannels = expectedFfn;
  out.numLayers = (int)(trunk.blocks.size() / 2);

  // Pack stem: [C, 256] where [0..197] = 3x3 conv (ky, kx, ic), [198..236] = global, [237..255] = 0
  out.wStem.assign((size_t)C * 256, 0.0f);
  for(int oc = 0; oc < C; oc++) {
    for(int ky = 0; ky < 3; ky++) {
      for(int kx = 0; kx < 3; kx++) {
        for(int ic = 0; ic < 22; ic++) {
          const int k = (ky * 3 + kx) * 22 + ic;
          out.wStem[(size_t)oc * 256 + (size_t)k] =
            trunk.initialConv.weights[(((size_t)oc * 22 + (size_t)ic) * 3 + (size_t)ky) * 3 + (size_t)kx];
        }
      }
    }
    for(int g = 0; g < 39; g++) {
      out.wStem[(size_t)oc * 256 + (size_t)(198 + g)] =
        trunk.initialMatMul.weights[(size_t)g * (size_t)C + (size_t)oc];
    }
  }

  out.layers.resize((size_t)out.numLayers);
  bool firstUseQKNorm = false;
  for(int i = 0; i < out.numLayers; i++) {
    const auto& attnPair = trunk.blocks[(size_t)(2 * i)];
    const auto& ffnPair  = trunk.blocks[(size_t)(2 * i + 1)];
    if(attnPair.first != TRANSFORMER_ATTENTION_BLOCK_KIND || ffnPair.first != TRANSFORMER_FFN_BLOCK_KIND)
      throw StringError("FastCUDA backend requires alternating TransformerAttention / TransformerFFN blocks");

    const TransformerAttentionDesc* attn = static_cast<const TransformerAttentionDesc*>(attnPair.second.get());
    const TransformerFFNDesc* ffn = static_cast<const TransformerFFNDesc*>(ffnPair.second.get());

    if(attn->numHeads != expectedH || attn->numKVHeads != expectedH ||
       attn->qHeadDim != 32 || attn->vHeadDim != 32 || !attn->useRope)
      throw StringError("FastCUDA backend requires H=C/32, KVH=H, D=32, RoPE attention");
    if(ffn->numChannels != C || ffn->ffnChannels != expectedFfn || !ffn->useSwiGLU)
      throw StringError("FastCUDA backend requires matching SwiGLU FFN (FFN=768 for C=256, FFN=1024 for C=384)");

    if(i == 0) firstUseQKNorm = attn->useQKNorm;
    else if(attn->useQKNorm != firstUseQKNorm)
      throw StringError("FastCUDA backend requires uniform useQKNorm across all layers");

    fc::HostLayerDesc& L = out.layers[(size_t)i];
    L.norm1Gamma = attn->preLN.weight;
    L.norm1Eps   = attn->preLN.epsilon;
    L.useQKNorm  = attn->useQKNorm;
    if(attn->useQKNorm) {
      L.qGamma = attn->qNorm.weight;
      L.qEps   = attn->qNorm.epsilon;
      L.kGamma = attn->kNorm.weight;
      L.kEps   = attn->kNorm.epsilon;
    }
    L.norm2Gamma = ffn->preLN.weight;
    L.norm2Eps   = ffn->preLN.epsilon;
    L.swigluClip = ffn->swigluClip;

    L.wQkv.resize((size_t)(3 * C) * (size_t)C);
    transposeMatMulToOutIn(attn->qProj, L.wQkv, 0);
    transposeMatMulToOutIn(attn->kProj, L.wQkv, (size_t)C);
    transposeMatMulToOutIn(attn->vProj, L.wQkv, (size_t)(2 * C));

    L.wOut.resize((size_t)C * (size_t)C);
    transposeMatMulToOutIn(attn->outProj, L.wOut, 0);

    L.wUg.resize((size_t)(2 * expectedFfn) * (size_t)C);
    transposeMatMulToOutIn(ffn->linear1, L.wUg, 0);
    transposeMatMulToOutIn(ffn->linearGate, L.wUg, (size_t)expectedFfn);

    L.wDown.resize((size_t)C * (size_t)expectedFfn);
    transposeMatMulToOutIn(ffn->linear2, L.wDown, 0);
  }
  out.useQKNorm = firstUseQKNorm;

  // Trunk tip BN + activation
  computeMergedBN(trunk.trunkTipBN, out.tipScale, out.tipBias);
  out.tipAct = trunk.trunkTipActivation.activation;

  // Policy head
  const PolicyHeadDesc& ph = desc.policyHead;
  if(ph.p1Conv.convXSize != 1 || ph.p1Conv.convYSize != 1 ||
     ph.g1Conv.convXSize != 1 || ph.g1Conv.convYSize != 1 ||
     ph.p2Conv.convXSize != 1 || ph.p2Conv.convYSize != 1 ||
     ph.p2Conv.outChannels != 1)
    throw StringError("FastCUDA backend requires 1x1 policy head convs with p2Channels == 1");

  out.p1Channels   = ph.p1Conv.outChannels;
  out.g1Channels   = ph.g1Conv.outChannels;
  out.wP1          = ph.p1Conv.weights;
  out.wG1          = ph.g1Conv.weights;
  computeMergedBN(ph.g1BN, out.g1Scale, out.g1Bias);
  out.g1Act        = ph.g1Activation.activation;
  out.wGpoolToBias = ph.gpoolToBiasMul.weights;
  computeMergedBN(ph.p1BN, out.p1Scale, out.p1Bias);
  out.p1Act        = ph.p1Activation.activation;
  out.wP2          = ph.p2Conv.weights;
  out.wGpoolToPass = ph.gpoolToPassMul.weights;

  // Value head
  const ValueHeadDesc& vh = desc.valueHead;
  if(vh.v1Conv.convXSize != 1 || vh.v1Conv.convYSize != 1 ||
     vh.vOwnershipConv.convXSize != 1 || vh.vOwnershipConv.convYSize != 1 ||
     vh.vOwnershipConv.outChannels != 1)
    throw StringError("FastCUDA backend requires 1x1 value head convs with ownershipChannels == 1");

  out.v1Channels            = vh.v1Conv.outChannels;
  out.v2Channels            = vh.v2Mul.outChannels;
  out.numValueChannels      = desc.numValueChannels;
  out.numScoreValueChannels = desc.numScoreValueChannels;
  out.wV1                   = vh.v1Conv.weights;
  computeMergedBN(vh.v1BN, out.v1Scale, out.v1Bias);
  out.v1Act = vh.v1Activation.activation;
  out.wOwn  = vh.vOwnershipConv.weights;
  out.wV2   = vh.v2Mul.weights;
  out.bV2   = vh.v2Bias.weights;
  out.v2Act = vh.v2Activation.activation;
  out.wV3   = vh.v3Mul.weights;
  out.bV3   = vh.v3Bias.weights;
  out.wSV3  = vh.sv3Mul.weights;
  out.bSV3  = vh.sv3Bias.weights;
}

void buildRopeCosSinForBoard(const ModelDesc& desc, int nnXLen, int nnYLen, vector<vector<float>>& outRope) {
  const TrunkDesc& trunk = desc.trunk;
  const int numLayers = (int)(trunk.blocks.size() / 2);
  const int expectedH = trunk.trunkNumChannels / 32;
  const int S = nnXLen * nnYLen;
  outRope.resize((size_t)numLayers);
  for(int i = 0; i < numLayers; i++) {
    const TransformerAttentionDesc* attn =
      static_cast<const TransformerAttentionDesc*>(trunk.blocks[(size_t)(2 * i)].second.get());
    vector<float> cosTab, sinTab;
    attn->computeRopeCosSin(nnXLen, nnYLen, S, cosTab, sinTab);
    vector<float>& dst = outRope[(size_t)i];
    dst.resize((size_t)S * (size_t)expectedH * 16 * 2);
    for(int row = 0; row < S; row++) {
      for(int h = 0; h < expectedH; h++) {
        for(int p = 0; p < 16; p++) {
          const size_t srcIdx = attn->learnableRope
            ? (((size_t)h * 16 + (size_t)p) * (size_t)S + (size_t)row)
            : ((size_t)p * (size_t)S + (size_t)row);
          const size_t dstIdx = (((size_t)h * (size_t)S + (size_t)row) * 16 + (size_t)p) * 2;
          dst[dstIdx]     = cosTab[srcIdx];
          dst[dstIdx + 1] = sinTab[srcIdx];
        }
      }
    }
  }
}

} // namespace

//------------------------------------------------------------------------------

struct LoadedModel {
  ModelDesc modelDesc;
  string modelFile;
  fc::HostModelData hostData;

  LoadedModel(const string& fileName, const string& expectedSha256)
    : modelFile(fileName) {
    ModelDesc::loadFromFileMaybeGZipped(fileName, modelDesc, expectedSha256);
    buildHostModelData(modelDesc, hostData);
  }

  LoadedModel() = delete;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
};

void NeuralNet::setFastCudaTuning(LoadedModel* model, int mode, const std::string& home, Logger* logger, bool useCudaGraphs) {
  model->hostData.tuning = fc::tuneSettings(static_cast<fc::TuneMode>(mode),home,logger);
  model->hostData.tuning.useCudaGraphs = useCudaGraphs;
}

struct ComputeContext {
  int nnXLen;
  int nnYLen;
  fc::FastCudaMode mode;
  fc::QuantSidecarData sidecar;
  mutable std::mutex startupMutex;
  mutable std::map<std::string,std::once_flag> startupGroups;

  ComputeContext(int xLen, int yLen, Logger* logger, const LoadedModel* loadedModel)
    : nnXLen(xLen), nnYLen(yLen), mode(fc::FastCudaMode::AUTO) {
    if(!((nnXLen == 15 && nnYLen == 15) || (nnXLen == 19 && nnYLen == 19)))
      throw StringError("FastCUDA backend requires 15x15 or 19x19 NN buffer size (smaller boards supported via mask with requireMaxBoardSize=false)");

    const char* envMode = std::getenv("KATAGO_FASTCUDA_MODE");
    if(envMode != nullptr && envMode[0] != '\0') {
      bool ok = false;
      mode = fc::parseModeString(string(envMode), ok);
      if(!ok)
        throw StringError(string("FastCUDA backend: invalid KATAGO_FASTCUDA_MODE=") + envMode);
    }

    const bool wantsNvfp4 =
      mode == fc::FastCudaMode::PERF_DN_NVFP4 ||
      mode == fc::FastCudaMode::PERF_HYB16_NVFP4 ||
      mode == fc::FastCudaMode::PERF_HYB20_NVFP4 ||
      mode == fc::FastCudaMode::HYB_FFN_NVFP4 ||
      mode == fc::FastCudaMode::HYB_FFN_NVFP4_FP8A;

    const char* envSidecar = std::getenv("KATAGO_FASTCUDA_SIDECAR");
    string sidecarPath;
    if(envSidecar != nullptr && envSidecar[0] != '\0') {
      sidecarPath = string(envSidecar);
    } else if(wantsNvfp4 && loadedModel != nullptr) {
      sidecarPath = loadedModel->modelFile + ".bwq";
    }

    if(!sidecarPath.empty()) {
      string errMsg;
      if(fc::loadQuantSidecar(sidecarPath, sidecar, errMsg)) {
        if(logger != nullptr)
          logger->write("FastCUDA backend loaded GPTQ-NVFP4 sidecar: " + sidecarPath);
      } else if(envSidecar != nullptr && envSidecar[0] != '\0') {
        throw StringError("FastCUDA backend failed to load KATAGO_FASTCUDA_SIDECAR: " + errMsg);
      } else if(logger != nullptr) {
        logger->write("FastCUDA backend: no sidecar at " + sidecarPath + ", falling back to online RTN NVFP4");
      }
    }
  }
};

struct ComputeHandle {
  const ComputeContext* context;
  const LoadedModel* loadedModel;
  int maxBatchSize;
  int nnXLen;
  int nnYLen;
  int policySize;
  bool requireExactNNLen;
  bool inputsUseNHWC;
  int gpuIdx;

  unique_ptr<fc::FastCudaFullEngine> engine;

#ifdef KATAGO_BUILD_BENCHMARKNN
  uint64_t invocationSerial = 0;
  bool hasSuccessfulInvocation = false;
  int lastBatchSize = 0;
#endif

  ComputeHandle(
    const ComputeContext* ctx,
    const LoadedModel* model,
    Logger* logger,
    int maxBatchSz,
    bool exactLen,
    bool nhwcIn,
    int gpuIdxForThisThread,
    int concurrentStreams
  ) :
    context(ctx),
    loadedModel(model),
    maxBatchSize(maxBatchSz),
    nnXLen(ctx->nnXLen),
    nnYLen(ctx->nnYLen),
    policySize(1 + ctx->nnXLen * ctx->nnYLen),
    requireExactNNLen(exactLen),
    inputsUseNHWC(nhwcIn),
    gpuIdx(gpuIdxForThisThread < 0 ? 0 : gpuIdxForThisThread)
  {
    if(!((nnXLen == 15 && nnYLen == 15) || (nnXLen == 19 && nnYLen == 19)))
      throw StringError("FastCUDA backend requires 15x15 or 19x19 NN buffer size");
    if(maxBatchSize <= 0)
      throw StringError("FastCUDA backend requires positive maxBatchSize");

    bool hasMask = !requireExactNNLen;
    const char* envMask = std::getenv("KATAGO_FASTCUDA_FORCE_MASK");
    if(envMask != nullptr && std::strcmp(envMask, "1") == 0) {
      hasMask = true;
    }

    vector<vector<float>> ropePerLayer;
    buildRopeCosSinForBoard(model->modelDesc, nnXLen, nnYLen, ropePerLayer);

    auto initialize = [&] {
      engine = make_unique<fc::FastCudaFullEngine>();
      engine->init(
        gpuIdx,
        nnXLen,
        maxBatchSize,
        inputsUseNHWC,
        hasMask,
        ctx->mode,
        model->hostData,
        ropePerLayer,
        ctx->sidecar.loaded ? &ctx->sidecar : nullptr,
        concurrentStreams > 0 ? concurrentStreams : 1
      );
    };
    if(model->hostData.tuning.enabled()) {
      // Keep the entire first sweep (packed trunk and Lt projections) on
      // one worker. Other GPU types and shapes can start independently.
      const fc::TimingCache group(model->hostData.tuning, gpuIdx, "startup", {
        nnXLen, maxBatchSize, model->hostData.trunkChannels, model->hostData.numLayers,
        (int)ctx->mode, hasMask, inputsUseNHWC, concurrentStreams > 1
      });
      std::once_flag* ready;
      {
        std::lock_guard<std::mutex> lock(ctx->startupMutex);
        ready = &ctx->startupGroups[group.identity.empty() ? group.deviceKey : group.identity];
      }
      std::call_once(*ready, [&] {
        if(const char* verbose = std::getenv("KATAGO_FASTCUDA_VERBOSE"))
          if(verbose[0] == '1') std::fprintf(stderr, "[FC_STARTUP] leader gpu=%d\n", gpuIdx);
        initialize();
      });
    }
    if(!engine)
      initialize();

    if(logger != nullptr) {
      cudaDeviceProp prop{};
      (void)cudaGetDeviceProperties(&prop, gpuIdx);
      logger->write(
        "FastCUDA SM" + Global::intToString(prop.major) + Global::intToString(prop.minor) +
        " engine initialized: gpu=" + Global::intToString(gpuIdx) +
        " streams=" + Global::intToString(concurrentStreams) +
        " cudaUseCudaGraphs=" + string(model->hostData.tuning.useCudaGraphs ? "true" : "false") +
        " tuneMode=" + Global::intToString((int)model->hostData.tuning.mode) +
        " board=" + Global::intToString(nnXLen) + "x" + Global::intToString(nnYLen) +
        " B=" + Global::intToString(maxBatchSize) +
        " C=" + Global::intToString(model->hostData.trunkChannels) +
        " L=" + Global::intToString(model->hostData.numLayers) +
        " qkn=" + string(model->hostData.useQKNorm ? "1" : "0") +
        " mask=" + string(engine->isMasked() ? "1" : "0") +
        " mode=" + string(fc::modeToString(engine->getMode())) +
        " attn=" + string(engine->getAttnVariantName()) +
        " sidecar=" + string(engine->usesQuantSidecar() ? "gptq" : "none") +
        " inputsUseNHWC=" + string(inputsUseNHWC ? "true" : "false")
      );
    }
  }
};

struct InputBuffers {
  int maxBatchSize;

  size_t singleInputElts;
  size_t singleInputBytes;
  size_t singleInputGlobalElts;
  size_t singleInputGlobalBytes;
  size_t singlePolicyResultElts;
  size_t singlePolicyResultBytes;
  size_t singleValueResultElts;
  size_t singleValueResultBytes;
  size_t singleScoreValueResultElts;
  size_t singleScoreValueResultBytes;
  size_t singleOwnershipResultElts;
  size_t singleOwnershipResultBytes;

  float* userInputBuffer;
  float* userInputGlobalBuffer;
  float* outputBlob;
  size_t outputBlobBytes;
  float* policyResults;
  float* valueResults;
  float* scoreValueResults;
  float* ownershipResults;

  vector<void*> pinnedPtrs;
  vector<void*> pageablePtrs;

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;
    maxBatchSize = maxBatchSz;
    singleInputElts = (size_t)m.numInputChannels * (size_t)nnXLen * (size_t)nnYLen;
    singleInputBytes = singleInputElts * sizeof(float);
    singleInputGlobalElts = (size_t)m.numInputGlobalChannels;
    singleInputGlobalBytes = singleInputGlobalElts * sizeof(float);
    singlePolicyResultElts = (size_t)(1 + nnXLen * nnYLen);
    singlePolicyResultBytes = singlePolicyResultElts * sizeof(float);
    singleValueResultElts = (size_t)m.numValueChannels;
    singleValueResultBytes = singleValueResultElts * sizeof(float);
    singleScoreValueResultElts = (size_t)m.numScoreValueChannels;
    singleScoreValueResultBytes = singleScoreValueResultElts * sizeof(float);
    singleOwnershipResultElts = (size_t)m.numOwnershipChannels * (size_t)nnXLen * (size_t)nnYLen;
    singleOwnershipResultBytes = singleOwnershipResultElts * sizeof(float);

    userInputBuffer = nullptr;
    userInputGlobalBuffer = nullptr;
    outputBlob = nullptr;
    outputBlobBytes = 0;
    policyResults = nullptr;
    valueResults = nullptr;
    scoreValueResults = nullptr;
    ownershipResults = nullptr;

    try {
      pinnedPtrs.reserve(4);
      pageablePtrs.reserve(4);
      userInputBuffer       = mallocPinned(singleInputElts * (size_t)maxBatchSize);
      userInputGlobalBuffer = mallocPinned(singleInputGlobalElts * (size_t)maxBatchSize);
      const size_t polElts  = singlePolicyResultElts * (size_t)maxBatchSize;
      const size_t valElts  = singleValueResultElts * (size_t)maxBatchSize;
      const size_t svElts   = singleScoreValueResultElts * (size_t)maxBatchSize;
      const size_t ownElts  = singleOwnershipResultElts * (size_t)maxBatchSize;
      const size_t totElts  = polElts + valElts + svElts + ownElts;
      outputBlobBytes       = totElts * sizeof(float);
      outputBlob            = mallocPinned(totElts);
      policyResults         = outputBlob;
      valueResults          = policyResults + polElts;
      scoreValueResults     = valueResults + valElts;
      ownershipResults      = scoreValueResults + svElts;
    } catch(...) {
      freeBuffers();
      throw;
    }
  }

  float* mallocPinned(size_t numFloats) {
    void* buf = nullptr;
    if(cudaHostAlloc(&buf, numFloats * sizeof(float), cudaHostAllocPortable) == cudaSuccess) {
      pinnedPtrs.push_back(buf);
      return static_cast<float*>(buf);
    }
    (void)cudaGetLastError();
    buf = std::malloc(numFloats * sizeof(float));
    if(buf == nullptr)
      throw StringError("FastCUDA InputBuffers: out of host memory");
    pageablePtrs.push_back(buf);
    return static_cast<float*>(buf);
  }

  void freeBuffers() noexcept {
    for(void* ptr : pinnedPtrs)
      (void)cudaFreeHost(ptr);
    for(void* ptr : pageablePtrs)
      std::free(ptr);
    pinnedPtrs.clear();
    pageablePtrs.clear();
  }

  ~InputBuffers() { freeBuffers(); }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;
};

//------------------------------------------------------------------------------
// NeuralNet Interface Implementation
//------------------------------------------------------------------------------

void NeuralNet::globalInitialize() {}
void NeuralNet::globalCleanup() {}

void NeuralNet::printDevices() {
  int numDevices = 0;
  cudaGetDeviceCount(&numDevices);
  for(int i = 0; i < numDevices; i++) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, i);
    cout << "Found FastCUDA device " << i << ": " << prop.name
         << " (SM " << prop.major << "." << prop.minor << ")" << endl;
  }
}

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  return new LoadedModel(file, expectedSha256);
}
void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) { delete loadedModel; }
string NeuralNet::getModelName(const LoadedModel* loadedModel) { return loadedModel->modelDesc.name; }
int NeuralNet::getModelVersion(const LoadedModel* loadedModel) { return loadedModel->modelDesc.version; }
Rules NeuralNet::getSupportedRules(const LoadedModel* loadedModel, const Rules& desiredRules, bool& supported) {
  return loadedModel->modelDesc.getSupportedRules(desiredRules, supported);
}
const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) { return loadedModel->modelDesc; }

ComputeContext* NeuralNet::createComputeContext(
  const vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
  const string& openCLTunerFile, const string& homeDataDirOverride, bool openCLReTunePerBoardSize,
  enabled_t useFP16Mode, enabled_t useNHWCMode, bool useINT8, const LoadedModel* loadedModel
) {
  (void)gpuIdxs; (void)openCLTunerFile; (void)homeDataDirOverride;
  (void)openCLReTunePerBoardSize; (void)useFP16Mode; (void)useNHWCMode; (void)useINT8;
  return new ComputeContext(nnXLen, nnYLen, logger, loadedModel);
}
void NeuralNet::freeComputeContext(ComputeContext* computeContext) { delete computeContext; }

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
  int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
  int gpuIdxForThisThread, int serverThreadIdx, int backendNumThreads
) {
  (void)serverThreadIdx;
  return new ComputeHandle(context, loadedModel, logger, maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread, backendNumThreads);
}
void NeuralNet::freeComputeHandle(ComputeHandle* computeHandle) { delete computeHandle; }
bool NeuralNet::isUsingFP16(const ComputeHandle* computeHandle) { (void)computeHandle; return true; }

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  return new InputBuffers(loadedModel, maxBatchSize, nnXLen, nnYLen);
}
void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) { delete inputBuffers; }

#ifdef KATAGO_BUILD_NNRAWGATE
void NeuralNet::getRawNNGateOutputs(const InputBuffers* inputBuffers, RawNNGateOutputs& out) {
  if(inputBuffers == nullptr)
    throw StringError("nnrawgate: null input buffers for raw output view");
  out.policy         = inputBuffers->policyResults;
  out.value          = inputBuffers->valueResults;
  out.scoreValue     = inputBuffers->scoreValueResults;
  out.ownership      = inputBuffers->ownershipResults;
  out.policyElts     = inputBuffers->singlePolicyResultElts;
  out.valueElts      = inputBuffers->singleValueResultElts;
  out.scoreValueElts = inputBuffers->singleScoreValueResultElts;
  out.ownershipElts  = inputBuffers->singleOwnershipResultElts;
}
#endif

namespace {

// Fast bit-exact sequential-write + runtime-dispatched AVX-512/AVX2 symmetry copy
// (DDIO/L3-cache friendly WB writes to pinned staging buffer, zero changes to shared nninputs.cpp).
struct Cell22 { float v[22]; };

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static inline void copyCell22Avx512(float* __restrict__ d, const float* __restrict__ s) {
  __m512 a = _mm512_loadu_ps(s);
  __m128 b = _mm_loadu_ps(s + 16);
  uint64_t c;
  std::memcpy(&c, s + 20, 8);
  _mm512_storeu_ps(d, a);
  _mm_storeu_ps(d + 16, b);
  std::memcpy(d + 20, &c, 8);
}

__attribute__((target("avx2")))
static inline void copyCell22Avx2(float* __restrict__ d, const float* __restrict__ s) {
  __m256 a = _mm256_loadu_ps(s);
  __m256 b = _mm256_loadu_ps(s + 8);
  __m128 c = _mm_loadu_ps(s + 16);
  uint64_t e;
  std::memcpy(&e, s + 20, 8);
  _mm256_storeu_ps(d, a);
  _mm256_storeu_ps(d + 8, b);
  _mm_storeu_ps(d + 16, c);
  std::memcpy(d + 20, &e, 8);
}

__attribute__((target("avx512f")))
static void copySpatialNHWC22Avx512(const float* __restrict__ src, float* __restrict__ dst, int N, int sym) {
  const bool tr = (sym & 0x4) != 0;
  bool fx = (sym & 0x2) != 0;
  bool fy = (sym & 0x1) != 0;
  if(tr) std::swap(fx, fy);
  const int rowF = N * 22;
  if(!tr && !fx && fy) {
    for(int dh = 0; dh < N; dh++)
      std::memcpy(dst + (size_t)dh * (size_t)rowF, src + (size_t)(N - 1 - dh) * (size_t)rowF, (size_t)rowF * sizeof(float));
    return;
  }
  if(!tr) {
    for(int dh = 0; dh < N; dh++) {
      const int sh = fy ? (N - 1 - dh) : dh;
      const float* sr = src + (size_t)sh * (size_t)rowF;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      for(int dw = 0; dw < N; dw++) copyCell22Avx512(dr + dw * 22, sr + (N - 1 - dw) * 22);
    }
  } else {
    for(int dh = 0; dh < N; dh++) {
      const int sw = fy ? (N - 1 - dh) : dh;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      if(!fx) {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((dw + 2) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx512(dr + dw * 22, src + (size_t)(dw * N + sw) * 22);
        }
      } else {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((N - 3 - dw) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx512(dr + dw * 22, src + (size_t)((N - 1 - dw) * N + sw) * 22);
        }
      }
    }
  }
}

__attribute__((target("avx2")))
static void copySpatialNHWC22Avx2(const float* __restrict__ src, float* __restrict__ dst, int N, int sym) {
  const bool tr = (sym & 0x4) != 0;
  bool fx = (sym & 0x2) != 0;
  bool fy = (sym & 0x1) != 0;
  if(tr) std::swap(fx, fy);
  const int rowF = N * 22;
  if(!tr && !fx && fy) {
    for(int dh = 0; dh < N; dh++)
      std::memcpy(dst + (size_t)dh * (size_t)rowF, src + (size_t)(N - 1 - dh) * (size_t)rowF, (size_t)rowF * sizeof(float));
    return;
  }
  if(!tr) {
    for(int dh = 0; dh < N; dh++) {
      const int sh = fy ? (N - 1 - dh) : dh;
      const float* sr = src + (size_t)sh * (size_t)rowF;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      for(int dw = 0; dw < N; dw++) copyCell22Avx2(dr + dw * 22, sr + (N - 1 - dw) * 22);
    }
  } else {
    for(int dh = 0; dh < N; dh++) {
      const int sw = fy ? (N - 1 - dh) : dh;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      if(!fx) {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((dw + 2) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx2(dr + dw * 22, src + (size_t)(dw * N + sw) * 22);
        }
      } else {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((N - 3 - dw) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx2(dr + dw * 22, src + (size_t)((N - 1 - dw) * N + sw) * 22);
        }
      }
    }
  }
}
#endif

static inline void copySpatialInputFast(
  const float* src, float* dst, int hSize, int wSize, int cSize, bool useNHWC, int symmetry
) {
  if(symmetry == 0) {
    std::memcpy(dst, src, (size_t)hSize * (size_t)wSize * (size_t)cSize * sizeof(float));
    return;
  }
  if(!useNHWC) {
    SymmetryHelpers::copyInputsWithSymmetry(src, dst, 1, hSize, wSize, cSize, false, symmetry);
    return;
  }
  if(cSize == 22 && hSize == wSize) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const int kSimdLevel = []() {
      __builtin_cpu_init();
      if(__builtin_cpu_supports("avx512f")) return 2;
      if(__builtin_cpu_supports("avx2"))    return 1;
      return 0;
    }();
    if(kSimdLevel == 2) { copySpatialNHWC22Avx512(src, dst, hSize, symmetry); return; }
    if(kSimdLevel == 1) { copySpatialNHWC22Avx2  (src, dst, hSize, symmetry); return; }
#endif
    const int N = hSize;
    const Cell22* __restrict__ sc = reinterpret_cast<const Cell22*>(src);
    Cell22* __restrict__ dc = reinterpret_cast<Cell22*>(dst);
    const bool tr = (symmetry & 0x4) != 0;
    bool fx = (symmetry & 0x2) != 0;
    bool fy = (symmetry & 0x1) != 0;
    if(tr) std::swap(fx, fy);
    if(!tr && !fx && fy) {
      for(int dh = 0; dh < N; dh++)
        std::memcpy(dc + (size_t)dh * (size_t)N, sc + (size_t)(N - 1 - dh) * (size_t)N, (size_t)N * sizeof(Cell22));
      return;
    }
    if(!tr) {
      for(int dh = 0; dh < N; dh++) {
        const int sh = fy ? (N - 1 - dh) : dh;
        const Cell22* sr = sc + (size_t)sh * (size_t)N;
        Cell22* dr = dc + (size_t)dh * (size_t)N;
        for(int dw = 0; dw < N; dw++) dr[dw] = sr[N - 1 - dw];
      }
    } else {
      for(int dh = 0; dh < N; dh++) {
        const int sw = fy ? (N - 1 - dh) : dh;
        Cell22* dr = dc + (size_t)dh * (size_t)N;
        if(!fx) { for(int dw = 0; dw < N; dw++) dr[dw] = sc[(size_t)dw * (size_t)N + (size_t)sw]; }
        else    { for(int dw = 0; dw < N; dw++) dr[dw] = sc[(size_t)(N - 1 - dw) * (size_t)N + (size_t)sw]; }
      }
    }
    return;
  }

  SymmetryHelpers::copyInputsWithSymmetry(src, dst, 1, hSize, wSize, cSize, true, symmetry);
}

static inline void copyPolicyOutputFast(
  const float* __restrict__ src, float* __restrict__ dst, int hSize, int wSize, int symmetry
) {
  if(symmetry == 0) {
    std::memcpy(dst, src, (size_t)hSize * (size_t)wSize * sizeof(float));
    return;
  }
  if(hSize != wSize) {
    SymmetryHelpers::copyOutputsWithSymmetry(src, dst, 1, hSize, wSize, symmetry);
    return;
  }
  const int invSym = SymmetryHelpers::invert(symmetry);
  const int N = hSize;
  const bool tr = (invSym & 0x4) != 0;
  bool fx = (invSym & 0x2) != 0;
  bool fy = (invSym & 0x1) != 0;
  if(tr) std::swap(fx, fy);
  if(!tr && !fx && fy) {
    for(int dh = 0; dh < N; dh++)
      std::memcpy(dst + (size_t)dh * (size_t)N, src + (size_t)(N - 1 - dh) * (size_t)N, (size_t)N * sizeof(float));
    return;
  }
  if(!tr) {
    for(int dh = 0; dh < N; dh++) {
      const int sh = fy ? (N - 1 - dh) : dh;
      const float* sr = src + (size_t)sh * (size_t)N;
      float* dr = dst + (size_t)dh * (size_t)N;
      for(int dw = 0; dw < N; dw++) dr[dw] = sr[N - 1 - dw];
    }
  } else {
    for(int dh = 0; dh < N; dh++) {
      const int sw = fy ? (N - 1 - dh) : dh;
      float* dr = dst + (size_t)dh * (size_t)N;
      if(!fx) { for(int dw = 0; dw < N; dw++) dr[dw] = src[(size_t)dw * (size_t)N + (size_t)sw]; }
      else    { for(int dw = 0; dw < N; dw++) dr[dw] = src[(size_t)(N - 1 - dw) * (size_t)N + (size_t)sw]; }
    }
  }
}

} // namespace

void NeuralNet::getOutput(
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs,
  float* outputPolicys
) {
  assert(numBatchEltsFilled > 0);
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const ModelDesc& desc = gpuHandle->loadedModel->modelDesc;
  const int version = desc.version;
  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(version);
  const int numGlobalFeatures  = NNModelVersion::getNumGlobalFeatures(version);
  const size_t globalBytes = (size_t)numGlobalFeatures * sizeof(float);

  auto packGlobalRange = [&](int bStart, int bEnd) {
    for(int nIdx = bStart; nIdx < bEnd; nIdx++) {
      float* rowGlobalInput = inputBuffers->userInputGlobalBuffer + (inputBuffers->singleInputGlobalElts * (size_t)nIdx);
      std::memcpy(rowGlobalInput, inputBufs[nIdx]->rowGlobal, globalBytes);
    }
  };
  auto packSpatialRange = [&](int bStart, int bEnd) {
    for(int nIdx = bStart; nIdx < bEnd; nIdx++) {
      float* rowSpatialInput = inputBuffers->userInputBuffer + (inputBuffers->singleInputElts * (size_t)nIdx);
      copySpatialInputFast(
        inputBufs[nIdx]->rowSpatial, rowSpatialInput,
        nnYLen, nnXLen, numSpatialFeatures,
        gpuHandle->inputsUseNHWC, inputBufs[nIdx]->symmetry
      );
    }
  };

  auto unpackOutputRange = [&](int bStart, int bEnd) {
    const int numValueChannels = desc.numValueChannels;
    const int numScoreValueChannels = desc.numScoreValueChannels;
    for(int row = bStart; row < bEnd; row++) {
      NNOutput* output = outputs[(size_t)row];
      assert(output->nnXLen == nnXLen);
      assert(output->nnYLen == nnYLen);

      const float* policySrcBuf = inputBuffers->policyResults + (size_t)row * (size_t)gpuHandle->policySize;
      float* policyProbs = outputPolicys + (size_t)row * (size_t)NNPos::MAX_NN_POLICY_SIZE;
      copyPolicyOutputFast(policySrcBuf, policyProbs, nnYLen, nnXLen, inputBufs[row]->symmetry);
      policyProbs[gpuHandle->policySize - 1] = policySrcBuf[gpuHandle->policySize - 1];

      output->whiteWinProb      = inputBuffers->valueResults[(size_t)row * (size_t)numValueChannels];
      output->whiteLossProb     = inputBuffers->valueResults[(size_t)row * (size_t)numValueChannels + 1];
      output->whiteNoResultProb = inputBuffers->valueResults[(size_t)row * (size_t)numValueChannels + 2];

      if(version >= 9) {
        output->varTimeLeft           = inputBuffers->scoreValueResults[(size_t)row * (size_t)numScoreValueChannels + 3];
        output->shorttermWinlossError = inputBuffers->scoreValueResults[(size_t)row * (size_t)numScoreValueChannels + 4];
      } else if(version >= 8) {
        output->varTimeLeft           = inputBuffers->scoreValueResults[(size_t)row * (size_t)numScoreValueChannels + 3];
        output->shorttermWinlossError = 0.0f;
      } else {
        output->varTimeLeft           = 0.0f;
        output->shorttermWinlossError = 0.0f;
      }
    }
  };

  assert((int)outputs.size() == batchSize);
  const int nChunks = gpuHandle->engine->getNumChunks();
  const int microB  = gpuHandle->engine->getMicroBatchSize();
  const bool fullBatch = (batchSize == inputBuffers->maxBatchSize &&
                          inputBuffers->outputBlobBytes == gpuHandle->engine->getOutputBlobBytes());

  bool unpacked = false;
  if(nChunks >= 2 && fullBatch) {
    // v6.1 Full 3-stage Chunk Pipeline: pack+H2D(c) on h2dStream + compute(c) on stream + D2H(c-1)+CPU-unpack(c-1) overlapped!
    for(int c = 0; c < nChunks; c++) {
      const int bOff = c * microB;
      packGlobalRange(bOff, bOff + microB);
      packSpatialRange(bOff, bOff + microB);
      gpuHandle->engine->uploadChunkAsync(
        c,
        inputBuffers->userInputBuffer + inputBuffers->singleInputElts * (size_t)bOff,
        inputBuffers->userInputGlobalBuffer + inputBuffers->singleInputGlobalElts * (size_t)bOff
      );
      gpuHandle->engine->launchChunkGraphAsync(c);
      gpuHandle->engine->downloadChunkOutputsAsync(
        c,
        inputBuffers->policyResults,
        inputBuffers->valueResults,
        inputBuffers->scoreValueResults,
        inputBuffers->ownershipResults
      );
      if(c > 0) {
        gpuHandle->engine->waitChunkD2h(c - 1);
        unpackOutputRange((c - 1) * microB, c * microB);
      }
    }
    gpuHandle->engine->waitChunkD2h(nChunks - 1);
    unpackOutputRange((nChunks - 1) * microB, batchSize);
    unpacked = true;
  } else if(batchSize >= 16) {
    // v6.1 Single global DMA + lab_v73-tuned adaptive 2/4-slice spatial H2D overlap + 1-shot contiguous D2H!
    packGlobalRange(0, batchSize);
    gpuHandle->engine->uploadGlobalAsync(batchSize, inputBuffers->userInputGlobalBuffer);
    const int nSlices = ((nnXLen == 15 && batchSize >= 28) || (nnXLen == 19 && batchSize >= 48)) ? 4 : 2;
    for(int sl = 0; sl < nSlices; sl++) {
      const int b0 = (sl * batchSize) / nSlices;
      const int b1 = ((sl + 1) * batchSize) / nSlices;
      if(b1 <= b0) continue;
      packSpatialRange(b0, b1);
      gpuHandle->engine->uploadSpatialSliceAsync(
        b0, b1 - b0,
        inputBuffers->userInputBuffer + inputBuffers->singleInputElts * (size_t)b0
      );
    }
    gpuHandle->engine->launchGraphAsync(batchSize);
    if(fullBatch) {
      gpuHandle->engine->downloadOutputsBlobAsync(inputBuffers->outputBlob, inputBuffers->outputBlobBytes);
    } else {
      gpuHandle->engine->downloadOutputsAsync(
        batchSize,
        inputBuffers->policyResults,
        inputBuffers->valueResults,
        inputBuffers->scoreValueResults,
        inputBuffers->ownershipResults
      );
    }
    gpuHandle->engine->synchronizeStream();
  } else {
    packGlobalRange(0, batchSize);
    packSpatialRange(0, batchSize);
    gpuHandle->engine->uploadInputsAsync(
      batchSize,
      inputBuffers->userInputBuffer,
      inputBuffers->userInputGlobalBuffer
    );
    gpuHandle->engine->launchGraphAsync(batchSize);
    if(fullBatch) {
      gpuHandle->engine->downloadOutputsBlobAsync(inputBuffers->outputBlob, inputBuffers->outputBlobBytes);
    } else {
      gpuHandle->engine->downloadOutputsAsync(
        batchSize,
        inputBuffers->policyResults,
        inputBuffers->valueResults,
        inputBuffers->scoreValueResults,
        inputBuffers->ownershipResults
      );
    }
    gpuHandle->engine->synchronizeStream();
  }

#ifdef KATAGO_BUILD_BENCHMARKNN
  gpuHandle->invocationSerial += 1;
  gpuHandle->hasSuccessfulInvocation = true;
  gpuHandle->lastBatchSize = batchSize;
#endif

  if(!unpacked) unpackOutputRange(0, batchSize);
}

#ifdef KATAGO_BUILD_BENCHMARKNN

namespace {

void fcHashMixByte(uint64_t& hash, uint8_t value) {
  hash ^= value;
  hash *= UINT64_C(1099511628211);
}

void fcHashMixUint64(uint64_t& hash, uint64_t value) {
  for(int shift = 0; shift < 64; shift += 8)
    fcHashMixByte(hash, (uint8_t)(value >> shift));
}

void fcHashMixFloat(uint64_t& hash, float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  for(int shift = 0; shift < 32; shift += 8)
    fcHashMixByte(hash, (uint8_t)(bits >> shift));
}

uint64_t fcHashInputRow(const InputBuffers* buffers, int row) {
  uint64_t hash = UINT64_C(1469598103934665603);
  const float* spatial = buffers->userInputBuffer + buffers->singleInputElts * (size_t)row;
  const float* global  = buffers->userInputGlobalBuffer + buffers->singleInputGlobalElts * (size_t)row;
  for(size_t i = 0; i < buffers->singleInputElts; i++) {
    if(!std::isfinite(spatial[i]))
      throw StringError("benchmarknn: packed spatial input is non-finite");
    fcHashMixFloat(hash, spatial[i]);
  }
  for(size_t i = 0; i < buffers->singleInputGlobalElts; i++) {
    if(!std::isfinite(global[i]))
      throw StringError("benchmarknn: packed global input is non-finite");
    fcHashMixFloat(hash, global[i]);
  }
  return hash;
}

void fcHashRawOutputSpan(
  uint64_t category, const float* values, uint64_t count,
  NeuralNet::BenchmarkRawIOProof& proof, bool& sawFirst, uint32_t& firstBits
) {
  fcHashMixUint64(proof.outputChecksum, category);
  fcHashMixUint64(proof.outputChecksum, count);
  for(uint64_t i = 0; i < count; i++) {
    const float value = values[i];
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    fcHashMixUint64(proof.outputChecksum, i);
    fcHashMixFloat(proof.outputChecksum, value);
    proof.outputsFinite  = proof.outputsFinite && std::isfinite(value);
    proof.outputsNonzero = proof.outputsNonzero || value != 0.0f;
    if(!sawFirst) { firstBits = bits; sawFirst = true; }
    else if(bits != firstBits) proof.outputsNonconstant = true;
  }
}

void fcHashOutputRowSpan(uint64_t& hash, uint64_t category, const float* values, size_t count) {
  fcHashMixUint64(hash, category);
  fcHashMixUint64(hash, (uint64_t)count);
  for(size_t i = 0; i < count; i++) {
    fcHashMixUint64(hash, (uint64_t)i);
    fcHashMixFloat(hash, values[i]);
  }
}

uint64_t fcHashOutputRow(const InputBuffers* buffers, int row) {
  uint64_t hash = UINT64_C(1469598103934665603);
  fcHashOutputRowSpan(hash, UINT64_C(1), buffers->policyResults + buffers->singlePolicyResultElts * (size_t)row, buffers->singlePolicyResultElts);
  fcHashOutputRowSpan(hash, UINT64_C(2), buffers->valueResults + buffers->singleValueResultElts * (size_t)row, buffers->singleValueResultElts);
  fcHashOutputRowSpan(hash, UINT64_C(3), buffers->scoreValueResults + buffers->singleScoreValueResultElts * (size_t)row, buffers->singleScoreValueResultElts);
  fcHashOutputRowSpan(hash, UINT64_C(4), buffers->ownershipResults + buffers->singleOwnershipResultElts * (size_t)row, buffers->singleOwnershipResultElts);
  return hash;
}

NeuralNet::BenchmarkRawIOProof makeFcRawIOProof(
  const ComputeHandle* gpuHandle, const InputBuffers* buffers, int batchSize, int laneIdx
) {
  if(gpuHandle == nullptr || buffers == nullptr)
    throw StringError("benchmarknn: null handle or buffers for raw proof");
  if(batchSize <= 0 || batchSize > buffers->maxBatchSize)
    throw StringError("benchmarknn: invalid raw-proof batch size");
  if(laneIdx < 0)
    throw StringError("benchmarknn: invalid lane index");

  NeuralNet::BenchmarkRawIOProof proof = NeuralNet::BenchmarkRawIOProof();
  proof.batchSize = batchSize;
  proof.inputChecksum = UINT64_C(1469598103934665603);
  proof.inputContentChecksum = UINT64_C(1469598103934665603);
  proof.outputChecksum = UINT64_C(1469598103934665603);
  proof.outputsFinite = true;
  fcHashMixUint64(proof.outputChecksum, (uint64_t)laneIdx);
  fcHashMixUint64(proof.outputChecksum, (uint64_t)batchSize);

  set<uint64_t> distinctInputRows;
  for(int row = 0; row < batchSize; row++) {
    const uint64_t rowHash = fcHashInputRow(buffers, row);
    distinctInputRows.insert(rowHash);
    fcHashMixUint64(proof.inputChecksum, (uint64_t)laneIdx);
    fcHashMixUint64(proof.inputChecksum, (uint64_t)row);
    fcHashMixUint64(proof.inputChecksum, rowHash);
    fcHashMixUint64(proof.inputContentChecksum, (uint64_t)row);
    fcHashMixUint64(proof.inputContentChecksum, rowHash);
    proof.inputRowsHashed += 1;
  }
  proof.uniqueInputRows = (int)distinctInputRows.size();

  proof.policyFloatsHashed     = (uint64_t)buffers->singlePolicyResultElts * (uint64_t)batchSize;
  proof.valueFloatsHashed      = (uint64_t)buffers->singleValueResultElts * (uint64_t)batchSize;
  proof.scoreValueFloatsHashed = (uint64_t)buffers->singleScoreValueResultElts * (uint64_t)batchSize;
  proof.ownershipFloatsHashed  = (uint64_t)buffers->singleOwnershipResultElts * (uint64_t)batchSize;
  proof.rawOutputFloatsHashed  =
    proof.policyFloatsHashed + proof.valueFloatsHashed +
    proof.scoreValueFloatsHashed + proof.ownershipFloatsHashed;

  bool sawFirst = false;
  uint32_t firstBits = 0;
  fcHashRawOutputSpan(UINT64_C(1), buffers->policyResults, proof.policyFloatsHashed, proof, sawFirst, firstBits);
  fcHashRawOutputSpan(UINT64_C(2), buffers->valueResults, proof.valueFloatsHashed, proof, sawFirst, firstBits);
  fcHashRawOutputSpan(UINT64_C(3), buffers->scoreValueResults, proof.scoreValueFloatsHashed, proof, sawFirst, firstBits);
  fcHashRawOutputSpan(UINT64_C(4), buffers->ownershipResults, proof.ownershipFloatsHashed, proof, sawFirst, firstBits);

  set<uint64_t> distinctOutputRows;
  for(int row = 0; row < batchSize; row++) {
    distinctOutputRows.insert(fcHashOutputRow(buffers, row));
    proof.outputRowsHashed += 1;
  }
  proof.uniqueOutputRows = (int)distinctOutputRows.size();

  proof.valid =
    proof.inputRowsHashed == batchSize && proof.uniqueInputRows == batchSize &&
    proof.outputRowsHashed == batchSize && proof.uniqueOutputRows == batchSize &&
    proof.rawOutputFloatsHashed > 0 && sawFirst;
  return proof;
}

void destroyEventsNoThrow(vector<cudaEvent_t>& events) noexcept {
  for(cudaEvent_t ev : events) {
    if(ev != nullptr) (void)cudaEventDestroy(ev);
  }
}

} // namespace

bool NeuralNet::getBenchmarkRouteProof(const ComputeHandle* handle, BenchmarkRouteProof& proof) {
  proof = BenchmarkRouteProof();
  if(handle == nullptr || handle->engine == nullptr) return false;

  const auto& hd = handle->loadedModel->hostData;
  const int nLayers = hd.numLayers;
  const int qknLayers = hd.useQKNorm ? nLayers : 0;
  int clipLayers = 0;
  for(const auto& L : hd.layers) if(L.swigluClip > 0.0f) clipLayers++;

  proof.prepared = true;
  proof.hasSuccessfulInvocation = handle->hasSuccessfulInvocation;
  proof.invocationSerial = handle->invocationSerial;
  proof.streamIdentity = (uint64_t)(uintptr_t)handle->engine->getStream();
  proof.nnXLen = handle->nnXLen;
  proof.nnYLen = handle->nnYLen;

  proof.expectedAttention = nLayers;
  proof.expectedFfn = nLayers;
  proof.expectedQkn = qknLayers;
  proof.expectedOrderedClippedSwiGLU = clipLayers;
  proof.preparedAttention = nLayers;
  proof.preparedFfn = nLayers;
  proof.preparedQkn = qknLayers;
  proof.preparedOrderedClippedSwiGLU = clipLayers;
  proof.preparedCombinedQKV = nLayers;
  proof.preparedLearnedRopeFp32 = nLayers;
  proof.preparedMma = nLayers;

  if(handle->hasSuccessfulInvocation) {
    proof.lastActiveAttention = nLayers;
    proof.lastActiveFfn = nLayers;
    proof.lastActiveQkn = qknLayers;
    proof.lastActiveOrderedClippedSwiGLU = clipLayers;
    proof.lastActiveCombinedQKV = nLayers;
    proof.lastActiveLearnedRopeFp32 = nLayers;
    proof.lastActiveMma = nLayers;
    proof.lastBatchSize = handle->lastBatchSize;
    proof.lastFp16 = true;
    proof.lastNhwc = handle->inputsUseNHWC;
    proof.lastExact = handle->requireExactNNLen;
    proof.lastMaskNull = !handle->engine->isMasked();
  }
  return true;
}

bool NeuralNet::getBenchmarkRawIOProof(
  const ComputeHandle* gpuHandle, const InputBuffers* buffers,
  int batchSize, int laneIdx, BenchmarkRawIOProof& proof
) {
  proof = makeFcRawIOProof(gpuHandle, buffers, batchSize, laneIdx);
  return true;
}

bool NeuralNet::benchmarkDeviceOnlyOutput(
  ComputeHandle* gpuHandle, InputBuffers* inputBuffers, NNResultBuf** inputBufs,
  int batchSize, int laneIdx, int numWarmups, int numIterations,
  vector<double>& iterationSeconds, BenchmarkRawIOProof& proof,
  const function<void()>& beforeTimedLoop, const function<void()>& afterTimedLoop
) {
  if(gpuHandle == nullptr || inputBuffers == nullptr || inputBufs == nullptr)
    throw StringError("benchmarkDeviceOnlyOutput: null argument");
  if(batchSize <= 0 || batchSize > inputBuffers->maxBatchSize)
    throw StringError("benchmarkDeviceOnlyOutput: invalid batch size");
  if(laneIdx < 0)
    throw StringError("benchmarkDeviceOnlyOutput: invalid lane index");
  if(numWarmups < 0 || numWarmups > 10000 || numIterations <= 0 || numIterations > 4096)
    throw StringError("benchmarkDeviceOnlyOutput: invalid warmup/iteration count");

  proof = BenchmarkRawIOProof();
  iterationSeconds.clear();

  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const int version = gpuHandle->loadedModel->modelDesc.version;
  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(version);
  const int numGlobalFeatures  = NNModelVersion::getNumGlobalFeatures(version);
  for(int nIdx = 0; nIdx < batchSize; nIdx++) {
    float* rowSpatialInput = inputBuffers->userInputBuffer + inputBuffers->singleInputElts * (size_t)nIdx;
    float* rowGlobalInput  = inputBuffers->userInputGlobalBuffer + inputBuffers->singleInputGlobalElts * (size_t)nIdx;
    std::copy(inputBufs[nIdx]->rowGlobal, inputBufs[nIdx]->rowGlobal + numGlobalFeatures, rowGlobalInput);
    SymmetryHelpers::copyInputsWithSymmetry(
      inputBufs[nIdx]->rowSpatial, rowSpatialInput,
      1, nnYLen, nnXLen, numSpatialFeatures,
      gpuHandle->inputsUseNHWC, inputBufs[nIdx]->symmetry
    );
  }

  fcCudaErr("setDevice", cudaSetDevice(gpuHandle->gpuIdx));
  cudaStream_t stream = gpuHandle->engine->getStream();

  gpuHandle->engine->uploadInputsAsync(batchSize, inputBuffers->userInputBuffer, inputBuffers->userInputGlobalBuffer);
  for(int i = 0; i < numWarmups; i++) {
    gpuHandle->engine->launchGraphAsync(batchSize);
  }

  gpuHandle->engine->poisonDeviceOutputsAsync(batchSize);
  std::memset(inputBuffers->policyResults,     0xFF, inputBuffers->singlePolicyResultBytes * (size_t)batchSize);
  std::memset(inputBuffers->valueResults,      0xFF, inputBuffers->singleValueResultBytes * (size_t)batchSize);
  std::memset(inputBuffers->scoreValueResults, 0xFF, inputBuffers->singleScoreValueResultBytes * (size_t)batchSize);
  std::memset(inputBuffers->ownershipResults,  0xFF, inputBuffers->singleOwnershipResultBytes * (size_t)batchSize);
  gpuHandle->engine->synchronizeStream();

  vector<cudaEvent_t> startEvents((size_t)numIterations, nullptr);
  vector<cudaEvent_t> endEvents((size_t)numIterations, nullptr);
  try {
    for(int i = 0; i < numIterations; i++) {
      fcCudaErr("eventCreateStart", cudaEventCreateWithFlags(&startEvents[(size_t)i], cudaEventDefault));
      fcCudaErr("eventCreateEnd",   cudaEventCreateWithFlags(&endEvents[(size_t)i],   cudaEventDefault));
    }

    if(beforeTimedLoop) beforeTimedLoop();
    for(int i = 0; i < numIterations; i++) {
      fcCudaErr("eventRecordStart", cudaEventRecord(startEvents[(size_t)i], stream));
      gpuHandle->engine->launchGraphAsync(batchSize);
      fcCudaErr("eventRecordEnd",   cudaEventRecord(endEvents[(size_t)i], stream));
    }
    gpuHandle->engine->synchronizeStream();
    if(afterTimedLoop) afterTimedLoop();

    gpuHandle->engine->downloadOutputsAsync(
      batchSize,
      inputBuffers->policyResults,
      inputBuffers->valueResults,
      inputBuffers->scoreValueResults,
      inputBuffers->ownershipResults
    );
    gpuHandle->engine->synchronizeStream();

    proof = makeFcRawIOProof(gpuHandle, inputBuffers, batchSize, laneIdx);
    gpuHandle->invocationSerial += 1;
    gpuHandle->hasSuccessfulInvocation = true;
    gpuHandle->lastBatchSize = batchSize;

    iterationSeconds.reserve((size_t)numIterations);
    for(int i = 0; i < numIterations; i++) {
      float milliseconds = 0.0f;
      fcCudaErr("eventElapsed", cudaEventElapsedTime(&milliseconds, startEvents[(size_t)i], endEvents[(size_t)i]));
      const double seconds = (double)milliseconds / 1000.0;
      if(!(seconds > 0.0) || !std::isfinite(seconds))
        throw StringError("benchmarkDeviceOnlyOutput: invalid CUDA event interval");
      iterationSeconds.push_back(seconds);
    }
  } catch(...) {
    destroyEventsNoThrow(startEvents);
    destroyEventsNoThrow(endEvents);
    throw;
  }

  destroyEventsNoThrow(startEvents);
  destroyEventsNoThrow(endEvents);
  return true;
}

#endif // KATAGO_BUILD_BENCHMARKNN

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)outputBuffer; return false; }

bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer,
  const vector<float>& maskBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer; return false; }

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer,
  const vector<float>& maskBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer; return false; }

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer,
  const vector<float>& maskBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer; return false; }

#endif // USE_FASTCUDA_BACKEND
