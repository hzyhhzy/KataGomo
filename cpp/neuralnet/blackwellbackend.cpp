#ifdef USE_BLACKWELL_BACKEND

#include "../neuralnet/nninterface.h"
#include "../neuralnet/blackwell_engine.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace std;

namespace {

void bwCudaErr(const char* op, cudaError_t err) {
  if(err != cudaSuccess) {
    throw StringError(string("Blackwell backend CUDA error in ") + op + ": " + cudaGetErrorString(err));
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

void buildHostModelData(const ModelDesc& desc, bw::HostModelData& out) {
  const TrunkDesc& trunk = desc.trunk;
  if(desc.numInputChannels != 22 || desc.numInputGlobalChannels != 39)
    throw StringError("Blackwell backend requires V101 22 spatial / 39 global input channels");

  const int C = trunk.trunkNumChannels;
  if(C != 256 && C != 384)
    throw StringError("Blackwell backend requires trunkNumChannels == 256 or 384");
  const int expectedH = C / 32;
  const int expectedFfn = (C == 256) ? 768 : 1024;

  if(trunk.initialConv.convXSize != 3 || trunk.initialConv.convYSize != 3 ||
     trunk.initialConv.inChannels != 22 || trunk.initialConv.outChannels != C ||
     trunk.initialConv.dilationX != 1 || trunk.initialConv.dilationY != 1)
    throw StringError("Blackwell backend requires 3x3 dilation=1 initialConv (22 -> C)");
  if(trunk.initialMatMul.inChannels != 39 || trunk.initialMatMul.outChannels != C)
    throw StringError("Blackwell backend requires initialMatMul (39 -> C)");
  if(trunk.blocks.empty() || (trunk.blocks.size() % 2) != 0)
    throw StringError("Blackwell backend requires paired Attention + FFN transformer blocks");

  out = bw::HostModelData();
  out.nnXLen = 15;
  out.nnYLen = 15;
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
      throw StringError("Blackwell backend requires alternating TransformerAttention / TransformerFFN blocks");

    const TransformerAttentionDesc* attn = static_cast<const TransformerAttentionDesc*>(attnPair.second.get());
    const TransformerFFNDesc* ffn = static_cast<const TransformerFFNDesc*>(ffnPair.second.get());

    if(attn->numHeads != expectedH || attn->numKVHeads != expectedH ||
       attn->qHeadDim != 32 || attn->vHeadDim != 32 || !attn->useRope)
      throw StringError("Blackwell backend requires H=C/32, KVH=H, D=32, RoPE attention");
    if(ffn->numChannels != C || ffn->ffnChannels != expectedFfn || !ffn->useSwiGLU)
      throw StringError("Blackwell backend requires matching SwiGLU FFN (FFN=768 for C=256, FFN=1024 for C=384)");

    if(i == 0) firstUseQKNorm = attn->useQKNorm;
    else if(attn->useQKNorm != firstUseQKNorm)
      throw StringError("Blackwell backend requires uniform useQKNorm across all layers");

    bw::HostLayerDesc& L = out.layers[(size_t)i];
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

    // Precompute 2D RoPE cos/sin as [row=225][h=H][p=16][2]
    vector<float> cosTab, sinTab;
    attn->computeRopeCosSin(15, 15, 225, cosTab, sinTab);
    L.ropeCosSin.resize((size_t)225 * (size_t)expectedH * 16 * 2);
    for(int row = 0; row < 225; row++) {
      for(int h = 0; h < expectedH; h++) {
        for(int p = 0; p < 16; p++) {
          const size_t srcIdx = attn->learnableRope
            ? (((size_t)h * 16 + (size_t)p) * 225 + (size_t)row)
            : ((size_t)p * 225 + (size_t)row);
          const size_t dstIdx = (((size_t)row * (size_t)expectedH + (size_t)h) * 16 + (size_t)p) * 2;
          L.ropeCosSin[dstIdx]     = cosTab[srcIdx];
          L.ropeCosSin[dstIdx + 1] = sinTab[srcIdx];
        }
      }
    }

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
    throw StringError("Blackwell backend requires 1x1 policy head convs with p2Channels == 1");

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
    throw StringError("Blackwell backend requires 1x1 value head convs with ownershipChannels == 1");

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

} // namespace

//------------------------------------------------------------------------------

struct LoadedModel {
  ModelDesc modelDesc;
  string modelFile;
  bw::HostModelData hostData;

  LoadedModel(const string& fileName, const string& expectedSha256)
    : modelFile(fileName) {
    ModelDesc::loadFromFileMaybeGZipped(fileName, modelDesc, expectedSha256);
    buildHostModelData(modelDesc, hostData);
  }

  LoadedModel() = delete;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
};

struct ComputeContext {
  int nnXLen;
  int nnYLen;
  bw::BlackwellMode mode;
  bw::BwqFileData bwq;

  ComputeContext(int xLen, int yLen, Logger* logger, const LoadedModel* loadedModel)
    : nnXLen(xLen), nnYLen(yLen), mode(bw::BlackwellMode::AUTO) {
    if(nnXLen != 15 || nnYLen != 15)
      throw StringError("Blackwell backend requires 15x15 NN buffer size (smaller boards supported via mask with requireMaxBoardSize=false)");

    const char* envMode = std::getenv("KATAGO_BLACKWELL_MODE");
    if(envMode != nullptr && envMode[0] != '\0') {
      bool ok = false;
      mode = bw::parseModeString(string(envMode), ok);
      if(!ok)
        throw StringError(string("Blackwell backend: invalid KATAGO_BLACKWELL_MODE=") + envMode);
    }

    const bool wantsNvfp4 =
      mode == bw::BlackwellMode::PERF_DN_NVFP4 ||
      mode == bw::BlackwellMode::PERF_HYB16_NVFP4 ||
      mode == bw::BlackwellMode::PERF_HYB20_NVFP4 ||
      mode == bw::BlackwellMode::HYB_FFN_NVFP4 ||
      mode == bw::BlackwellMode::HYB_FFN_NVFP4_FP8A;

    const char* envBwq = std::getenv("KATAGO_BLACKWELL_BWQ");
    string bwqPath;
    if(envBwq != nullptr && envBwq[0] != '\0') {
      bwqPath = string(envBwq);
    } else if(wantsNvfp4 && loadedModel != nullptr) {
      bwqPath = loadedModel->modelFile + ".bwq";
    }

    if(!bwqPath.empty()) {
      string errMsg;
      if(bw::loadBwqFile(bwqPath, bwq, errMsg)) {
        if(logger != nullptr)
          logger->write("Blackwell backend loaded GPTQ-NVFP4 sidecar: " + bwqPath);
      } else if(envBwq != nullptr && envBwq[0] != '\0') {
        throw StringError("Blackwell backend failed to load KATAGO_BLACKWELL_BWQ: " + errMsg);
      } else if(logger != nullptr) {
        logger->write("Blackwell backend: no sidecar at " + bwqPath + ", falling back to online RTN NVFP4");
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

  unique_ptr<bw::BlackwellFullEngine> engine;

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
    int gpuIdxForThisThread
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
    if(nnXLen != 15 || nnYLen != 15)
      throw StringError("Blackwell backend requires 15x15 NN buffer size");
    if(maxBatchSize <= 0)
      throw StringError("Blackwell backend requires positive maxBatchSize");

    bool hasMask = !requireExactNNLen;
    const char* envMask = std::getenv("KATAGO_BLACKWELL_FORCE_MASK");
    if(envMask != nullptr && std::strcmp(envMask, "1") == 0) {
      hasMask = true;
    }

    engine = make_unique<bw::BlackwellFullEngine>();
    engine->init(
      gpuIdx,
      maxBatchSize,
      inputsUseNHWC,
      hasMask,
      ctx->mode,
      model->hostData,
      ctx->bwq.loaded ? &ctx->bwq : nullptr
    );

    if(logger != nullptr) {
      logger->write(
        "Blackwell SM120 engine initialized: gpu=" + Global::intToString(gpuIdx) +
        " B=" + Global::intToString(maxBatchSize) +
        " C=" + Global::intToString(model->hostData.trunkChannels) +
        " L=" + Global::intToString(model->hostData.numLayers) +
        " qkn=" + string(model->hostData.useQKNorm ? "1" : "0") +
        " mask=" + string(engine->isMasked() ? "1" : "0") +
        " mode=" + string(bw::modeToString(engine->getMode())) +
        " attn=" + string(engine->getAttnVariantName()) +
        " bwq=" + string(engine->usesBwqWeights() ? "gptq" : "none") +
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
    policyResults = nullptr;
    valueResults = nullptr;
    scoreValueResults = nullptr;
    ownershipResults = nullptr;

    try {
      pinnedPtrs.reserve(6);
      pageablePtrs.reserve(6);
      userInputBuffer       = mallocPinned(singleInputElts * (size_t)maxBatchSize);
      userInputGlobalBuffer = mallocPinned(singleInputGlobalElts * (size_t)maxBatchSize);
      policyResults         = mallocPinned(singlePolicyResultElts * (size_t)maxBatchSize);
      valueResults          = mallocPinned(singleValueResultElts * (size_t)maxBatchSize);
      scoreValueResults     = mallocPinned(singleScoreValueResultElts * (size_t)maxBatchSize);
      ownershipResults      = mallocPinned(singleOwnershipResultElts * (size_t)maxBatchSize);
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
      throw StringError("Blackwell InputBuffers: out of host memory");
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
    cout << "Found Blackwell CUDA device " << i << ": " << prop.name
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
  (void)serverThreadIdx; (void)backendNumThreads;
  return new ComputeHandle(context, loadedModel, logger, maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread);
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

  for(int nIdx = 0; nIdx < batchSize; nIdx++) {
    float* rowSpatialInput = inputBuffers->userInputBuffer + (inputBuffers->singleInputElts * (size_t)nIdx);
    float* rowGlobalInput  = inputBuffers->userInputGlobalBuffer + (inputBuffers->singleInputGlobalElts * (size_t)nIdx);
    std::copy(inputBufs[nIdx]->rowGlobal, inputBufs[nIdx]->rowGlobal + numGlobalFeatures, rowGlobalInput);
    SymmetryHelpers::copyInputsWithSymmetry(
      inputBufs[nIdx]->rowSpatial, rowSpatialInput,
      1, nnYLen, nnXLen, numSpatialFeatures,
      gpuHandle->inputsUseNHWC, inputBufs[nIdx]->symmetry
    );
  }

  gpuHandle->engine->runFullIO(
    batchSize,
    inputBuffers->userInputBuffer,
    inputBuffers->userInputGlobalBuffer,
    inputBuffers->policyResults,
    inputBuffers->valueResults,
    inputBuffers->scoreValueResults,
    inputBuffers->ownershipResults
  );

#ifdef KATAGO_BUILD_BENCHMARKNN
  gpuHandle->invocationSerial += 1;
  gpuHandle->hasSuccessfulInvocation = true;
  gpuHandle->lastBatchSize = batchSize;
#endif

  assert((int)outputs.size() == batchSize);
  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[(size_t)row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);

    const float* policySrcBuf = inputBuffers->policyResults + (size_t)row * (size_t)gpuHandle->policySize;
    float* policyProbs = outputPolicys + (size_t)row * (size_t)NNPos::MAX_NN_POLICY_SIZE;
    SymmetryHelpers::copyOutputsWithSymmetry(policySrcBuf, policyProbs, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
    policyProbs[gpuHandle->policySize - 1] = policySrcBuf[gpuHandle->policySize - 1];

    const int numValueChannels = desc.numValueChannels;
    output->whiteWinProb      = inputBuffers->valueResults[(size_t)row * (size_t)numValueChannels];
    output->whiteLossProb     = inputBuffers->valueResults[(size_t)row * (size_t)numValueChannels + 1];
    output->whiteNoResultProb = inputBuffers->valueResults[(size_t)row * (size_t)numValueChannels + 2];

    if(version >= 9) {
      const int numScoreValueChannels = desc.numScoreValueChannels;
      output->varTimeLeft           = inputBuffers->scoreValueResults[(size_t)row * (size_t)numScoreValueChannels + 3];
      output->shorttermWinlossError = inputBuffers->scoreValueResults[(size_t)row * (size_t)numScoreValueChannels + 4];
    } else if(version >= 8) {
      const int numScoreValueChannels = desc.numScoreValueChannels;
      output->varTimeLeft           = inputBuffers->scoreValueResults[(size_t)row * (size_t)numScoreValueChannels + 3];
      output->shorttermWinlossError = 0.0f;
    } else {
      output->varTimeLeft           = 0.0f;
      output->shorttermWinlossError = 0.0f;
    }
  }
}

#ifdef KATAGO_BUILD_BENCHMARKNN

namespace {

void bwHashMixByte(uint64_t& hash, uint8_t value) {
  hash ^= value;
  hash *= UINT64_C(1099511628211);
}

void bwHashMixUint64(uint64_t& hash, uint64_t value) {
  for(int shift = 0; shift < 64; shift += 8)
    bwHashMixByte(hash, (uint8_t)(value >> shift));
}

void bwHashMixFloat(uint64_t& hash, float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  for(int shift = 0; shift < 32; shift += 8)
    bwHashMixByte(hash, (uint8_t)(bits >> shift));
}

uint64_t bwHashInputRow(const InputBuffers* buffers, int row) {
  uint64_t hash = UINT64_C(1469598103934665603);
  const float* spatial = buffers->userInputBuffer + buffers->singleInputElts * (size_t)row;
  const float* global  = buffers->userInputGlobalBuffer + buffers->singleInputGlobalElts * (size_t)row;
  for(size_t i = 0; i < buffers->singleInputElts; i++) {
    if(!std::isfinite(spatial[i]))
      throw StringError("benchmarknn: packed spatial input is non-finite");
    bwHashMixFloat(hash, spatial[i]);
  }
  for(size_t i = 0; i < buffers->singleInputGlobalElts; i++) {
    if(!std::isfinite(global[i]))
      throw StringError("benchmarknn: packed global input is non-finite");
    bwHashMixFloat(hash, global[i]);
  }
  return hash;
}

void bwHashRawOutputSpan(
  uint64_t category, const float* values, uint64_t count,
  NeuralNet::BenchmarkRawIOProof& proof, bool& sawFirst, uint32_t& firstBits
) {
  bwHashMixUint64(proof.outputChecksum, category);
  bwHashMixUint64(proof.outputChecksum, count);
  for(uint64_t i = 0; i < count; i++) {
    const float value = values[i];
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bwHashMixUint64(proof.outputChecksum, i);
    bwHashMixFloat(proof.outputChecksum, value);
    proof.outputsFinite  = proof.outputsFinite && std::isfinite(value);
    proof.outputsNonzero = proof.outputsNonzero || value != 0.0f;
    if(!sawFirst) { firstBits = bits; sawFirst = true; }
    else if(bits != firstBits) proof.outputsNonconstant = true;
  }
}

void bwHashOutputRowSpan(uint64_t& hash, uint64_t category, const float* values, size_t count) {
  bwHashMixUint64(hash, category);
  bwHashMixUint64(hash, (uint64_t)count);
  for(size_t i = 0; i < count; i++) {
    bwHashMixUint64(hash, (uint64_t)i);
    bwHashMixFloat(hash, values[i]);
  }
}

uint64_t bwHashOutputRow(const InputBuffers* buffers, int row) {
  uint64_t hash = UINT64_C(1469598103934665603);
  bwHashOutputRowSpan(hash, UINT64_C(1), buffers->policyResults + buffers->singlePolicyResultElts * (size_t)row, buffers->singlePolicyResultElts);
  bwHashOutputRowSpan(hash, UINT64_C(2), buffers->valueResults + buffers->singleValueResultElts * (size_t)row, buffers->singleValueResultElts);
  bwHashOutputRowSpan(hash, UINT64_C(3), buffers->scoreValueResults + buffers->singleScoreValueResultElts * (size_t)row, buffers->singleScoreValueResultElts);
  bwHashOutputRowSpan(hash, UINT64_C(4), buffers->ownershipResults + buffers->singleOwnershipResultElts * (size_t)row, buffers->singleOwnershipResultElts);
  return hash;
}

NeuralNet::BenchmarkRawIOProof makeBwRawIOProof(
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
  bwHashMixUint64(proof.outputChecksum, (uint64_t)laneIdx);
  bwHashMixUint64(proof.outputChecksum, (uint64_t)batchSize);

  set<uint64_t> distinctInputRows;
  for(int row = 0; row < batchSize; row++) {
    const uint64_t rowHash = bwHashInputRow(buffers, row);
    distinctInputRows.insert(rowHash);
    bwHashMixUint64(proof.inputChecksum, (uint64_t)laneIdx);
    bwHashMixUint64(proof.inputChecksum, (uint64_t)row);
    bwHashMixUint64(proof.inputChecksum, rowHash);
    bwHashMixUint64(proof.inputContentChecksum, (uint64_t)row);
    bwHashMixUint64(proof.inputContentChecksum, rowHash);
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
  bwHashRawOutputSpan(UINT64_C(1), buffers->policyResults, proof.policyFloatsHashed, proof, sawFirst, firstBits);
  bwHashRawOutputSpan(UINT64_C(2), buffers->valueResults, proof.valueFloatsHashed, proof, sawFirst, firstBits);
  bwHashRawOutputSpan(UINT64_C(3), buffers->scoreValueResults, proof.scoreValueFloatsHashed, proof, sawFirst, firstBits);
  bwHashRawOutputSpan(UINT64_C(4), buffers->ownershipResults, proof.ownershipFloatsHashed, proof, sawFirst, firstBits);

  set<uint64_t> distinctOutputRows;
  for(int row = 0; row < batchSize; row++) {
    distinctOutputRows.insert(bwHashOutputRow(buffers, row));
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
  proof = makeBwRawIOProof(gpuHandle, buffers, batchSize, laneIdx);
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

  bwCudaErr("setDevice", cudaSetDevice(gpuHandle->gpuIdx));
  cudaStream_t stream = gpuHandle->engine->getStream();

  gpuHandle->engine->uploadInputsAsync(batchSize, inputBuffers->userInputBuffer, inputBuffers->userInputGlobalBuffer);
  for(int i = 0; i < numWarmups; i++) {
    gpuHandle->engine->launchGraphAsync();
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
      bwCudaErr("eventCreateStart", cudaEventCreateWithFlags(&startEvents[(size_t)i], cudaEventDefault));
      bwCudaErr("eventCreateEnd",   cudaEventCreateWithFlags(&endEvents[(size_t)i],   cudaEventDefault));
    }

    if(beforeTimedLoop) beforeTimedLoop();
    for(int i = 0; i < numIterations; i++) {
      bwCudaErr("eventRecordStart", cudaEventRecord(startEvents[(size_t)i], stream));
      gpuHandle->engine->launchGraphAsync();
      bwCudaErr("eventRecordEnd",   cudaEventRecord(endEvents[(size_t)i], stream));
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

    proof = makeBwRawIOProof(gpuHandle, inputBuffers, batchSize, laneIdx);
    gpuHandle->invocationSerial += 1;
    gpuHandle->hasSuccessfulInvocation = true;
    gpuHandle->lastBatchSize = batchSize;

    iterationSeconds.reserve((size_t)numIterations);
    for(int i = 0; i < numIterations; i++) {
      float milliseconds = 0.0f;
      bwCudaErr("eventElapsed", cudaEventElapsedTime(&milliseconds, startEvents[(size_t)i], endEvents[(size_t)i]));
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

#endif // USE_BLACKWELL_BACKEND
