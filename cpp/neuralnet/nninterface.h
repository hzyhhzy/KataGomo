#ifndef NEURALNET_NNINTERFACE_H_
#define NEURALNET_NNINTERFACE_H_

#include "../core/global.h"
#include "../core/commontypes.h"
#include "../core/hash.h"
#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"

#ifdef KATAGO_BUILD_BENCHMARKNN
#include <functional>
#endif

//Defined in nneval.h
struct NNResultBuf;

// A handle to cross-thread cross-gpu initialization state.
// Create one of these per process, although creating more is fine.
struct ComputeContext;

// A handle to the local compute backend. Not thread-safe, each handle should
// only be used by one thread.
struct ComputeHandle;

// The interface for the input buffers for the neural network. The MCTS code
// uses this interface to pass data into the neural network for computation.
struct InputBuffers;

// A handle to the loaded neural network model.
struct LoadedModel;

#ifdef KATAGO_BUILD_NNRAWGATE
// Test-only host views of the raw per-row head tensors from the most recent
// getOutput call. Storage remains owned by InputBuffers and is overwritten by
// the next call using the same buffers.
struct RawNNGateOutputs {
  const float* policy;
  const float* value;
  const float* scoreValue;
  const float* ownership;
  size_t policyElts;
  size_t valueElts;
  size_t scoreValueElts;
  size_t ownershipElts;
};
#endif

// Generic interface to neural net inference.
// There is a single CUDA backend.
namespace NeuralNet {
  // Call globalInitialize() once upon program startup to construct the net.
  void globalInitialize();
  // Call globalCleanup() at program termination.
  void globalCleanup();

  //Print available backend devices
  void printDevices();

  // Model I/O -----------------------------------------------------------------

#ifdef USE_FASTCUDA_BACKEND
  void setFastCudaTuning(LoadedModel* model, int mode, const std::string& home, Logger* logger, bool useCudaGraphs = false);
#endif
  LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256);
  void freeLoadedModel(LoadedModel* loadedModel);

  std::string getModelName(const LoadedModel* loadedModel);
  int getModelVersion(const LoadedModel* loadedModel);

  //Return the "nearest" supported ruleset to desiredRules by this model.
  //Fills supported with true if desiredRules itself was exactly supported, false if some modifications had to be made.
  Rules getSupportedRules(const LoadedModel* loadedModel, const Rules& desiredRules, bool& supported);

  const ModelDesc& getModelDesc(const LoadedModel* loadedModel);
  // Context -------------------------------------------------------------------

  ComputeContext* createComputeContext(
    //The indices of all gpus that this context will be used for.
    //-1 as an entry indicates to select a default
    const std::vector<int>& gpuIdxs,
    Logger* logger,
    int nnXLen,
    int nnYLen,
    const std::string& openCLTunerFile,
    const std::string& homeDataDirOverride,
    bool openCLReTunePerBoardSize,
    enabled_t useFP16Mode,
    enabled_t useNHWCMode,
    bool useINT8,
    const LoadedModel* loadedModel
  );
  //A ComputeContext should NOT be freed until all ComputeHandles created using it have also been freed.
  void freeComputeContext(ComputeContext* computeContext);

  // Compute Handle -----------------------------------------------------------------

  // Any given thread should only ever create one of these at a time.
  // When using the CUDA backend, will mutably set the GPU that this thread is
  // associated with to the specified index. If logger is specified, may output
  // some info messages to it. If requireExactNNLen is true, the backend is
  // allowed to assume that all boards to evaluate will be of size exactly equal
  // to (nnXLen,nnYLen) rather than smaller, and skip any masking operations.
  // gpuIdxForThisThread == -1 indicates to select a default GPU.
  // backendNumThreads keeps its historical CPU-backend meaning. For CUDA,
  // NNEvaluator passes the exact number of server threads mapped to this same
  // normalized physical GPU so fixed-concurrency providers can fail closed.
  ComputeHandle* createComputeHandle(
    ComputeContext* context,
    const LoadedModel* loadedModel,
    Logger* logger,
    int maxBatchSize,
    bool requireExactNNLen,
    bool inputsUseNHWC,
    int gpuIdxForThisThread,
    int serverThreadIdx,
    int backendNumThreads
  );
  void freeComputeHandle(ComputeHandle* computeHandle);

  bool isUsingFP16(const ComputeHandle* computeHandle);

#ifdef KATAGO_BUILD_BENCHMARKNN
  // Structured CUDA route proof for benchmark/harness assertions. Static
  // prepared fields describe the fully constructed model, while lastActive*
  // is published as one per-handle snapshot (from the caller's single handle-owning thread)
  // only after an entire Model::apply succeeds through the value head.
  struct BenchmarkRouteProof {
    bool prepared;
    bool hasSuccessfulInvocation;
    uint64_t invocationSerial;
    uint64_t streamIdentity;
    int nnXLen;
    int nnYLen;

    int expectedAttention;
    int expectedFfn;
    int expectedQkn;
    int expectedOrderedClippedSwiGLU;
    int preparedAttention;
    int preparedFfn;
    int preparedQkn;
    int preparedOrderedClippedSwiGLU;
    int preparedCombinedQKV;
    int preparedLearnedRopeFp32;
    int preparedFixedRope;
    int preparedMma;
    int preparedScalar;
    int preparedPlanar;
    int preparedCudnn;
    int preparedFallback;

    int lastActiveAttention;
    int lastActiveFfn;
    int lastActiveQkn;
    int lastActiveOrderedClippedSwiGLU;
    int lastActiveCombinedQKV;
    int lastActiveLearnedRopeFp32;
    int lastActiveFixedRope;
    int lastActiveMma;
    int lastActiveScalar;
    int lastActivePlanar;
    int lastActiveCudnn;
    int lastActiveFallback;
    int lastBatchSize;
    bool lastFp16;
    bool lastNhwc;
    bool lastExact;
    bool lastMaskNull;
  };

  // Exact host-side identity and raw-output proof for the final successful
  // benchmark invocation. The output checksum covers every float copied from
  // policy, value, score-value, and ownership device buffers.
  struct BenchmarkRawIOProof {
    bool valid;
    int batchSize;
    int inputRowsHashed;
    int uniqueInputRows;
    uint64_t inputChecksum;
    uint64_t inputContentChecksum;
    uint64_t outputChecksum;
    uint64_t rawOutputFloatsHashed;
    uint64_t policyFloatsHashed;
    uint64_t valueFloatsHashed;
    uint64_t scoreValueFloatsHashed;
    uint64_t ownershipFloatsHashed;
    bool outputsFinite;
    bool outputsNonzero;
    bool outputsNonconstant;
    int outputRowsHashed;
    int uniqueOutputRows;
  };

  bool getBenchmarkRouteProof(const ComputeHandle* computeHandle, BenchmarkRouteProof& proof);
#endif

  //Input Buffers ---------------------------------------------------------------

  InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen);
  void freeInputBuffers(InputBuffers* buffers);

  //The neural net takes in 2 tensors as input.
  //One of them ("spatial") is 3-dimensional per-batch-element (4-dimensional including the batch dimension N),
  //containing floats for the the values of different features (C) across the space of the board (H,W),
  //such as placement of stones and prior move locations.
  //The other ("global") is 1-dimensional per-batch-element containing floats for features that are
  //global to the board state, such as game rules and komi.

  //Perform Neural Net Evals ---------------------------------------------------------

  // Preconditions:
  // buffers inputBufs[nIdx]->{rowSpatial,rowGlobal} have been filled with input data for all values of nIdx in [0,numBatchEltsFilled-1]
  // outputs has length numBatchEltsFilled containing allocated but possibly-uninitialized NNOutput structs.

  // Result: mutably writes the results of the numBatchEltsFilled many parallel neural net evaluations
  // into the NNOutput structs.
  // All outputs are in logits - all final activation functions softmax, tanh, etc. are NOT applied.
  void getOutput(
    ComputeHandle* computeHandle,
    InputBuffers* buffers,
    int numBatchEltsFilled,
    NNResultBuf** inputBufs,
    std::vector<NNOutput*>& outputs,
    float* outputPolicys
  );

#ifdef KATAGO_BUILD_NNRAWGATE
  void getRawNNGateOutputs(const InputBuffers* buffers, RawNNGateOutputs& out);
#endif

#ifdef KATAGO_BUILD_BENCHMARKNN
  // Hashes the exact packed inputs and raw host outputs left by the immediately
  // preceding full-I/O getOutput call. It does not run another inference.
  bool getBenchmarkRawIOProof(
    const ComputeHandle* computeHandle,
    const InputBuffers* buffers,
    int batchSize,
    int laneIdx,
    BenchmarkRawIOProof& proof
  );

  // Packs and uploads inputs once, performs untimed warmup and a timed
  // device-only loop, then directly copies and hashes the final timed outputs.
  // The callbacks delimit the common multi-handle wall interval; output D2H
  // and hashing occur after that interval on the same handle stream.
  bool benchmarkDeviceOnlyOutput(
    ComputeHandle* computeHandle,
    InputBuffers* buffers,
    NNResultBuf** inputBufs,
    int batchSize,
    int laneIdx,
    int numWarmups,
    int numIterations,
    std::vector<double>& iterationSeconds,
    BenchmarkRawIOProof& proof,
    const std::function<void()>& beforeTimedLoop,
    const std::function<void()>& afterTimedLoop
  );
#endif


  //FOR TESTING -----------------------------------------------------------------------
  //For all of the below, the input buffers must have exactly the size expected of the input for the operation.
  //If useNHWC, assumes inputBuffer and outputBuffer are NHWC format, else assumes NCHW format.

  //If the operation is implemented for testing, a backend should return true and evaluate the
  //specific operation on the input buffer, resizing the output buffer and writing the result.
  //If it is not implemented, backend should return false.

  bool testEvaluateConv(
    const ConvLayerDesc* desc,
    int batchSize,
    int nnXLen,
    int nnYLen,
    bool useFP16,
    bool useNHWC,
    const std::vector<float>& inputBuffer,
    std::vector<float>& outputBuffer
  );

  //Mask should be in 'NHW' format (no "C" channel).
  bool testEvaluateBatchNorm(
    const BatchNormLayerDesc* desc,
    int batchSize,
    int nnXLen,
    int nnYLen,
    bool useFP16,
    bool useNHWC,
    const std::vector<float>& inputBuffer,
    const std::vector<float>& maskBuffer,
    std::vector<float>& outputBuffer
  );

  bool testEvaluateResidualBlock(
    const ResidualBlockDesc* desc,
    int batchSize,
    int nnXLen,
    int nnYLen,
    bool useFP16,
    bool useNHWC,
    const std::vector<float>& inputBuffer,
    const std::vector<float>& maskBuffer,
    std::vector<float>& outputBuffer
  );

  bool testEvaluateGlobalPoolingResidualBlock(
    const GlobalPoolingResidualBlockDesc* desc,
    int batchSize,
    int nnXLen,
    int nnYLen,
    bool useFP16,
    bool useNHWC,
    const std::vector<float>& inputBuffer,
    const std::vector<float>& maskBuffer,
    std::vector<float>& outputBuffer
  );

}  // namespace NeuralNet


#endif  // NEURALNET_NNINTERFACE_H_
