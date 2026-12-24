#ifndef NEURALNET_FASTCUDA_PACKED_H_
#define NEURALNET_FASTCUDA_PACKED_H_

#include "fastcuda_engine.h"
#include <memory>

namespace fc {

// The stem, mask packing, heads, I/O and CUDA Graph belong to the parent
// engine. The trunk borrows its scratch buffers for the graph's lifetime.
struct PackedBuffers {
  void* hidden;
  void* scratch;
  uint8_t* quant;
  float* rowScales;
  float* groupScales;
  uint32_t* maskBits;
};

class PackedTrunk {
 public:
  virtual ~PackedTrunk() = default;
  virtual void enqueue(int batch, cudaStream_t stream) const = 0;
  virtual int attentionVariant() const = 0;
  virtual const char* attentionName() const = 0;
};

std::shared_ptr<PackedTrunk> makePackedTrunk(
  int gpu, int sm, int boardLen, int batch, int paddedRows, bool masked, bool multiStream,
  const HostModelData& model, const std::vector<std::vector<float>>& rope,
  PackedBuffers buffers, cudaStream_t stream
);

}
#endif
