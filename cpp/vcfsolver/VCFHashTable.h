#pragma once
#include <atomic>
#include <cstdint>
#include "../core/hash.h"

class VCFHashTable {
  struct Entry {
    std::atomic<uint64_t> key0;
    std::atomic<uint64_t> key1;
    std::atomic<int64_t> result;
    Entry():key0(0),key1(0),result(0){}
    ~Entry(){}
  };

  Entry* entries;
  uint64_t tableSize;
  uint64_t tableMask;

public:
  VCFHashTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo);
  ~VCFHashTable();

  VCFHashTable(const VCFHashTable& other) = delete;
  VCFHashTable& operator=(const VCFHashTable& other) = delete;

  //Lock-free XOR-verified transposition table lookup/store.
  inline int64_t get(Hash128 hash) const {
    uint64_t idx = hash.hash0 & tableMask;
    const Entry& entry = entries[idx];
    int64_t res = entry.result.load(std::memory_order_relaxed);
    uint64_t r = static_cast<uint64_t>(res);
    uint64_t r2 = (r << 32) | (r >> 32);
    uint64_t k0 = entry.key0.load(std::memory_order_relaxed);
    uint64_t k1 = entry.key1.load(std::memory_order_relaxed);
    if((k0 ^ r) == hash.hash0 && (k1 ^ r2) == hash.hash1)
      return res;
    return 0;
  }

  inline void set(Hash128 hash, int64_t result) {
    uint64_t idx = hash.hash0 & tableMask;
    Entry& entry = entries[idx];
    uint64_t r = static_cast<uint64_t>(result);
    uint64_t r2 = (r << 32) | (r >> 32);
    entry.key0.store(hash.hash0 ^ r, std::memory_order_relaxed);
    entry.key1.store(hash.hash1 ^ r2, std::memory_order_relaxed);
    entry.result.store(result, std::memory_order_relaxed);
  }
};
