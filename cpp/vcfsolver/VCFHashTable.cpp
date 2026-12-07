#include "VCFHashTable.h"

VCFHashTable::VCFHashTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo) {
  (void)mutexPoolSizePowerOfTwo;
  tableSize = ((uint64_t)1) << sizePowerOfTwo;
  tableMask = tableSize - 1;
  entries = new Entry[tableSize];
}

VCFHashTable::~VCFHashTable() {
  delete[] entries;
}
