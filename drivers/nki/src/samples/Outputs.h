// The outputs' files: <dir>/<name>.bin holds every simulated sample's output, in sample order.
// <dir>/draws.bin lists each sample's input-set index, a little-endian uint32 each.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "accelerator/Accelerator.h"
#include "trace/Kernel.h"

namespace nki {

// One sample's output bytes; refuses an output named draws or naming no allocation.
uint64_t outputBytes(const Accelerator &accelerator, const std::vector<Output> &outputs,
                     const std::string &dir);
// Writes batchIndex's outputs as sample number sample of each <dir>/<name>.bin, in order from 0.
void storeOutputs(const Accelerator &accelerator, const std::vector<Output> &outputs,
                  uint32_t batchIndex, size_t sample, const std::string &dir);
// Writes each sample's input-set index to <dir>/draws.bin.
void storeDraws(const std::vector<uint32_t> &draws, const std::string &dir);

} // namespace nki
