// The M input sets: each input allocation's file holds its tensor of each, back to back.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "accelerator/Accelerator.h"
#include "trace/Kernel.h"

namespace nki {

class Inputs {
public:
  // dir holds each input's <name>.bin.
  explicit Inputs(std::string dir);

  // Adds an input allocation; refuses one off hbm, or a file other than M whole tensors.
  void add(const Alloc &alloc);
  // M, 1 before the first input.
  uint32_t inputSets() const;
  // Zeroes batchIndex's part of each host copy, then loads input set s into it.
  void load(Accelerator &accelerator, uint32_t batchIndex, uint32_t s) const;

private:
  std::string dir_;
  std::vector<Alloc> allocs_;
  uint32_t inputSets_ = 1; // M
};

} // namespace nki
