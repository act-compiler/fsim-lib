// The NKI side of fsim's batch loop: each sample's input set in, its outputs out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "fsim/batch_loop.h"
#include "fsim/pipeline.h"
#include "fsim/tensor.h"
#include "samples/Inputs.h"

namespace nki {

class Driver;

// nki::Driver in full: the base's Driver shadows it.
class Samples : public fsim::BatchLoop::Driver {
public:
  // The driver outlives it; inputs and outputs are the case's directories.
  Samples(nki::Driver &driver, std::string inputs, std::string outputs);

  void trace(const std::function<fsim::Pipeline &()> &upload) override;
  std::vector<fsim::Tensor> state() override;
  uint32_t input_sets() const override;
  void hold(uint32_t batchSize) override;
  void load(uint32_t batchIndex, uint32_t inputSet) override;
  uint64_t output_bytes() const override;
  void store(uint32_t batchIndex, size_t sample, uint32_t inputSet) override;

private:
  nki::Driver &driver_;
  std::string outputs_;
  Inputs inputs_;
};

} // namespace nki
