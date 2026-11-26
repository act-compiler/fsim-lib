#include "samples/Samples.h"

#include <stdexcept>
#include <utility>

#include "Driver.h"
#include "samples/Outputs.h"

namespace nki {

Samples::Samples(nki::Driver &driver, std::string inputs, std::string outputs)
    : driver_(driver), outputs_(std::move(outputs)), inputs_(std::move(inputs)) {
}

void Samples::trace(const std::function<fsim::Pipeline &()> &upload) {
  driver_.trace([&](const Alloc &alloc) { inputs_.add(alloc); }, upload);
}

std::vector<fsim::Tensor> Samples::state() {
  return driver_.state();
}

uint32_t Samples::input_sets() const {
  return inputs_.inputSets();
}

void Samples::hold(uint32_t batchSize) {
  driver_.accelerator().hold(batchSize);
}

void Samples::load(uint32_t batchIndex, uint32_t inputSet) {
  inputs_.load(driver_.accelerator(), batchIndex, inputSet);
}

uint64_t Samples::output_bytes() const {
  return outputBytes(driver_.accelerator(), driver_.outputs(), outputs_);
}

void Samples::store(uint32_t batchIndex, size_t sample, uint32_t inputSet) {
  const Accelerator &accelerator = driver_.accelerator();
  // The sync handed back the sample's oob flag with its outputs.
  if (accelerator.oob[batchIndex])
    throw std::runtime_error("a run-time offset left its allocation in sample " +
                             std::to_string(sample) + " (input set " + std::to_string(inputSet) +
                             ")");
  storeOutputs(accelerator, driver_.outputs(), batchIndex, sample, outputs_);
}

} // namespace nki
