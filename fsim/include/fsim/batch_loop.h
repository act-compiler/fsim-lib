// The batch loop: Pipeline::num_samples() samples in batches of B, each over its input set.
// --sampling draws each sample's input set among the driver's M.
// The first batch runs the driver's trace into a pipeline; later batches replay its executables.
// The last summary line covers every sample.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "fsim/pipeline.h"
#include "fsim/runtime.h"
#include "fsim/tensor.h"

namespace fsim {

class BatchLoop {
public:
  // A driver's side of the loop; the loop calls it, never the reverse.
  class Driver {
  public:
    virtual ~Driver() = default;
    // Runs the trace once; upload, called at its first instruction, builds the pipeline.
    virtual void trace(const std::function<Pipeline &()> &upload) = 0;
    // One sample's state tensors over the host memory; called from upload on.
    virtual std::vector<Tensor> state() = 0;
    // The input-set count M, at least 1; called from upload on.
    virtual uint32_t input_sets() const = 0;
    // Sizes the host memory to batch_size samples back to back.
    virtual void hold(uint32_t batch_size) = 0;
    // Loads input set input_set into batch_index's part of the host memory.
    virtual void load(uint32_t batch_index, uint32_t input_set) = 0;
    // One sample's output bytes; refuses outputs it cannot store.
    virtual uint64_t output_bytes() const = 0;
    // Stores batch_index's outputs as sample number sample, of input set input_set.
    virtual void store(uint32_t batch_index, size_t sample, uint32_t input_set) = 0;
  };

  // Creates the runtime; the driver outlives the loop, and stores into outputs.
  BatchLoop(Driver &driver, std::string outputs);
  BatchLoop(const BatchLoop &) = delete;
  BatchLoop &operator=(const BatchLoop &) = delete;

  // Simulates every sample, then prints the summary line; called once.
  void run();
  // Each simulated sample's input set, the last batch's padding included.
  const std::vector<uint32_t> &draws() const;

private:
  // The trace's pipeline, built at the first instruction.
  Pipeline &upload();
  // Runs the driver's trace over the batch, then syncs.
  void trace();
  // Loads every sample of the batch from its input set.
  void load();
  // Stores every sample of the batch, out of the run's clock.
  void store();

  Driver &driver_;
  std::string outputs_;
  std::vector<uint32_t> draws_;
  uint32_t batch_size_ = 1; // B
  size_t first_ = 0;        // the batch's first sample
  // The pipeline is destroyed before the runtime.
  Runtime runtime_;
  std::unique_ptr<Pipeline> pipeline_;
};

} // namespace fsim
