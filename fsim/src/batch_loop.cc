#include "fsim/batch_loop.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

namespace fsim {
namespace {

// The draws' fixed seed.
constexpr uint64_t kSeed = 0;
// Every simulated sample's outputs together, 1 GiB at most.
constexpr uintmax_t kOutputCap = uintmax_t{1} << 30;

// Ms a call takes.
template <typename Call> double timed(Call call) {
  auto begin = std::chrono::steady_clock::now();
  call();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
      .count();
}

// Each of count samples' input set; a longer run's draws extend a shorter one's.
std::vector<uint32_t> draw(size_t count, uint32_t input_sets) {
  std::vector<uint32_t> draws(count);
  // Modulo gives sample k input set k mod M.
  if (Pipeline::sampling() == Sampling::modulo) {
    for (size_t k = 0; k < count; ++k)
      draws[k] = static_cast<uint32_t>(k % input_sets);
    return draws;
  }
  // Random draws uniformly with replacement, from the fixed seed.
  std::mt19937_64 random(kSeed);
  std::uniform_int_distribution<uint32_t> uniform(0, input_sets - 1);
  for (uint32_t &d : draws)
    d = uniform(random);
  return draws;
}

// Refuses count samples' outputs past the cap or half of dir's free disk.
void check_outputs(uint64_t sample_bytes, size_t count, const std::string &dir) {
  uintmax_t total = count * uintmax_t{sample_bytes};
  uintmax_t room = std::filesystem::space(dir).available;
  if (total > room / 2 || total > kOutputCap)
    throw std::runtime_error(std::to_string(count) + " samples' outputs take " +
                             std::to_string(total) + " bytes, past half the " +
                             std::to_string(room) + " bytes free on " + dir + " or the " +
                             std::to_string(kOutputCap) + "-byte cap");
}

} // namespace

BatchLoop::BatchLoop(Driver &driver, std::string outputs)
    : driver_(driver), outputs_(std::move(outputs)) {
}

void BatchLoop::run() {
  trace();
  store();
  // Each later batch replays the first's executables.
  for (first_ = batch_size_; first_ < draws_.size(); first_ += batch_size_) {
    pipeline_->exclude(timed([&] { load(); }));
    pipeline_->replay();
    pipeline_->sync();
    store();
  }
  pipeline_->summary(std::cout);
}

const std::vector<uint32_t> &BatchLoop::draws() const {
  return draws_;
}

Pipeline &BatchLoop::upload() {
  // B; N draws, more padding the last batch to B.
  batch_size_ = Pipeline::batch_size(runtime_, driver_.state());
  size_t count = (size_t{Pipeline::num_samples()} + batch_size_ - 1) / batch_size_ * batch_size_;
  draws_ = draw(count, driver_.input_sets());
  driver_.hold(batch_size_);
  load();
  pipeline_ = std::make_unique<Pipeline>(runtime_, driver_.state(), batch_size_);
  // The run clock starts after the upload.
  pipeline_->begin_run();
  return *pipeline_;
}

void BatchLoop::trace() {
  driver_.trace([&]() -> Pipeline & { return upload(); });
  pipeline_->sync();
}

void BatchLoop::load() {
  for (uint32_t m = 0; m < batch_size_; ++m)
    driver_.load(m, draws_[first_ + m]);
}

void BatchLoop::store() {
  pipeline_->exclude(timed([&] {
    // Before the first byte, every sample's outputs must fit.
    if (first_ == 0)
      check_outputs(driver_.output_bytes(), draws_.size(), outputs_);
    for (uint32_t m = 0; m < batch_size_; ++m)
      driver_.store(m, first_ + m, draws_[first_ + m]);
  }));
}

} // namespace fsim
