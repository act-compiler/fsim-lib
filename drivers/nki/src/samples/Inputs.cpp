#include "samples/Inputs.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace nki {

Inputs::Inputs(std::string dir) : dir_(std::move(dir)) {
}

void Inputs::add(const Alloc &a) {
  // An input file holds its tensor of each input set back to back; every input the same count.
  if (a.arena != Arena::hbm)
    throw std::runtime_error("input " + a.input + " is not in hbm");
  std::string path = dir_ + "/" + a.input + ".bin";
  std::error_code error;
  uintmax_t size = std::filesystem::file_size(path, error);
  if (error)
    throw std::runtime_error("cannot read " + path);
  uintmax_t one = static_cast<uintmax_t>(a.rowBytes());
  if (!size || size % one)
    throw std::runtime_error(path + " holds " + std::to_string(size) +
                             " bytes, not whole tensors of " + a.input + "'s " +
                             std::to_string(one) + " bytes");
  uint32_t held = static_cast<uint32_t>(size / one);
  if (!allocs_.empty() && held != inputSets_)
    throw std::runtime_error(path + " holds " + std::to_string(held) + " tensors, but " + dir_ +
                             "/" + allocs_.front().input + ".bin " + std::to_string(inputSets_));
  inputSets_ = held;
  allocs_.push_back(a);
}

uint32_t Inputs::inputSets() const {
  return inputSets_;
}

void Inputs::load(Accelerator &accelerator, uint32_t batchIndex, uint32_t s) const {
  accelerator.zero(batchIndex);
  // Each input's tensor of input set s sits at s times its bytes.
  for (const Alloc &a : allocs_) {
    std::string path = dir_ + "/" + a.input + ".bin";
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(s) * a.rowBytes());
    in.read(reinterpret_cast<char *>(accelerator.at(Arena::hbm, 0, a.byte, batchIndex)),
            a.rowBytes());
    if (!in)
      throw std::runtime_error("cannot read input set " + std::to_string(s) + "'s tensor from " +
                               path);
  }
}

} // namespace nki
