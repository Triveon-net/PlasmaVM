// Minimal Flattened Device Tree (FDT / DTB) writer for the GPUVM virtual board.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpuvm {

class FdtBuilder {
 public:
  FdtBuilder() = default;

  void begin_node(const std::string& name) {
    be32(structBlob_, 1);
    for (char c : name) structBlob_.push_back((uint8_t)c);
    structBlob_.push_back(0);
    pad4(structBlob_);
  }

  void end_node() { be32(structBlob_, 2); }

  void prop_raw(const std::string& name, const void* data, size_t len) {
    be32(structBlob_, 3);
    be32(structBlob_, (uint32_t)len);
    be32(structBlob_, str_off(name));
    const uint8_t* p = static_cast<const uint8_t*>(data);
    structBlob_.insert(structBlob_.end(), p, p + len);
    pad4(structBlob_);
  }

  void prop_u32(const std::string& name, uint32_t v) { prop_u32s(name, {v}); }

  void prop_u32s(const std::string& name, const std::vector<uint32_t>& vals) {
    std::vector<uint8_t> buf;
    for (uint32_t v : vals) be32(buf, v);
    prop_raw(name, buf.data(), buf.size());
  }

  void prop_u64(const std::string& name, uint64_t v) {
    std::vector<uint8_t> buf;
    be32(buf, (uint32_t)(v >> 32));
    be32(buf, (uint32_t)v);
    prop_raw(name, buf.data(), buf.size());
  }

  void prop_string(const std::string& name, const std::string& s) {
    prop_raw(name, s.c_str(), s.size() + 1);
  }

  void prop_strings(const std::string& name, const std::vector<std::string>& strs) {
    std::vector<uint8_t> buf;
    for (const auto& s : strs) {
      buf.insert(buf.end(), s.begin(), s.end());
      buf.push_back(0);
    }
    prop_raw(name, buf.data(), buf.size());
  }

  void prop_empty(const std::string& name) { prop_raw(name, nullptr, 0); }

  std::vector<uint8_t> finish() {
    be32(structBlob_, 9); // FDT_END

    const uint32_t headerSize = 40;
    const uint32_t rsvSize = 16; // single terminator entry (0,0)
    const uint32_t offRsv = headerSize;
    const uint32_t offStruct = offRsv + rsvSize;
    const uint32_t offStrings = offStruct + (uint32_t)structBlob_.size();
    const uint32_t total = offStrings + (uint32_t)stringsBlob_.size();

    std::vector<uint8_t> out;
    out.reserve(total);
    be32(out, 0xd00dfeedu); // magic
    be32(out, total);
    be32(out, offStruct);
    be32(out, offStrings);
    be32(out, offRsv);
    be32(out, 17); // version
    be32(out, 16); // last_comp_version
    be32(out, 0);  // boot_cpuid_phys
    be32(out, (uint32_t)stringsBlob_.size());
    be32(out, (uint32_t)structBlob_.size());
    // memory reservation map: one terminating (0,0) entry
    for (int i = 0; i < 4; ++i) be32(out, 0);
    out.insert(out.end(), structBlob_.begin(), structBlob_.end());
    out.insert(out.end(), stringsBlob_.begin(), stringsBlob_.end());
    return out;
  }

 private:
  static void be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v >> 24));
    out.push_back((uint8_t)(v >> 16));
    out.push_back((uint8_t)(v >> 8));
    out.push_back((uint8_t)v);
  }

  static void pad4(std::vector<uint8_t>& out) {
    while (out.size() & 3u) out.push_back(0);
  }

  uint32_t str_off(const std::string& name) {
    auto it = stringOffsets_.find(name);
    if (it != stringOffsets_.end()) return it->second;
    uint32_t off = (uint32_t)stringsBlob_.size();
    stringsBlob_.insert(stringsBlob_.end(), name.begin(), name.end());
    stringsBlob_.push_back(0);
    stringOffsets_[name] = off;
    return off;
  }

  std::vector<uint8_t> structBlob_;
  std::vector<uint8_t> stringsBlob_;
  std::unordered_map<std::string, uint32_t> stringOffsets_;
};

} // namespace gpuvm
