#include "mlma_format.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace mini_llama::detail {

namespace {

using json = nlohmann::json;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "MLMA v1 requires 32-bit IEEE-754 float");

inline constexpr std::array<char, 4> kModelFormatMagic = {'M', 'L', 'M', 'A'};
inline constexpr std::uint32_t kModelFormatVersion = 1;
inline constexpr std::size_t kModelPreambleSize = 16;
inline constexpr std::size_t kModelDataAlignment = 32;
inline constexpr std::size_t kMaxModelHeaderBytes =
    std::size_t{16} * 1024 * 1024;
inline constexpr std::size_t kReadChunkBytes = std::size_t{16} * 1024 * 1024;

// Fixed 16-byte wire preamble (decoded explicitly as little-endian bytes):
//   [magic "MLMA" (4B)][version u32 LE (4B)][header_len u64 LE (8B)]
struct ModelPreamble {
  std::array<char, 4> magic = kModelFormatMagic;
  std::uint32_t version = kModelFormatVersion;
  std::uint64_t header_len = 0;
};

std::size_t checked_mul(std::size_t a, std::size_t b, std::string_view what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string(what) + " overflows size_t");
  }
  return a * b;
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
  const std::size_t rem = value % alignment;
  if (rem == 0) {
    return value;
  }
  const std::size_t pad = alignment - rem;
  if (value > std::numeric_limits<std::size_t>::max() - pad) {
    throw std::overflow_error("align_up overflows size_t");
  }
  return value + pad;
}

void read_exact(std::istream &in, std::span<std::uint8_t> dst,
                std::string_view what) {
  std::size_t offset = 0;
  while (offset < dst.size()) {
    const std::size_t chunk = std::min(dst.size() - offset, kReadChunkBytes);
    in.read(reinterpret_cast<char *>(dst.data() + offset),
            static_cast<std::streamsize>(chunk));
    const std::streamsize got = in.gcount();
    if (got <= 0) {
      throw std::runtime_error("load_model: truncated stream while reading " +
                               std::string(what));
    }
    offset += static_cast<std::size_t>(got);
  }
}

std::uint32_t decode_u32_le(std::span<const std::uint8_t, 4> bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8u) |
         (static_cast<std::uint32_t>(bytes[2]) << 16u) |
         (static_cast<std::uint32_t>(bytes[3]) << 24u);
}

std::uint64_t decode_u64_le(std::span<const std::uint8_t, 8> bytes) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    value |= static_cast<std::uint64_t>(bytes[i]) << (8u * i);
  }
  return value;
}

float decode_f32_le(std::span<const std::uint8_t, 4> bytes) {
  return std::bit_cast<float>(decode_u32_le(bytes));
}

void check_zero_padding(std::span<const std::uint8_t> pad,
                        std::string_view what) {
  for (std::size_t i = 0; i < pad.size(); ++i) {
    if (pad[i] != 0) {
      throw std::runtime_error("load_model: non-zero byte in " +
                               std::string(what) + " at pad offset " +
                               std::to_string(i));
    }
  }
}

ModelPreamble read_preamble(std::istream &in) {
  std::array<std::uint8_t, kModelPreambleSize> raw{};
  read_exact(in, raw, "preamble");

  const std::span<const std::uint8_t, kModelPreambleSize> raw_span(raw);
  ModelPreamble preamble;
  for (std::size_t i = 0; i < preamble.magic.size(); ++i) {
    preamble.magic[i] = static_cast<char>(raw_span[i]);
  }
  if (preamble.magic != kModelFormatMagic) {
    throw std::runtime_error("load_model: invalid magic bytes (expected MLMA)");
  }
  preamble.version = decode_u32_le(raw_span.subspan<4, 4>());
  preamble.header_len = decode_u64_le(raw_span.subspan<8, 8>());
  return preamble;
}

const json &require_field(const json &obj, const char *key,
                          std::string_view context) {
  const auto it = obj.find(key);
  if (it == obj.end()) {
    throw std::runtime_error("load_model: missing field '" + std::string(key) +
                             "' in " + std::string(context));
  }
  return *it;
}

std::size_t parse_non_negative_size(const json &value, std::string_view field) {
  if (!value.is_number_unsigned()) {
    throw std::runtime_error("load_model: field '" + std::string(field) +
                             "' must be a non-negative integer");
  }
  const std::uint64_t raw = value.get<std::uint64_t>();
  if (raw > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("load_model: field '" + std::string(field) +
                              "' exceeds size_t");
  }
  return static_cast<std::size_t>(raw);
}

std::size_t parse_positive_size(const json &value, std::string_view field) {
  const std::size_t parsed = parse_non_negative_size(value, field);
  if (parsed == 0) {
    throw std::runtime_error("load_model: field '" + std::string(field) +
                             "' must be greater than 0");
  }
  return parsed;
}

TensorIndex parse_tensor_index(const json &tensors_json) {
  if (!tensors_json.is_object() || tensors_json.empty()) {
    throw std::runtime_error(
        "load_model: 'tensors' must be a non-empty JSON object");
  }

  TensorIndex index;
  index.reserve(tensors_json.size());

  for (const auto &[name, entry] : tensors_json.items()) {
    if (name.empty()) {
      throw std::runtime_error("load_model: tensor name must not be empty");
    }
    if (!entry.is_object()) {
      throw std::runtime_error("load_model: metadata for tensor '" + name +
                               "' must be an object");
    }

    const json &dtype_json = require_field(entry, "dtype", name);
    if (!dtype_json.is_string() || dtype_json.get<std::string>() != "F32") {
      throw std::runtime_error("load_model: tensor '" + name +
                               "' must have dtype 'F32'");
    }

    const json &shape_json = require_field(entry, "shape", name);
    if (!shape_json.is_array() || shape_json.empty()) {
      throw std::runtime_error("load_model: tensor '" + name +
                               "' shape must be a non-empty array");
    }
    std::vector<std::size_t> shape;
    shape.reserve(shape_json.size());
    std::size_t numel = 1;
    for (std::size_t d = 0; d < shape_json.size(); ++d) {
      const std::size_t dim = parse_positive_size(
          shape_json[d], name + ".shape[" + std::to_string(d) + "]");
      numel = checked_mul(numel, dim, "tensor '" + name + "' element count");
      shape.push_back(dim);
    }
    const std::size_t expected_bytes =
        checked_mul(numel, sizeof(float), "tensor '" + name + "' byte size");

    const json &offsets_json = require_field(entry, "data_offsets", name);
    if (!offsets_json.is_array() || offsets_json.size() != 2) {
      throw std::runtime_error("load_model: tensor '" + name +
                               "' data_offsets must be a 2-element array");
    }
    const std::size_t begin =
        parse_non_negative_size(offsets_json[0], name + ".data_offsets[0]");
    const std::size_t end =
        parse_non_negative_size(offsets_json[1], name + ".data_offsets[1]");
    if (begin > end || end - begin != expected_bytes) {
      throw std::runtime_error("load_model: tensor '" + name +
                               "' data_offsets byte size mismatch");
    }

    index.emplace(name, TensorMeta{name, std::move(shape), begin, end});
  }

  return index;
}

void validate_payload_layout(const TensorIndex &index,
                             std::span<const std::uint8_t> payload) {
  std::vector<const TensorMeta *> sorted;
  sorted.reserve(index.size());
  for (const auto &[_, meta] : index) {
    sorted.push_back(&meta);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const TensorMeta *a, const TensorMeta *b) {
              return a->begin != b->begin ? a->begin < b->begin
                                          : a->name < b->name;
            });

  if (sorted.front()->begin != 0) {
    throw std::runtime_error(
        "load_model: first tensor offset must start at 0, got " +
        std::to_string(sorted.front()->begin));
  }

  std::size_t prev_end = 0;
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const TensorMeta &meta = *sorted[i];
    if (meta.begin % kModelDataAlignment != 0) {
      throw std::runtime_error("load_model: tensor '" + meta.name +
                               "' offset " + std::to_string(meta.begin) +
                               " is not " +
                               std::to_string(kModelDataAlignment) +
                               "-byte aligned");
    }
    if (meta.end > payload.size()) {
      throw std::runtime_error("load_model: tensor '" + meta.name +
                               "' extends past end of payload");
    }
    if (i > 0) {
      if (meta.begin < prev_end) {
        throw std::runtime_error("load_model: tensor '" + meta.name +
                                 "' overlaps previous tensor '" +
                                 sorted[i - 1]->name + "'");
      }
      const std::size_t expected_begin =
          align_up(prev_end, kModelDataAlignment);
      if (meta.begin != expected_begin) {
        throw std::runtime_error("load_model: unexpected gap before tensor '" +
                                 meta.name + "' (expected offset " +
                                 std::to_string(expected_begin) + ", got " +
                                 std::to_string(meta.begin) + ")");
      }
      check_zero_padding(payload.subspan(prev_end, meta.begin - prev_end),
                         "alignment padding before tensor '" + meta.name + "'");
    }
    prev_end = meta.end;
  }

  if (prev_end != payload.size()) {
    throw std::runtime_error("load_model: payload has trailing bytes (expected " +
                             std::to_string(prev_end) + " bytes, got " +
                             std::to_string(payload.size()) + ")");
  }
}

} // namespace

MlmaArchive::MlmaArchive(nlohmann::json config_json, TensorIndex tensors,
                         std::vector<std::uint8_t> body,
                         std::size_t payload_offset_in_body)
    : config_json_(std::move(config_json)), tensors_(std::move(tensors)),
      body_(std::move(body)), payload_offset_in_body_(payload_offset_in_body) {}

MlmaArchive MlmaArchive::read_v1(std::istream &file, std::size_t file_size,
                                 std::uint64_t raw_header_len) {
  if (raw_header_len == 0) {
    throw std::runtime_error("load_model: header_len must be greater than 0");
  }
  if (raw_header_len > kMaxModelHeaderBytes) {
    throw std::runtime_error("load_model: header_len exceeds maximum limit");
  }
  const std::size_t remaining_size = file_size - kModelPreambleSize;
  if (raw_header_len > remaining_size) {
    throw std::runtime_error("load_model: header_len exceeds file size");
  }
  const std::size_t header_len = static_cast<std::size_t>(raw_header_len);
  const std::size_t header_end = kModelPreambleSize + header_len;
  const std::size_t payload_offset = align_up(header_end, kModelDataAlignment);
  if (payload_offset > file_size) {
    throw std::runtime_error(
        "load_model: file truncated inside header alignment padding");
  }

  std::vector<std::uint8_t> body(remaining_size);
  read_exact(file, body, "model body");
  if (file.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error(
        "load_model: unexpected extra bytes beyond reported file size");
  }

  const std::size_t header_pad_len = payload_offset - header_end;
  const std::size_t payload_offset_in_body = header_len + header_pad_len;
  const std::span<const std::uint8_t> body_span(body);
  const std::span<const std::uint8_t> header_span =
      body_span.subspan(0, header_len);
  check_zero_padding(body_span.subspan(header_len, header_pad_len),
                     "header alignment padding");
  const std::span<const std::uint8_t> payload_span =
      body_span.subspan(payload_offset_in_body);

  json root;
  try {
    root = json::parse(header_span.begin(), header_span.end());
  } catch (const json::parse_error &e) {
    throw std::runtime_error(std::string("load_model: malformed JSON header: ") +
                             e.what());
  }
  if (!root.is_object()) {
    throw std::runtime_error("load_model: JSON header root must be an object");
  }

  json config_json = require_field(root, "config", "header");
  TensorIndex tensors =
      parse_tensor_index(require_field(root, "tensors", "header"));
  validate_payload_layout(tensors, payload_span);

  return MlmaArchive(std::move(config_json), std::move(tensors),
                     std::move(body), payload_offset_in_body);
}

std::span<const std::uint8_t> MlmaArchive::payload() const noexcept {
  return std::span<const std::uint8_t>(body_).subspan(payload_offset_in_body_);
}

Tensor MlmaArchive::load_tensor(std::string_view name) const {
  const auto it = tensors_.find(std::string(name));
  if (it == tensors_.end()) {
    throw std::runtime_error("load_model: missing required tensor '" +
                             std::string(name) + "'");
  }
  const TensorMeta &meta = it->second;
  const std::span<const std::uint8_t> chunk =
      payload().subspan(meta.begin, meta.end - meta.begin);
  const std::size_t numel = chunk.size() / sizeof(float);

  std::vector<float> values(numel);
  for (std::size_t i = 0; i < numel; ++i) {
    values[i] = decode_f32_le(
        chunk.subspan(i * sizeof(float), sizeof(float)).first<4>());
  }
  // Tensor computes row-major strides automatically from meta.shape.
  return Tensor(meta.shape, std::move(values));
}

MlmaArchive MlmaArchive::read(const std::filesystem::path &path,
                              std::size_t max_file_bytes) {
  std::error_code ec;
  const bool exists = std::filesystem::exists(path, ec);
  if (ec) {
    throw std::runtime_error("load_model: failed to access file '" +
                             path.string() + "': " + ec.message());
  }
  if (!exists) {
    throw std::runtime_error("load_model: file does not exist: " +
                             path.string());
  }

  const bool is_regular = std::filesystem::is_regular_file(path, ec);
  if (ec) {
    throw std::runtime_error("load_model: failed to inspect file '" +
                             path.string() + "': " + ec.message());
  }
  if (!is_regular) {
    throw std::runtime_error("load_model: path is not a regular file: " +
                             path.string());
  }

  const std::uintmax_t raw_size = std::filesystem::file_size(path, ec);
  if (ec) {
    throw std::runtime_error("load_model: failed to query file size for '" +
                             path.string() + "': " + ec.message());
  }
  if (raw_size > static_cast<std::uintmax_t>(max_file_bytes)) {
    throw std::runtime_error("load_model: file size " +
                             std::to_string(raw_size) +
                             " exceeds max_file_bytes budget " +
                             std::to_string(max_file_bytes));
  }
  if (raw_size >
      static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("load_model: file size exceeds size_t");
  }
  const std::size_t file_size = static_cast<std::size_t>(raw_size);
  if (file_size < kModelPreambleSize) {
    throw std::runtime_error("load_model: file smaller than 16-byte preamble");
  }

  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("load_model: failed to open file: " +
                             path.string());
  }

  const ModelPreamble preamble = read_preamble(file);
  switch (preamble.version) {
  case kModelFormatVersion:
    return read_v1(file, file_size, preamble.header_len);
  default:
    throw std::runtime_error("load_model: unsupported format version " +
                             std::to_string(preamble.version));
  }
}

} // namespace mini_llama::detail
