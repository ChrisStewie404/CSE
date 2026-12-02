#pragma once
#include <expected>

namespace nanoinfer {

/// Why a nanoinfer operation failed.
enum class InferError {
  BadModelFile,     // missing / corrupt model.bin
  BadTokenizerFile, // same, for tokenizer.bin
  Unsupported,      // the engine does not support what was asked
  InvalidArgument,  // illegal argument, e.g. an out-of-range token id
};

/// "Value or error" return (std::expected); fallible operations return this
/// instead of throwing. Caller side:
///
///   auto w = load_model(path);
///   if (!w) return std::unexpected(w.error());
///   use(*w);
template <class T>
using Result = std::expected<T, InferError>;

}  // namespace nanoinfer
