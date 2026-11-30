// Converts a full-precision GGUF file to 8-bit or 4-bit weights.
#pragma once
#include <string>

#include "quant.h"

void quantize_file(const std::string& input, const std::string& output, DType type);
