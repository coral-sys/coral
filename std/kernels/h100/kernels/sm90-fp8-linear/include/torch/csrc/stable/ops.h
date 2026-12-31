// Build shim: per_token_group_quant.cu includes torch/csrc/stable/ops.h but calls none of its operators.
#pragma once
#include <torch/csrc/stable/tensor.h>
