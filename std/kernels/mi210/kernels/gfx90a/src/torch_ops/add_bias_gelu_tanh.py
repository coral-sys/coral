# A product's bias and the GELU behind it, in its tanh form, in PyTorch's operations alone: given to TorchInductor (tools/kbuild/inductor_op.py).
def add_bias_gelu_tanh(x, b):
    return torch.nn.functional.gelu(x + b, approximate='tanh')
