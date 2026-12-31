# A product's bias, one row that is added to each of its rows, in PyTorch's operations alone: given to TorchInductor (tools/kbuild/inductor_op.py).
def add_bias(x, b):
    return x + b
