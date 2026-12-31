# Three rows one behind the other, in PyTorch's operations alone: given to TorchInductor, which writes the kernel (tools/kbuild/inductor_op.py).
def three_rows(a, b, c):
    return torch.cat([a, b, c], dim=-1)
