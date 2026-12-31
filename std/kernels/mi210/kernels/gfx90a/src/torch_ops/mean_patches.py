# The mean of each 4 x 4 square of a picture's 64 x 64 patches, in PyTorch's operations alone: given to TorchInductor (tools/kbuild/inductor_op.py).
# Row 16 i + j of the result is the square j of line i.
def mean_patches(x):
    return x.view(16, 4, 16, 4, 1152).mean(dim=(1, 3), dtype=torch.float32).reshape(256, 1152).to(torch.bfloat16)
