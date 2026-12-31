# The first operation of SigLIP's tower, in PyTorch's operations alone: given to TorchInductor, which writes the kernel (tools/kbuild/inductor_op.py).
# `picture` holds 8-bit pixels by channel, row and column, 3 x 896 x 896. Each pixel p becomes (2 p - 255) / 255, between -1 and 1, and the numbers are laid out by
# patch: row 64 i + j holds the 14 x 14 patch j of line i, by channel, row and column, as the patch product reads it.
def picture_patches(picture):
    scaled = (2 * picture.to(torch.float32) - 255) / 255
    return scaled.view(3, 64, 14, 64, 14).permute(1, 3, 0, 2, 4).reshape(4096, 588).to(torch.bfloat16)
