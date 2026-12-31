# The end of each half of a SigLIP layer and the start of the next, in PyTorch's operations alone: given to TorchInductor (tools/kbuild/inductor_op.py).
# `a` is a product and `b` its bias, `r` the rows that the half began with. The sum is handed out, and the layer norm of it with weight `w` and bias `c`.
def add_bias_add_layer_norm(a, b, r, w, c, epsilon):
    s = r + (a + b)
    return s, torch.nn.functional.layer_norm(s, w.shape, w, c, epsilon)
