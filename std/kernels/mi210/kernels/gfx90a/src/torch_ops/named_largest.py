# The draft token of each row, in PyTorch's operations alone: given to TorchInductor, which writes the kernel (tools/kbuild/inductor_op.py).
# The first of the largest numbers of a row and the token that `names` has for it. A row with a number that is not finite gives -2, which is no token, as the sampler does: such a number counts as larger than all others, so it is found
# as the largest.
def named_largest(x, names):
    at = torch.where(torch.isfinite(x), x, torch.inf).argmax(dim=-1)
    found = x.gather(1, at[:, None])[:, 0]
    return torch.where(torch.isfinite(found), names[at].to(torch.int64), -2)
