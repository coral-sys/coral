# The word that each row of a step computes on, in PyTorch's operations alone: given to TorchInductor, which writes the kernel (tools/kbuild/inductor_op.py).
# `last` holds the words of the last step that sampled, a refusal among them as a negative number. Row t takes entry src[t] of it where has[t] is 1, else its own
# word; elsewhere `src` is not used, and entry 0 is loaded. A word outside the vocabulary becomes 0. The vocabulary has as many words as `table`, the
# embedding's, has rows: only that number is read of it.
def fed_word(leaf, last, has, src, table):
    entry = torch.where(has == 1, src, 0).to(torch.int64)
    word = torch.where(has == 1, last.gather(0, entry), leaf.to(torch.int64))
    return torch.where((word >= 0) & (word < table.shape[0]), word, 0).to(torch.int32)
