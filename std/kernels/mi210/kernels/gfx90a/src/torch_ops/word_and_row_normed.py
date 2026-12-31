# What a step of a draft model starts from, in PyTorch's operations alone: given to TorchInductor, which writes the kernel (tools/kbuild/inductor_op.py).
# The word's row of `table` and the row `x`, each normed by its own weight as vLLM's RMS norm does it, the word's half first.
def word_and_row_normed(word, table, w_word, x, w_x, epsilon):
    a = table[word].to(torch.float32)
    b = x.to(torch.float32)
    a = a * torch.rsqrt(a.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    b = b * torch.rsqrt(b.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    return torch.cat([a.to(w_word.dtype) * w_word, b.to(w_x.dtype) * w_x], dim=-1)
