# The rotary turn of the keys alone, in PyTorch's operations alone: given to TorchInductor, which writes the kernel (tools/kbuild/inductor_op.py).
# A row of `kv` is the keys and behind them as many values, which are not read. `cos` and `sin` hold for each row a head's 128 factors, the first half once more behind it.
def turned_key(kv, cos, sin):
    k = kv[:, : kv.shape[1] // 2]
    k = k.view(k.shape[0], -1, 128).to(torch.float32)
    turned = torch.cat([-k[..., 64:], k[..., :64]], dim=-1)
    return (k * cos.to(torch.float32)[:, None] + turned * sin.to(torch.float32)[:, None]).to(kv.dtype).view(k.shape[0], -1)
