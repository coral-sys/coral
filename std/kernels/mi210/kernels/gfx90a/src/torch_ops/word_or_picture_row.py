# The first operation of a text model whose prompt may hold pictures, in PyTorch's operations alone: given to TorchInductor (tools/kbuild/inductor_op.py).
# A word below the vocabulary's size takes its row of `table`, each number times `factor`. The word vocabulary + k takes row k of `pictures`, as it is.
# Any other word takes row 0 of the table, so that no word reads outside the two.
def word_or_picture_row(word, table, pictures, factor):
    at = word - table.shape[0]
    picture = (at >= 0) & (at < pictures.shape[0])
    of_table = torch.where((word >= 0) & (at < 0), word, 0)
    of_pictures = torch.where(picture, at, 0)
    return torch.where(picture[:, None], pictures[of_pictures], table[of_table] * factor)
