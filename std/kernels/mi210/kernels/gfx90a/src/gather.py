"""Page-table row gather (gfx90a, Triton AMD backend): the decode attention's block table over the step's sequences.

``coral_gather_rows`` (program ``(s, b)``): row ``ids[s]`` of the page table ``table`` (``rows`` rows of ``W`` i64
entries, row-major), clamped into ``[0, rows)``, copied to row ``s`` of ``out`` (``W`` i64 entries per row), columns
``b * BLOCK ..`` below ``W``. ``ids`` (i32) are each sequence's request slot in the step's compact numbering (each
sequence's first row's slot word); a padding sequence's id is 0 and its row is copied too, unread (its length is
0). The role vLLM's ``_gather_block_tables_kernel`` (vllm/v1/worker/gpu/block_table.py) plays for its attention
metadata, written for this project: vLLM's kernel reads its tables through device
pointer arrays and int32 entries. Built ahead of time by the builders in ``tools/kbuild``; never
imported by serving.
"""
import triton
import triton.language as tl


@triton.jit
def coral_gather_rows(table, ids, out, rows, W, BLOCK: tl.constexpr):
    """out[s, c] = table[clamp(ids[s], 0, rows - 1), c] for c in [b BLOCK, (b + 1) BLOCK) below W."""
    s = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    r = tl.load(ids + s)
    r = tl.minimum(tl.maximum(r, 0), rows - 1)
    cols = b * BLOCK + tl.arange(0, BLOCK)
    m = cols < W
    v = tl.load(table + r * W + cols, mask=m)
    tl.store(out + s * W + cols, v, mask=m)
