# coral-tpu-layout

## Role

An execution plan has one device with one memory, while each TPU chip has arrays of its own. This crate says which of eight chips have which cell of a buffer and where in their array, both ways, and what the bytes of each chip's array are. It also says what becomes of each buffer's arrays: only read, written in place, or made new. One `Layout` describes all lasting buffers of a target, and a `BlockLayout` the tables and parameters of one program.

It is a foundation: no server uses it, and Coral does not serve on TPUs. It calls no device and no library, and the number of chips is fixed at eight.

## Trust

Verus checks the crate without trusted code: it has no `assume`, `admit` or `external_body`. It proves how bytes are divided and put together. It proves nothing of what a TPU, its compiler or its library does with them.

## Entry points

- `buffers`: the types and definitions, from one stretch of a buffer (`StretchLayout`) to a whole buffer (`BufferLayout`) and a target (`Layout`). Other crates cannot see the definitions' bodies and use the lemmas.
- `buffers::running`: the checks `check_stretch`, `check_buffer`, `is_right` and `is_block`, and `shape_of`, `cell_of`, `part_of` and `part_in_of`
- `buffers::plain`: `is_plain`, whether a buffer is on each chip as on the one device
- `buffers::same`: `compared`, whether two layouts are equal, and `lemma_same`, what follows from it
- `buffers::even`: `evenly`, the address of each element as a sum of steps
- `buffers::cell`, `buffers::part`, `buffers::buffer`, `buffers::across`, `buffers::whole`, `buffers::target`: the lemmas that other crates use
- `tests/real_buffers.rs`: buffers with the shapes of four models, each with a wrong layout of the same type
