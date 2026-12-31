# Planted kernels

Kernels that are broken on purpose. `qualify` (`tests/fake-driver/tests/graph_order/qualify`) has to refuse each on a card, by `BROKEN` or `PLANTED` (its README). `gfx90a-qualify` holds the MI210's and
`sm90-qualify` the H100's; the page in each folder says what each one does and how it shows.

Each is the real kernel's own source, under one `*_MUT_*` define of it or with one stated change: a spec's `patch` says `[file, words, words in their place]`, and the object tool builds from the served source
with it. No changed copy of a source lies here. The spec says of what kind the fault is (`"planted": "contract"`, a wrong value; `"frame"`, a write or a read outside; `"draw"`, another draw than the kernel's, of which the contract claims nothing), and
the build manifest states it (`const <NAME>_MUT_<FAULT> 1`). By these two marks the kernel crate's test `no_planted_fault.rs` refuses one in the served folder. A broken source under an innocent name, with neither
mark, is the one thing it cannot see; so a planted kernel is built from a served source, which `tools/kbuild/test_gfx90a_rebuild.py` and `test_cuda_rebuild.py` hold.

A fault that no check can refuse is not kept here: a control that nobody refuses shows nothing.

The sources and the toolchain pins stay with the served kernels. `tools/kbuild/gfx90a_rebuild.py OUT --entries coral/tests/planted/gfx90a-qualify` builds the MI210's. The H100's are built by
`tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/<set> --entries tests/planted/sm90-qualify ENTRY ...`, where the set is the folder of the right kernel, which the page in `sm90-qualify` names. No opener reads these folders, and no planted digest is in `launch_digests.rs`.
