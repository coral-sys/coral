# Python stand-ins that both cards' builds use

Import shims for PyTorch and vLLM, this project's own, with no kernel code: the pinned Triton build environments have
neither library, and a vendored or generated source that imports them must still load. No card owns this folder.

- `inductor/torch/`: what a source that Inductor generated imports.
- `vllm_tree/`: what the verbatim vLLM modules import.

A kernel folder of a card takes a shim by a relative symbolic link at the place where its sources look for it. A
link from one card's folder into another's is refused (`card-links` in `tools/hygiene.py`).
