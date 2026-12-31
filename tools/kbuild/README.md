# kbuild: GPU kernel object builder

Builds each GPU code object of a kernels directory from its spec and refuses any digest mismatch. Offline only; never
imported by serving. The pinned objects and their digests are the evidence (compilers and build tools are trusted).

- `cuda_rebuild.py`: H100 (sm_90) objects, Triton and nvcc entries, e.g.
  `python3 -I cuda_rebuild.py OUT --kernels coral/std/kernels/h100/kernels/sm90-qwen --triton 3.8.0=$VENV/bin/python [--write] [ENTRY ...]`.
  Without `--write` it compares each object with its manifest's `code-sha256`; with `--write` it writes the manifest
  of a new entry.
  A kernels directory with `probe/probe.json` (sm90-fa3) also has its struct layout probe built with the named spec's
  flags and run, writing or comparing the generated `Params` tables, whose header pins the
  probe, the image, the flags and each entry's `code-sha256` (`--check-derivable` refuses stale pins).
  CuTe-DSL entries (`"compiler": "cutedsl"`, `--cutedsl VERSION=PYTHON`): the spec names the reference's Python
  wrapper call (module, function, operand shapes and dtypes, device facts); `cutedsl_worker.py` runs that call on CPU
  stand-ins in the interpreter the directory's `toolchains.json` pins, keeps each compiled cubin and reads its device
  parameters from the kept PTX. `cutedsl_venv.py` makes that interpreter from the pinned wheels; the rebuild checks
  the install file by file before it builds.
- Model kernel images (`model_images.sh`, H100): one object per model source, its image manifest listing each kernel
  line (the image's kernel table, whose one home is that committed manifest) followed by that kernel's `param` lines, read from its extern "C" signature in the `nvcc -E` output of the
  same pinned image (`image_params.py`), so macro-built entries count; a kernel with no signature or no parameters
  refuses the image.
- `gfx90a_rebuild.py`: MI210 (gfx90a) objects, Triton and hipcc entries; its spec parser is shared by `cuda_rebuild.py`.
  `--entries DIR` takes the specs and manifests from DIR and the sources and toolchains from `--kernels`: the kernels
  that are broken on purpose are in `tests/planted/gfx90a-qualify`, apart from the served ones.
  Without `--write` it compares each object with its manifest's pin, built with the compiler the manifest records; with
  `--write ENTRY ...` it writes a new entry's manifest from its spec alone (hipcc flags and version, Triton version,
  arguments). It writes only the provenance lines the build establishes, so never run it over a committed entry: that
  would drop the lines recorded by hand from other builds (`triton-cache-key`, `environment`, `image`). To give a
  committed entry the `abi` lines boot's ABI check needs, use `--abi [ENTRY ...]` instead: it rebuilds and compares as
  compare mode does, and only for an object that matches its pin appends the binary's `abi` lines to the committed
  manifest, keeping every other line (refused, writing nothing, when the `param` lines do not pack to the binary's
  parameters). Then regenerate the entry's family view with `family.py --triton`.
- `struct_witness.py KERNELS_DIR... --controls`: H100 and MI210; what the manifests and the struct tables
  (`structs/<entry>.fields`) say is inside a parameter (struct fields, padding, tensor maps), held against the sizes of
  the entry's `abi` lines. A struct parameter without field lines fails, unless its table says
  `opaque <parameter> <bytes>`. It reads text only. `test_struct_witness.py` runs it over every
  manifest below `h100/kernels` and `mi210/kernels`; the model kernel images in `h100/images` are outside it.
- `bf16_store.py`: every round-to-nearest-even bf16 store in the shipped GPU sources (`std/**/*.{cu,cuh,hip}`, litmus and
  scripts directories left out) has the NaN test `> 0x7f800000` on its line or the 3 above; without it the canonical NaN
  0x7fffffff rounds into the sign bit and is stored as -0.0. `test_bf16_store.py` holds its controls (planted: the old
  inline `ds_silu_mul_bf16` store) and checks the tree.
- `lt_rec.py`: on an H100, records the cuBLASLt picks of bf16 products, one or a batch side by side, with a bf16 or f32 result, tries each and times it;
  `--dry MANIFESTS` runs the same program on any host over a made-up library.
- `family.py`: own kernels' `.family` files (`python3 -I family.py FAMILY SOURCE BINARY [--out DIR [--copies DIR]
  [--compare]] [--image-manifest PATH]`): strict parse
  (each entry declares one `block X [Y Z]`; `param NAME alias_opt TARGET` is an optional alias of an earlier readwrite
  buf or opt), names checked against the source's dims and constants, each entry's parameters checked
  against its macro-expanded `extern "C" __global__` signature, and one manifest per entry with `launch_bounds N`. N
  is read from BINARY, the compiled source: a cubin's EIATTR_MAX_THREADS (the architecture's maximum, 1024, when the
  kernel has no `__launch_bounds__`) or an hsaco's `.max_flat_workgroup_size`. The binary's parameter words must
  match the declared ones in count and size, a source `__launch_bounds__` must equal N, the block must have at most N
  threads and must equal any exact block the binary requires (EIATTR_REQNTID, `.reqd_workgroup_size`). The manifest
  is `coral-code-object 1` (header, entry, symbol, target and code-sha256 of BINARY, `block XxYxZ`, `shared 0`), then
  the entry as `family` lines (dims, grid, `launch_bounds N`, params, rels, end) with every size in prefix form
  (`add`/`sub`/`mul`/`ceil`/`min`/`max`/`mod`), then, with `--image-manifest`, the image manifest's `provenance` lines
  (its build record: source, compiler command, build image), refused unless that manifest pins BINARY's digest and
  target and records a `provenance compiler` line; only the verified Rust `parse_manifest` reads it. `--out` replaces
  exactly the manifests its existing `MANIFESTS.rs` lists (a deleted entry's goes; other files stay), `--copies` keeps
  verbatim fixture copies identical (a copy of a deleted entry is refused), and `--compare` writes nothing and exits 1
  on any difference. Build BINARY with the
  recipe the source names (`nvcc -cubin -arch=sm_90 -O3`; for HIP, `hipcc --genco`, whose ROCm 7 offload bundle
  family.py reads directly: exactly one `hipv4-amdgcn-amd-amdhsa--gfx90a` entry, else refused). Tests: `test_family.py`
  (needs `cpp`; synthetic cubins and hsacos, no compiler), including the round trip of every committed `.family`
  size through the prefix translation against its infix value. `fixtures/family/` holds `.family` texts and, in
  `manifests/`, the manifests family.py writes for the accepted one (regenerated by
  `python3 -I test_family.py --regenerate-fixtures`, checked by the tests).
- Pointers of a CUDA struct (`structs/<entry>.fields`): a spec's `index64` and `multiple` say how the code reaches a byte from each and what its
  address is a multiple of, each with its source lines. `cuda_rebuild.py` ends the pointer's line with both, `.. ptr <path> 16 index64`; without
  `index64` in the spec no line has them. A pointer that `index64` does not name is `range32`, also in a plain `param` line.
- A member of a CUDA struct that a kernel never reads: the probe gives it the kind `unread`, and it gets a `pad` line of its own. `cuda_rebuild.py`
  refuses it when the object loads one of its bytes at a fixed address; a load at a computed one, a place of an array, it does not see.
- What such a pointer is to (`structs/<entry>.elements`): when `probe.json` names a second source under `elements`, one line for each pointer,
  `element <param> <byte> <word> <path>`, by the type that the pinned nvcc gives the member. A pointer without a line, a line too many, an
  unknown word and a word changed by hand are refused without a build.
- Shared memory that a launch indexes (CUDA): a spec's `shared_need` says how much an entry uses, `bytes` when the build fixes it, with
  `per` {argument: bytes} when a launch argument does, and `cuda_rebuild.py` writes it as `family shared-need <bytes> [<each> <argument>]`. A launch that writes a little
  past its shared memory ends without an error, so no run shows it. Entries without the line stand in `shared_need_unsaid.txt`, which only shrinks.
- Tensor maps (CUDA): each has a line `family tmap <name> <element> dims .. strides .. box .. swizzle .. l2 .. [in <struct> <byte>] <read|write>`, and
  each size that the launch gives by name a line `family carry <size> in <parameter> <byte>`, the one argument that holds it. The spec's `family`
  block declares every parameter (`param <name> <word> ..`); `cuda_rebuild.py` holds these words to the parameters of the build, takes a map's use and
  the carriers from them, and writes the manifest's `param` lines, a map's as `param <name> tmap 16`. For a map inside a struct the spec writes
  the use and the carriers itself. `struct_witness.py` checks the manifests, and refuses a size that no argument holds or that two hold.
- Pointers with 32-bit offsets: a Triton spec's hint `16S` (or `S`) tells the AMD compiler that every offset from the
  pointer fits in 32 bits. `gfx90a_rebuild.py` then ends its `param` line in `range32`, and `family.py FAMILY --triton
  MANIFESTS OBJECTS` (hsacos or cubins) refuses an entry whose `.family` does not show that such a buffer stays under
  2^31 bytes at its largest, one line per pointer. Triton's CUDA compiler ignores the mark: 3.8.0 gives the same bytes
  with and without it. So `cuda_rebuild.py` refuses an `S`, no Triton entry of the H100 says `range32`, and a Triton that names
  `pointer_range` outside its AMD backend builds nothing until someone has looked at it. Any other word in a hint is
  refused by both tools.
- hipcc specs (gfx90a): `flags` are the reference build's own flags for a whole vendored file (its language standard,
  its framework's interface defines); `image_trees` are include trees read from a digest-pinned build image, never
  copied into git: the host passes its copy with `--image-tree NAME=DIR`, the compiler line records `-I{image:NAME}`,
  and the manifest pins the sha256 over the headers the build read (`provenance image-tree`), which compare mode checks.
- nvcc targets: `cuda:90:32` builds `-arch=sm_90`; `cuda:90a:32` builds `-arch=sm_90a`, the feature set wgmma kernels
  such as FlashAttention-3 need. A spec's `includes` are build shims; its `trees` are vendored include trees, each
  recorded in the manifest by one digest.
- Toolchains: each kernels directory's `toolchains.json` pins the Triton wheels (file SHA-256 and file-list digest),
  the nvcc image by digest and the hipcc releases by version. A Triton interpreter is any fresh CPython 3.12 venv with
  the pinned wheel: both tools read every installed wheel file back against its RECORD row and gate on the digest of
  the wheel's own file list (`cuda_rebuild.triton_files`, which `gfx90a_rebuild.py` imports), not on the install's
  RECORD, which differs per venv (pip's launcher scripts name the venv's path).
- Behind-main guard (both tools): each entry's build first fetches origin's main (a failed fetch refuses) and
  refuses unless HEAD contains every main commit that touched the entry's source or the local headers and directories
  it reads (a commit HEAD carries as a cherry-pick counts: its `-x` trailer, or an equal patch-id over those paths),
  naming each missing commit; a rebuild from a branch that predates a merged kernel fix can no longer
  produce digests. `--allow-behind-main` (compare mode only, never with `--write`) warns instead, to reproduce an old
  pin. Where git cannot fetch (the build pool mounts the checkout's .git read-only), pass main's sha as
  `--main-sha SHA` or `CORAL_MAIN_SHA`: the guard compares against that commit without fetching. With neither,
  the build refuses; `--allow-behind-main` then compares against the local origin/main (or skips the check when
  there is none), with a warning.
- `stage_sources.py`: copies kernel sources out of a commit for a build off the checkout (a GPU host)
  (`python3 -I stage_sources.py OUT --rev REV SOURCE ...`, sources as repository paths). It keeps the repository layout
  and stages each source's include closure: every `#include "name"` is resolved against the directory of the file
  that includes it, as the preprocessor does, so repo-relative includes resolve inside the copy. An include that names
  no file is refused at staging. `--check OUT` fails if any quoted include under OUT does not resolve inside it, so a
  copy that lost a header stops before any compile.
- Tests: `test_cuda_rebuild.py`, `test_image_params.py`, `test_gfx90a_rebuild.py` and `test_stage_sources.py`
  (stdlib only, fake compilers; the last plants a missing header); `test_rebuild_sm90.py` rebuilds one committed
  sm_90 object bit for bit (needs `CORAL_TRITON_3_8_0`, the pinned interpreter).
- Template constants: an nvcc spec of one template instantiation names its `template_args` and records `constants`
  (each a named argument or a `derived` expression of them); the build recomputes each from the mangled symbol,
  refuses a recorded value that differs, checks the symbol is in the object, and writes the `const` lines.
- Run on a build host, never on the orchestration host.
