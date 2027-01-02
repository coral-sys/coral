# Forms of a kernel contract

Lookup reference for kernel contracts under `std/kernels/` and shared parts under `std/kernels/contract-parts/`. Everything outside `name![..]` must be plain Rust so `rustc`, `rustfmt`, and lints can read the file before the macro runs.

The complete form table is in [forms.rs](../../../std/kernels/contract-forms/src/forms.rs). Each form expands to a builder call in `plan/contract-builders/src/` whose `ensures` is proved. Copy the nearest existing contract for your target card.

State everything explicitly: which launch reads or writes each buffer, how many members a row has, and what each input represents. Anything omitted is refused by name when a row is built.

## A contract

```rust
/// One-sentence summary. Explain any constant whose name is not self-evident.
#[kernel_contract({ binary: IND_267AF156, WIDTH: 14336, on: ONE_GPU })]
pub fn gated_act<const WIDTH: usize, rows: Live<ROWS>, XBLOCK: Of<binary>, ROWS_MOST: Of<binary>>(
    io: gated_silu::Buffers<bf16, WIDTH, rows>,
) {
    built(binary { WIDTH });
    let l = launch(
        [div_ceil(ROWS * WIDTH, XBLOCK)],
        binary { in_ptr0: io.gate_up, out_ptr0: &mut io.y, xnumel: ROWS * WIDTH },
    );
    gated_silu(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
```

- **Row**: the binary, every constant value, and `on:` (a place from `places.rs`, a list of places, or `UNSERVED` when built but not picked by any plan). Numbers appear only here. `binary: each LIST` selects one build per row bucket, paired with `binary: Each<ROWS>` in the signature.
- **`rows: Live<ROWS>`**: `rows` is the live count, `ROWS` is the captured launch size. Use the plan's name: `rows`, `requests`, `picks`, `pages`, `slots`, or `prev`. `Live<ROWS, 1>` requires at least 1. `Param` is a plan number with no captured size. `BLOCKS: Size` is a size chosen by the catalog.
- **`XBLOCK: Of<binary>`**: a constant from the build manifest; `T: Of<binary, NAME>` renames it; `Of<binary, block>` is the block's thread count.
- **`built(binary { TOP_K, .. })`**: constants the build was compiled for. Answer every build constant via `Of` or here (as a size, or as a quoted string matching the manifest, e.g. `L2NORM_EPS: "1e-06"`). Constants listed under `tune` need no entry.
- **`launch([grid], binary { slot: value })`** for a code object; `call(binary { .. })` for a library call. Chain `.after(other)` to order launches; without it they may run in any order.
- **`in_ranges![]`**: requires every live count to be within its captured size.
- **`requires![..]`** (without `at`): a size-only condition checked on the row.
- **Size arithmetic**: sums and products of names, plus `div_ceil(a, b)`, `div_floor(a, b)`, `round_up(a, b)`. Exact division `a / b` must leave no remainder.

## Slots

| Syntax | Meaning |
| --- | --- |
| `slot: io.x`, or `slot` when names match | Buffer that the contract only reads or only writes |
| `slot: &x`, `slot: &mut x` | This launch reads `x` / writes `x` (required for scratch, `InOut!`, and outputs) |
| `slot: both(x)` | This launch both reads and writes `x` |
| `slot: &flat(x, n)`, `slot: reads(io.x, view)` | Reads a specific view of `x` where shape alone is insufficient |
| `slot: io.kv + S.V_AT` | Buffer starting at a byte offset; declare what is read in `reads![at l: ..]` |
| `slot: x as f32` | Reinterprets bytes as another format (only where the table declares the target type) |
| `slot: NULL` | Null pointer passed by the caller (omit pointers the build never reads) |
| `slot: ROWS * WIDTH`, `slot: true` | Size or boolean flag, in the parameter's exact type |
| `slot: bits(EPS_BITS)`, `slot: bits64(ONE_BITS)` | Raw bits of an `f32` (`u32`) or `f64` (`u64`) |
| `slot: tmap(io.a, [K, 0])` | Tensor map, innermost dimension first; `0` means known only at launch |
| `params: fields { size: .. }` | Struct passed by value (`fields { 0: .., 3: .. }` for numbered fields) |
| `..unified_strides::<bf16, S, BIAS_ROW>()` | Slots filled by a slot part |

## Buffers (in a part)

| Syntax | Meaning |
| --- | --- |
| `In![F; n, W]` | One row of width `W` per item (`n` is a live count) |
| `In![F; VOCAB, W]` | Full table |
| `In![F; n, W; stride NEXT]` | Rows spaced `NEXT` elements apart |
| `Out!`, `InOut!` | Written with a value; read and written |
| `Index!` | Index words written by the kernel (meaning given only by `ensures!`) |
| `Scratch!`, `Unread!` | Written, read, then dead; written and never read |
| `Pool!`, `Table!`, `Store!`, `Flag!` | KV pool; block table; indexed state rows; error word |
| `Facts![i32; n]` | Referenced only in facts; need not be passed to any launch |

A part takes its launches first (`l: Launch`, or `measured: Launches` for several), and the contract passes them: `gated_silu(l, io)`, `attend([a, b], l, io)`.

## Values

- `items![n];` once to declare the item count, then inputs in operator order: `let [x, w] = ports![x, flat(w, n)];` (a bare name is one row per item; `flat(w, n)` broadcasts all of `w` to each of the `n` rows).
- `y = op("coral/rms-norm", [words], [x, w]);` with the operator's own words in order. `let z: [_; WIDTH] = op(..)` is an unstored intermediate value.
- `store(..)` and `gather(..)` replace `op` for values kept for later steps or copied to another place.
- `port![x[i][e][t < n, _ < 1, e < W] where ..]` and `output![..]` when shape alone does not describe what is read. Coordinates are `[item, member, element, pinned]`. For pools or strides, index by byte: `kv[S.V_AT + size(F) * el][..]`.
- View modifiers: `live c` (items that store), `where c` (valid points), `pin r (own(t, r))` (owning request), `when has[r]` (present only when `has[r] == 1`), `members n`, `scaled s[byte]` (quantization scale), `holds F` (format in a pool), `key(place, r, x)` (which step's value a cell holds).
- Never divide a coordinate; split it into two: `(p, i) = split(j, S.PAGE)` means `j == S.PAGE * p + i`.
- `view![..]` names a view; `let own = |t, r| ..;` names a condition; `let [a, b] = pieces![x: A, B];` splits a row into parts.

## Facts (at their launch)

- `requires![at l: ..]` and `ensures![at l: ..]`. In a facts-only part, write `facts![..]` and attach the launch at the call site: `requires![at l: kv_rows::<PAGE, n, pages>(slots)]`.
- `forall |t < n| guard ==> fact`, `distinct |..| x`, `apart(|..| a, |..| b)`. Use `&&`, never chained `a <= b < c`.
- `reads![at l: view]`, `writes![at l: view]` for accesses not visible from slots.
- Bound every index word at the first launch that reads it: `forall |t < n| 0 <= ids[t] && ids[t] < VOCAB`.
- Every word past live items that a kernel reads needs its own fact. Never write a store without one.
- `keyed![w]` (in a facts part) declares that the words of `w` identify the items.
- `masked![view where ..]` declares positions a block loads and masks; use `masked![none]` if none. Masked positions are not part of any input.
- A launch may read `x` after earlier launches that it waits for are stated to write every byte that it reads. Several writes count together only if their bounds are plain numbers and their steps are told from the longest to the shortest; otherwise, and with live rows in several pieces, state the read in the same blocks as the writes, one view for each.
- `written_inside![at l: all_of(x)]`: checked that launch `l` is stated to write `x`; believed that it writes `x` before it reads `x`.
- `changes_nothing![at l: all_of(x)]`: checked that launch `l` is also stated to write `x` and that no launch leaves a fact about `x`; believed that whatever stands in `x` changes no result.
- Read the kernel's source first and cite file and line in a comment. Both forms apply only to a buffer that is neither an input nor an output, that no asked fact refers to, and whose words no view uses to find a place. Any named read that is not needed is refused.
- `requires_for_value![at l: ..]` asks a fact needed only for the stated result; no memory address may depend on it, and plans that state no values omit it. The builder refuses a contract that asks the same fact both marked and unmarked; a range counts as two facts (its lower and upper bounds), so a marked range and an unmarked range sharing a lower bound are also refused.
- `once![at l: ..]` allows a launch to run once per step for all callers asking the same.
- `covers![gather(..)]` names the operator whose stored value this kernel copies when the part does not.

## Cross-step state

A step reads request `r`'s state from row `from[r]` and writes the new state to `to[r]` (which may match); when `has[r] == 0`, no prior cell is read. `let prev = carry(old, item() - starts[pinned()] - 1);` refers to the previous row's value. See `std/kernels/h100-recurrent/src/contracts/rows/recurrent_runs.rs` and `std/kernels/contract-parts/src/recurrent.rs`.

## Multiple GPUs

- `#[kernel_contract(ranks = WORLD, ..)]` covers all ranks together. `x.on(q)` selects rank `q`'s buffer: `for q in 0..WORLD { output![..] = ..; }`.
- `call(build, each![q < WORLD: { slot: x.on(q), .. }])` is one collective across all ranks (only collectives where every rank waits for the others; broadcasts are refused).
- `mirror![view of other]` states that this rank's buffer holds another rank's values. `idle![x.on(q)]` marks buffers held on a rank that no launch reads.
- `alike = WORLD` means every rank runs identically on its own buffers.

## What is checked and when

- **`rustc`**: checks that every form is in `forms.rs` and that builder call types match.
- **`Builder::finish`** (when building a row): checks every slot once by exact name and type, every size against its width, every build constant, every buffer's read/write/init order, every fact's buffers at its launch, and every index bound.
- **CPU tests**: `cargo test -p coral-test-planted-texts` (refuses planted faults beside your contract), `cargo test -p coral-test-contract-answers` (pins contract digests; see [tests/contract-answers/README.md](../../../tests/contract-answers/README.md)), and `std/kernels/<gpu>/tests/declared.rs`.

Host checks do **not** catch two swapped buffers of the same format and size, or a bound wider than a step can reach. Always verify those on a GPU.
