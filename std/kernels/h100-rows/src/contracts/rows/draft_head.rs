//! The small steps of a trained draft head, one layer of its own beside the model: this project's
//! kernels (`kernels/sm90-draft-head`). No H100 has run them yet.
//!
//! Each launch of ours has a block a row and reads and writes that row alone. A row past the live
//! ones is computed from whatever stands there, and nobody reads it.
use crate::binaries::code::*;
use crate::picks::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::draft::head_start;
use coral_kernel_contract_parts::row::{sum_of_two_terms, turned_rows};
use coral_kernel_contract_parts::sampler::largest;

/// What the head's layer reads, in three launches as one contract: the word's row and the model's
/// side by side, cuBLASLt's product of both, and the bias. A plan builder chooses by the operator
/// and its sizes, so a contract of the bias alone would stand beside [`add_rows`] for the same
/// operator.
///
/// The first copies `FOUR` numbers at a time and gives zeros for a word outside the table, so a row
/// past the live ones may hold any. The product is rounded before the bias: PyTorch rounds the two
/// at once, by a pick of cuBLASLt's (beta 1) that is recorded for no shape here. The build of the
/// product is the one of Qwen3.6's output projection, of the same shape: a pick does not go by the
/// weights.
#[kernel_contract(
    { start: DRAFT_HEAD_INPUT_BF16, into: each LT_Q36_OUT, bias: ADD_ROWS_BF16, VOCAB: 102_400, WIDTH: 2048, TERMS: 2, FOUR: 4, on: UNSERVED },
)]
pub fn draft_head_start<
    const VOCAB: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const FOUR: usize,
    tokens: Live<ROWS>,
    into: Each<ROWS>,
    WORKSPACE_MAX: Of<into>,
>(
    io: head_start::Buffers<bf16, VOCAB, WIDTH, TERMS, tokens>,
    joined: Scratch![bf16; ROWS, WIDTH + WIDTH],
    projected: Scratch![bf16; ROWS, WIDTH],
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    checks![WIDTH % FOUR == 0];
    built(into {
        K: WIDTH + WIDTH,
        N: WIDTH,
    });
    let started = launch(
        [ROWS],
        start {
            ids: &io.tok,
            table: &io.table,
            row: &io.row,
            out: &mut joined,
            vocab: VOCAB,
            width: WIDTH,
        },
    );
    let multiplied = call(into {
        weight: &flat(io.w, ROWS),
        x: &joined,
        d: &mut projected,
        rows: ROWS,
        workspace: space(workspace),
        workspace_bytes: WORKSPACE_MAX,
    })
    .after(started);
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at multiplied: all_of(workspace)];
    launch(
        [ROWS],
        bias {
            a: &projected,
            b: &flat(io.b, ROWS),
            y: &mut io.out,
            width: WIDTH,
            b_stride: 0,
        },
    )
    .after(multiplied);
    head_start(started, io);
    in_ranges![];
}

/// The head's last sum, which no norm follows.
#[kernel_contract({ binary: ADD_ROWS_BF16, WIDTH: 2048, TERMS: 2, PAIR: 2, on: UNSERVED })]
pub fn add_rows<const WIDTH: usize, const TERMS: usize, const PAIR: usize, rows: Live<ROWS>>(
    io: sum_of_two_terms::Buffers<bf16, WIDTH, TERMS, rows>,
) {
    checks![WIDTH % PAIR == 0];
    launch(
        [ROWS],
        binary {
            a: &io.a,
            b: &io.b,
            y: &mut io.y,
            width: WIDTH,
            b_stride: WIDTH,
        },
    );
    sum_of_two_terms(io);
    in_ranges![];
}

/// The turn of the head's key or query, each a product of its own.
#[kernel_contract({ binary: TURN_ROWS_BF16, HEADS: 16, HEAD: 128, PAIR: 2, on: UNSERVED })]
pub fn turn_rows<const HEADS: usize, const HEAD: usize, const PAIR: usize, rows: Live<ROWS>>(
    io: turned_rows::Buffers<bf16, HEADS, HEAD, rows>,
) {
    checks![HEAD % PAIR == 0];
    launch(
        [ROWS],
        binary {
            x: &io.x,
            cos: &io.cos,
            sin: &io.sin,
            y: &mut io.y,
            heads: HEADS,
            head: HEAD,
        },
    );
    turned_rows(io);
    in_ranges![];
}

/// The head's draft token, in one launch for any vocabulary. A NaN counts as minus infinity, as in
/// vLLM's pick (`first_largest`).
#[kernel_contract({ binary: FIRST_LARGEST_BF16, VOCAB: 102_400, on: UNSERVED })]
pub fn first_largest_at_once<const VOCAB: usize, emitted: Live<PICKS>>(
    io: largest::Buffers<bf16, VOCAB, emitted>,
) {
    let l = launch(
        [PICKS],
        binary {
            x: &io.logits,
            out: &mut io.out,
            width: VOCAB,
        },
    );
    largest(l, io);
    in_ranges![];
}
