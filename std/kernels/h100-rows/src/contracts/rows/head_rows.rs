//! The rows of the tokens that emit, gathered before the head.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::gather_rows;

/// The embedding's code object under its own entry: the table is the step's rows. They are the
/// values of the model's last norm; `PLUS_ONE` says that it multiplies by `1 + w`, which is an
/// operation of its own.
#[kernel_contract(
    { binary: HEAD_ROWS_BF16, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 100_000, PLUS_ONE: false, on: [ONE_GPU_MIXED, TWO_GPU_MIXED_COPY] },
    { binary: HEAD_ROWS_BF16, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: false, on: UNSERVED },
    { binary: HEAD_ROWS_BF16, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: true, on: UNSERVED },
    { binary: HEAD_ROWS_BF16, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 1_000_000, PLUS_ONE: false, on: UNSERVED },
)]
pub fn head_rows<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const PLUS_ONE: bool,
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
>(
    io: gather_rows::Buffers<bf16, WIDTH, picks, tokens>,
    err: Flag![u32],
) {
    if PLUS_ONE {
        covers![gather(
            "coral/rms-norm-plus-one",
            [1, WIDTH, EPS_NUM, EPS_DEN, code(bf16)]
        )];
    } else {
        covers![gather(
            "coral/rms-norm",
            [1, WIDTH, EPS_NUM, EPS_DEN, code(bf16)]
        )];
    }
    let l = launch(
        [PICKS],
        binary {
            tok: &io.pick_rows,
            table: &io.x,
            out: &mut io.out,
            err: both(err),
            rows: PICKS,
            n: WIDTH,
            vocab: ROWS,
        },
    );
    // `embed.hip`, line 22: the one access is `atomicOr(err, 1u)`, whose old value it drops.
    changes_nothing![at l: all_of(err)];
    gather_rows(l, io);
    in_ranges![];
}
