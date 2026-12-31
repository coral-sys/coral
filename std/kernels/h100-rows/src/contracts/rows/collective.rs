//! The joins of a value split over two GPUs or four, on NCCL.
use crate::binaries::code::*;
use crate::binaries::coll::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::joint::{
    all_reduce, choice_of_parts, concat, gather_own_rows, rows_of_first, sum_to_owner,
};

/// The sum of all ranks' partial rows, in place. Over two ranks every algorithm of NCCL rounds it
/// once, so each rank gets the same bytes. Over more the algorithm decides: the row for four is by
/// the tree, which the band table of four names at every size, and which adds the four parts in one
/// order wherever a row lies (`kernels/nccl/README.md`).
#[kernel_contract(
    ranks = WORLD,
    { binary: NCCL_ALL_REDUCE_SUM_H4096_BF16, WORLD: 2, WIDTH: 4096, on: TWO_GPU },
    { binary: NCCL_ALL_REDUCE_SUM_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, on: UNSERVED },
)]
pub fn sum_join<const WORLD: usize, const WIDTH: usize, rows: Live<ROWS>>(
    io: all_reduce::Buffers<bf16, WORLD, WIDTH, rows>,
) {
    call(
        binary,
        each![q < WORLD: { buffer: both(io.part.on(q)), count: ROWS * WIDTH }],
    );
    all_reduce(io);
    in_ranges![];
}

/// The head's logits side by side: the all-gather, whose copy holds one rank's rows after
/// another's, then this project's permute on each rank, one block a row and shard. With `PICKED`,
/// row `p` is token `pick_rows[p]`; the table's facts stand at the all-gather.
#[kernel_contract(
    ranks = WORLD,
    { gather: NCCL_ALL_GATHER_W2_VH64128_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH64128, WORLD: 2, WIDTH: 64_128, PICKED: true, on: TWO_GPU_MIXED },
    { gather: NCCL_ALL_GATHER_W2_VH64128_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH64128, WORLD: 2, WIDTH: 64_128, PICKED: false, on: TWO_GPU_DECODE },
    { gather: NCCL_ALL_GATHER_W4_VH32320_BF16, permute: LOGITS_PERMUTE_BF16_W4_VH32320, WORLD: 4, WIDTH: 32_320, PICKED: true, on: UNSERVED },
    { gather: NCCL_ALL_GATHER_W4_VH32320_BF16, permute: LOGITS_PERMUTE_BF16_W4_VH32320, WORLD: 4, WIDTH: 32_320, PICKED: false, on: UNSERVED },
)]
pub fn head_join<
    const WORLD: usize,
    const WIDTH: usize,
    const PICKED: bool,
    emitted: Live<PICKS>,
    rows: Param,
>(
    io: concat::Buffers<bf16, WORLD, WIDTH, emitted>,
    #[when(PICKED)] pick_rows: Facts![i32; emitted],
) {
    let gathered = call(
        gather,
        each![q < WORLD: {
            send: &io.shard.on(q),
            recv: writes(io.gathered.on(q), blocks(io.gathered.on(q), WORLD)),
            count: PICKS * WIDTH,
        }],
    );
    for q in 0..WORLD {
        launch_on(
            q,
            [PICKS, WORLD],
            permute {
                r#in: reads(io.gathered.on(q), wide_rows(io.gathered.on(q), WORLD)),
                out: &mut io.logits.on(q),
                rows: PICKS,
                vh: WIDTH,
                world: WORLD,
            },
        )
        .after(gathered);
    }
    in_ranges![];
    if PICKED {
        requires![at gathered: picks::<emitted, rows>(pick_rows)];
    }
    concat(io);
}

/// The experts that rank 0's router chose, once more on every rank, so that each rank's part of the
/// experts goes by the one choice of the plan. The other ranks read the copy; rank 0 has the
/// router's own list. No range is asked and none is said: the unit behind it clamps what it forms
/// an address from. `ROUTED` says which operator chose: DeepSeek-V4's `routed-choice`, or
/// `expert-choice` by the softmax.
#[kernel_contract(
    ranks = WORLD,
    { binary: NCCL_ALL_GATHER_W4_VH6_I32, WORLD: 4, EXPERTS: 256, TOP_K: 6, ROUTED: true, on: UNSERVED },
)]
pub fn expert_ids_join<
    const WORLD: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const ROUTED: bool,
    rows: Live<ROWS>,
>(
    io: rows_of_first::Buffers<i32, WORLD, TOP_K, rows>,
) {
    if ROUTED {
        covers![gather("coral/routed-choice", [EXPERTS, TOP_K])];
    } else {
        covers![gather("coral/expert-choice", [EXPERTS, TOP_K, 0, 1, 1])];
    }
    call(
        binary,
        each![q < WORLD: {
            send: &io.send.on(q),
            recv: writes(io.recv.on(q), blocks(io.recv.on(q), WORLD)),
            count: ROWS * TOP_K,
        }],
    );
    rows_of_first(io);
    in_ranges![];
}

/// The words that rank 0 picked, once more on every rank, for a pass of the same record that goes
/// on from them, as the passes of a drafter do. Each row gives one. The call has no 8-byte integer,
/// so a word goes as `ELEMS` int32. The other ranks read the copy; nothing is said of its range:
/// the kernel that takes such a word holds it against the vocabulary.
#[kernel_contract(
    ranks = WORLD,
    { binary: NCCL_ALL_GATHER_W4_VH2_I32, WORLD: 4, ELEMS: 2, VOCAB: 129_280, on: UNSERVED },
)]
pub fn draft_token_join<
    const WORLD: usize,
    const ELEMS: usize,
    const VOCAB: usize,
    rows: Live<ROWS>,
>(
    io: rows_of_first::Buffers<i64, WORLD, 1, rows>,
) {
    covers![gather("coral/sample", [VOCAB])];
    call(
        binary,
        each![q < WORLD: {
            send: &io.send.on(q),
            recv: writes(io.recv.on(q), blocks(io.recv.on(q), WORLD)),
            count: ELEMS * ROWS,
        }],
    );
    rows_of_first(io);
    in_ranges![];
}

/// The last choice of an index that every rank searches a part of: the all-gather of what each
/// found, then this project's launch on each rank, one block a row, which reads the ranks' blocks
/// where they lie. No rank waits for another's choice, and none sends one.
///
/// **Each rank makes the same list**: the launch counts how many places reach a score, takes the
/// lower place of equal ones and writes in the order of the places, so its bytes are fixed by those
/// that it reads, and these the gather made equal. vLLM's choices of the best give an order that
/// their atomics decide. No range is asked and none is said of the numbers: the attention behind it
/// bounds what it forms an address from (`chosen_attention`).
#[kernel_contract(
    ranks = WORLD,
    { gather: NCCL_ALL_GATHER_W4_VH1024_F32, last: V4_LAST_CHOICE_I32, WORLD: 4, CHOSEN: 512, PLACES: 2048, on: UNSERVED },
)]
pub fn choice_of_parts_join<
    const WORLD: usize,
    const CHOSEN: usize,
    const PLACES: usize,
    rows: Live<ROWS>,
>(
    io: choice_of_parts::Buffers<WORLD, CHOSEN, rows>,
) {
    // The launch has a thread for two places.
    checks![WORLD * CHOSEN <= PLACES];
    let gathered = call(
        gather,
        each![q < WORLD: {
            send: &io.told.on(q),
            recv: writes(io.gathered.on(q), blocks(io.gathered.on(q), WORLD)),
            count: ROWS * (CHOSEN + CHOSEN),
        }],
    );
    for q in 0..WORLD {
        launch_on(
            q,
            [ROWS],
            last {
                r#in: reads(io.gathered.on(q), blocks(io.gathered.on(q), WORLD)),
                list: &mut io.choice.on(q),
                rows: ROWS,
                parts: WORLD,
                columns: CHOSEN,
            },
        )
        .after(gathered);
    }
    choice_of_parts(io);
    in_ranges![];
}

/// The first half of the sum of four by rows: each rank keeps the rows that it owns, a quarter of
/// the step's.
#[kernel_contract(
    ranks = WORLD,
    { binary: NCCL_REDUCE_SCATTER_SUM_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, OWN: 128, on: UNSERVED },
    { binary: NCCL_REDUCE_SCATTER_SUM_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, OWN: 256, on: UNSERVED },
    { binary: NCCL_REDUCE_SCATTER_SUM_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, OWN: 512, on: UNSERVED },
    { binary: NCCL_REDUCE_SCATTER_SUM_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, OWN: 1024, on: UNSERVED },
)]
pub fn sum_to_owner_join<
    const WORLD: usize,
    const WIDTH: usize,
    const OWN: usize,
    rows: Live<ROWS>,
>(
    io: sum_to_owner::Buffers<bf16, WORLD, WIDTH, OWN, rows>,
) {
    let l = call(
        binary,
        each![q < WORLD: {
            send: &io.part.on(q),
            recv: io.mine.on(q) + q * (size(bf16) * OWN * WIDTH),
            count: ROWS * WIDTH,
        }],
    );
    sum_to_owner(l, io);
    in_ranges![];
}

/// The second half: the rows that each rank made, on all ranks: normed ones, with the epsilon
/// `EPS_NUM / EPS_DEN`, or those that the last mixing makes of `COPIES` copies, whose norm is a
/// kernel of its own.
#[kernel_contract(
    ranks = WORLD,
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: true, OWN: 128, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: true, OWN: 256, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: true, OWN: 512, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: true, OWN: 1024, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: false, OWN: 128, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: false, OWN: 256, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: false, OWN: 512, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
    { binary: NCCL_ALL_GATHER_W4_H4096_BF16, WORLD: 4, WIDTH: 4096, NORMED: false, OWN: 1024, COPIES: 4, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
)]
pub fn gather_rows_join<
    const WORLD: usize,
    const WIDTH: usize,
    const NORMED: bool,
    const OWN: usize,
    const COPIES: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    c0: Param,
    c1: Param,
    c2: Param,
    c3: Param,
>(
    io: gather_own_rows::Buffers<bf16, WORLD, WIDTH, OWN, c0, c1, c2, c3>,
) {
    if NORMED {
        covers![gather(
            "coral/rms-norm",
            [1, WIDTH, EPS_NUM, EPS_DEN, code(bf16)]
        )];
    } else {
        covers![gather("coral/hyper-in", [COPIES, WIDTH, code(bf16)])];
    }
    let l = call(
        binary,
        each![q < WORLD: {
            send: &io.mine.on(q) + q * (size(bf16) * OWN * WIDTH),
            recv: &mut io.all.on(q),
            count: OWN * WIDTH,
        }],
    );
    gather_own_rows(l, io);
}
