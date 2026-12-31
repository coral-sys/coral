//! The joins of a value split over two ranks.
use crate::binaries::code::*;
use crate::binaries::coll::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::joint::{all_reduce, concat, words_of_one};

/// The sum of both ranks' partial rows, in place.
#[kernel_contract(
    ranks = WORLD,
    { binary: RCCL_TREE_ALL_REDUCE_SUM_H4096_BF16, WORLD: 2, WIDTH: 4096, on: TWO_GPU },
    { binary: RCCL_TREE_ALL_REDUCE_SUM_H5376_BF16, WORLD: 2, WIDTH: 5376, on: UNSERVED },
)]
pub fn sum_join<const WORLD: usize, const WIDTH: usize, rows: Live<ROWS>>(
    io: all_reduce::Buffers<bf16, WORLD, WIDTH, rows>,
) {
    call(
        binary,
        each![q < WORLD: { buffer: both(io.part.on(q)), count: ROWS * WIDTH }],
    );
    in_ranges![];
    all_reduce(io);
}

/// The head's logits side by side: the all-gather, then this project's permute on each rank. With
/// `PICKED`, token `p` is token `pick_rows[p]`; the table's facts stand at the all-gather.
///
/// The last row is a draft head's. The permute's build has the model's width in its name alone; the
/// width is a word of the launch.
#[kernel_contract(
    ranks = WORLD,
    { gather: RCCL_TREE_ALL_GATHER_W2_VH64128_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH64128, WORLD: 2, WIDTH: 64_128, PICKED: true, on: TWO_GPU_MIXED },
    { gather: RCCL_TREE_ALL_GATHER_W2_VH64128_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH64128, WORLD: 2, WIDTH: 64_128, PICKED: false, on: TWO_GPU_DECODE },
    { gather: RCCL_TREE_ALL_GATHER_W2_VH131104_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH131104, WORLD: 2, WIDTH: 131_104, PICKED: true, on: UNSERVED },
    { gather: RCCL_TREE_ALL_GATHER_W2_VH131104_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH131104, WORLD: 2, WIDTH: 131_104, PICKED: false, on: UNSERVED },
    { gather: RCCL_TREE_ALL_GATHER_W2_VH16000_BF16, permute: LOGITS_PERMUTE_BF16_W2_VH64128, WORLD: 2, WIDTH: 16_000, PICKED: false, on: UNSERVED },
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

/// The tokens that rank `FROM` sampled, on every rank, for the step after. An all-gather and not a
/// broadcast: the root of a small broadcast may end before the other rank started. The call has no
/// 8-byte integer, so a word goes as `ELEMS` int32. It moves `ROOM` words of each rank in every
/// class, the most picks a record of any class makes, so that the step after finds them at one
/// place whatever class made them. With `PICKED`, token `p` is that of token `pick_rows[p]`. A
/// class with more picks than `ROOM` is refused: its tokens would lie in the words of the other
/// rank.
#[kernel_contract(
    ranks = WORLD,
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2_I32, WORLD: 2, FROM: 0, IDLE: 1, ROOM: 32, ELEMS: 2, VOCAB: 128_256, PICKED: true, on: TWO_GPU_MIXED },
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2_I32, WORLD: 2, FROM: 0, IDLE: 1, ROOM: 32, ELEMS: 2, VOCAB: 128_256, PICKED: false, on: TWO_GPU_DECODE },
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2_I32, WORLD: 2, FROM: 0, IDLE: 1, ROOM: 32, ELEMS: 2, VOCAB: 262_208, PICKED: true, on: UNSERVED },
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2_I32, WORLD: 2, FROM: 0, IDLE: 1, ROOM: 32, ELEMS: 2, VOCAB: 262_208, PICKED: false, on: UNSERVED },
)]
pub fn word_join<
    const WORLD: usize,
    const FROM: usize,
    const IDLE: usize,
    const ROOM: usize,
    const ELEMS: usize,
    const VOCAB: usize,
    const PICKED: bool,
    emitted: Live<PICKS>,
    rows: Param,
>(
    io: words_of_one::Buffers<WORLD, FROM, IDLE, ROOM, emitted>,
    #[when(PICKED)] pick_rows: Facts![i32; emitted],
) {
    covers![gather("coral/sample", [VOCAB])];
    let sent = call(
        binary,
        each![q < WORLD: { send: &io.send.on(q), recv: &mut io.recv.on(q), count: ELEMS * ROOM }],
    );
    in_ranges![];
    if PICKED {
        requires![at sent: picks::<emitted, rows>(pick_rows)];
    }
    words_of_one(io);
}

/// [`word_join`] of the draft tokens that rank `FROM` made, for the next pass of a draft head that
/// has rows for some tokens alone.
#[kernel_contract(
    ranks = WORLD,
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2_I32, WORLD: 2, FROM: 0, IDLE: 1, ROOM: 32, ELEMS: 2, ROWS_OF_HEAD: 32_000, on: UNSERVED },
)]
pub fn draft_word_join<
    const WORLD: usize,
    const FROM: usize,
    const IDLE: usize,
    const ROOM: usize,
    const ELEMS: usize,
    const ROWS_OF_HEAD: usize,
    emitted: Live<PICKS>,
>(
    io: words_of_one::Buffers<WORLD, FROM, IDLE, ROOM, emitted>,
) {
    covers![gather("coral/lookup", [1, ROWS_OF_HEAD, 1])];
    call(
        binary,
        each![q < WORLD: { send: &io.send.on(q), recv: &mut io.recv.on(q), count: ELEMS * ROOM }],
    );
    words_of_one(io);
    in_ranges![];
}
