//! What two cards hand each other while each computes half of a picture's rows.
use crate::binaries::coll::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::joint::{rows_of_first, whole_of_parts};

/// The rows of the whole picture on both cards, from each card's half: the norm that the keys and
/// the values are made of, and the last one. An item is a picture, `WIDTH` the numbers of one
/// card's rows. The library puts the cards' parts one behind the other, so the build takes one
/// picture.
#[kernel_contract(
    ranks = WORLD,
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2359296_BF16, WORLD: 2, WIDTH: 2_359_296, on: UNSERVED },
)]
pub fn picture_rows_join<const WORLD: usize, const WIDTH: usize, rows: Live<ROWS>>(
    io: whole_of_parts::Buffers<bf16, WORLD, WIDTH, rows>,
) {
    call(
        binary,
        each![q < WORLD: { send: &io.part.on(q), recv: &mut io.whole.on(q), count: WIDTH }],
    );
    requires![ROWS == 1];
    in_ranges![];
    whole_of_parts(io);
}

/// The patches that card 0 made, on both cards. An all-gather, as for the sampled token: nothing is
/// said of what card 1 sent.
#[kernel_contract(
    ranks = WORLD,
    { binary: RCCL_TREE_ALL_GATHER_W2_VH2408448_BF16, WORLD: 2, CHANNELS: 3, GRID: 64, PATCH: 14, on: UNSERVED },
)]
pub fn patches_join<
    const WORLD: usize,
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    rows: Live<ROWS>,
>(
    io: rows_of_first::Buffers<bf16, WORLD, { CHANNELS * GRID * PATCH * GRID * PATCH }, rows>,
) {
    covers![gather(
        "coral/swap-axes",
        [GRID, CHANNELS * PATCH, GRID, PATCH]
    )];
    call(
        binary,
        each![q < WORLD: { send: &io.send.on(q), recv: writes(io.recv.on(q), blocks(io.recv.on(q), WORLD)), count: ROWS * CHANNELS * GRID * PATCH * GRID * PATCH }],
    );
    in_ranges![];
    rows_of_first(io);
}
