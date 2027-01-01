//! Written by `make_eight.py` from `v4_stores.toml`: change that.
//! **DeepSeek-V4-Flash's stores over all eight ranks** ([`super`]): what each keeps of a request,
//! in pools of a rank's own.
use crate::binaries::ranks::v4_stores::{RAW_ROWS_128, RAW_ROWS_4, WINDOW_ROWS};
use crate::pools::v4::{ScaledRows, CompressorRows, ANGLES, RAW_128, RAW_4, RAW_INDEX, WINDOW};
use super::parts::v4_stores::{raw_rows, raw_rows_of_two, window_rows};
use coral_kernel_contract_forms::kernel_contract;

/// The row that an attention keeps of each position, in the window's store.
#[kernel_contract(
    { build: each WINDOW_ROWS, S: WINDOW, TABLE_ROWS: ANGLES, BITS: 8, LEAST: 22, RANKS: 8, on: MESH },
)]
pub fn all_window_rows<
    const S: ScaledRows,
    const TABLE_ROWS: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    io: window_rows::Buffers<
        bf16,
        S,
        TABLE_ROWS,
        BITS,
        LEAST,
        RANKS,
        tokens,
        requests,
        pages,
        held,
    >,
) {
    built(build {
        STAYS: S.STAYS,
        TURNED: S.TURNED,
        SCALE: S.SCALE,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROWS,
    });
    let l = launch(
        [1],
        build {
            row0: &io.row0,
            row1: &io.row1,
            row2: &io.row2,
            row3: &io.row3,
            row4: &io.row4,
            row5: &io.row5,
            row6: &io.row6,
            row7: &io.row7,
            pos: &io.pos,
            turns0: &flat(io.turns0, ROWS),
            turns1: &flat(io.turns1, ROWS),
            turns2: &flat(io.turns2, ROWS),
            turns3: &flat(io.turns3, ROWS),
            turns4: &flat(io.turns4, ROWS),
            turns5: &flat(io.turns5, ROWS),
            turns6: &flat(io.turns6, ROWS),
            turns7: &flat(io.turns7, ROWS),
            coded0: io.coded0,
            coded1: io.coded1,
            coded2: io.coded2,
            coded3: io.coded3,
            coded4: io.coded4,
            coded5: io.coded5,
            coded6: io.coded6,
            coded7: io.coded7,
            turned0: io.turned0,
            turned1: io.turned1,
            turned2: io.turned2,
            turned3: io.turned3,
            turned4: io.turned4,
            turned5: io.turned5,
            turned6: io.turned6,
            turned7: io.turned7,
            slots: &io.slots,
        },
    );
    window_rows(l, io);
    in_ranges![];
}

/// The raw rows of a compressor of blocks of 128.
#[kernel_contract(
    { build: each RAW_ROWS_128, S: RAW_128, BLOCK: 128, HIDDEN: 4096, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn all_raw_rows<
    const S: CompressorRows,
    const BLOCK: usize,
    const HIDDEN: usize,
    const TERMS: usize,
    const RANKS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    io: raw_rows::Buffers<S, BLOCK, HIDDEN, TERMS, RANKS, tokens, requests, pages, held>,
) {
    built(build {
        WIDTH: S.WIDTH,
        BLOCK,
        PAGE: S.PAGE,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            values0: &io.values0,
            values1: &io.values1,
            values2: &io.values2,
            values3: &io.values3,
            values4: &io.values4,
            values5: &io.values5,
            values6: &io.values6,
            values7: &io.values7,
            gates0: &io.gates0,
            gates1: &io.gates1,
            gates2: &io.gates2,
            gates3: &io.gates3,
            gates4: &io.gates4,
            gates5: &io.gates5,
            gates6: &io.gates6,
            gates7: &io.gates7,
            places0: &flat(io.places0, ROWS),
            places1: &flat(io.places1, ROWS),
            places2: &flat(io.places2, ROWS),
            places3: &flat(io.places3, ROWS),
            places4: &flat(io.places4, ROWS),
            places5: &flat(io.places5, ROWS),
            places6: &flat(io.places6, ROWS),
            places7: &flat(io.places7, ROWS),
            pos: &io.pos,
            raw0: io.raw0,
            raw1: io.raw1,
            raw2: io.raw2,
            raw3: io.raw3,
            raw4: io.raw4,
            raw5: io.raw5,
            raw6: io.raw6,
            raw7: io.raw7,
            slots: &io.slots,
        },
    );
    raw_rows(l, io);
    in_ranges![];
}

/// The raw rows of blocks of 4: the attention's compressor and its index's, a row for both.
#[kernel_contract(
    { build: each RAW_ROWS_4, S: RAW_4, T: RAW_INDEX, BLOCK: 4, HIDDEN: 4096, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn all_raw_rows_of_two<
    const S: CompressorRows,
    const T: CompressorRows,
    const BLOCK: usize,
    const HIDDEN: usize,
    const TERMS: usize,
    const RANKS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    io: raw_rows_of_two::Buffers<S, T, BLOCK, HIDDEN, TERMS, RANKS, tokens, requests, pages, held>,
) {
    built(build {
        WIDTH: S.WIDTH,
        INDEX: T.WIDTH,
        ROW: S.ROW,
        BLOCK,
        PAGE: S.PAGE,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            values0: &io.values0,
            values1: &io.values1,
            values2: &io.values2,
            values3: &io.values3,
            values4: &io.values4,
            values5: &io.values5,
            values6: &io.values6,
            values7: &io.values7,
            gates0: &io.gates0,
            gates1: &io.gates1,
            gates2: &io.gates2,
            gates3: &io.gates3,
            gates4: &io.gates4,
            gates5: &io.gates5,
            gates6: &io.gates6,
            gates7: &io.gates7,
            values_2_0: &io.values_2_0,
            values_2_1: &io.values_2_1,
            values_2_2: &io.values_2_2,
            values_2_3: &io.values_2_3,
            values_2_4: &io.values_2_4,
            values_2_5: &io.values_2_5,
            values_2_6: &io.values_2_6,
            values_2_7: &io.values_2_7,
            gates_2_0: &io.gates_2_0,
            gates_2_1: &io.gates_2_1,
            gates_2_2: &io.gates_2_2,
            gates_2_3: &io.gates_2_3,
            gates_2_4: &io.gates_2_4,
            gates_2_5: &io.gates_2_5,
            gates_2_6: &io.gates_2_6,
            gates_2_7: &io.gates_2_7,
            places0: &flat(io.places0, ROWS),
            places1: &flat(io.places1, ROWS),
            places2: &flat(io.places2, ROWS),
            places3: &flat(io.places3, ROWS),
            places4: &flat(io.places4, ROWS),
            places5: &flat(io.places5, ROWS),
            places6: &flat(io.places6, ROWS),
            places7: &flat(io.places7, ROWS),
            places_2_0: &flat(io.places_2_0, ROWS),
            places_2_1: &flat(io.places_2_1, ROWS),
            places_2_2: &flat(io.places_2_2, ROWS),
            places_2_3: &flat(io.places_2_3, ROWS),
            places_2_4: &flat(io.places_2_4, ROWS),
            places_2_5: &flat(io.places_2_5, ROWS),
            places_2_6: &flat(io.places_2_6, ROWS),
            places_2_7: &flat(io.places_2_7, ROWS),
            pos: &io.pos,
            raw0: io.raw0,
            raw1: io.raw1,
            raw2: io.raw2,
            raw3: io.raw3,
            raw4: io.raw4,
            raw5: io.raw5,
            raw6: io.raw6,
            raw7: io.raw7,
            slots: &io.slots,
        },
    );
    raw_rows_of_two(l, io);
    in_ranges![];
}

#[cfg(test)]
#[path = "v4_stores_tests.rs"]
mod tests;
