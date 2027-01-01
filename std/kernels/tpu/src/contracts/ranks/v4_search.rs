//! Written by `make_eight.py` from `v4_search.toml`: change that.
//! **DeepSeek-V4-Flash's search of the index over all eight ranks** ([`super`]).
use crate::binaries::ranks::v4_search::CHOICES;
use crate::pools::v4::{ANGLES, CHOSEN as BEST, INDEX, PLACES as MOST, RUN as ENTRIES};
use super::parts::v4_search::choices_of_entries;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::index::IndexRows;

/// The best 512 entries of each row's text, scored in eight parts and chosen once.
#[kernel_contract(
    { build: each CHOICES, S: INDEX, CHOSEN: BEST, RUN: ENTRIES, PLACES: MOST, TABLE_ROWS: ANGLES, BITS: 8, LEAST: 22, RANKS: 8, on: MESH },
)]
pub fn all_choices_of_entries<
    const S: IndexRows,
    const CHOSEN: usize,
    const RUN: usize,
    const PLACES: usize,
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
    io: choices_of_entries::Buffers<
        bf16,
        S,
        CHOSEN,
        RUN,
        PLACES,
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
        HEADS: S.HEADS,
        WIDTH: S.WIDTH,
        BLOCK: S.BLOCK,
        EACH: S.EACH,
        PAGES,
        REQUESTS: REQS,
        TABLE_ROW: S.TABLE_ROW,
        TABLE_ROWS,
        CHOSEN,
        RUN,
        PLACES,
    });
    let l = launch(
        [1],
        build {
            q0: &io.q0,
            q1: &io.q1,
            q2: &io.q2,
            q3: &io.q3,
            q4: &io.q4,
            q5: &io.q5,
            q6: &io.q6,
            q7: &io.q7,
            weight0: &io.weight0,
            weight1: &io.weight1,
            weight2: &io.weight2,
            weight3: &io.weight3,
            weight4: &io.weight4,
            weight5: &io.weight5,
            weight6: &io.weight6,
            weight7: &io.weight7,
            pos: &io.pos,
            turns0: &flat(io.turns0, ROWS),
            turns1: &flat(io.turns1, ROWS),
            turns2: &flat(io.turns2, ROWS),
            turns3: &flat(io.turns3, ROWS),
            turns4: &flat(io.turns4, ROWS),
            turns5: &flat(io.turns5, ROWS),
            turns6: &flat(io.turns6, ROWS),
            turns7: &flat(io.turns7, ROWS),
            index0: io.index0,
            index1: io.index1,
            index2: io.index2,
            index3: io.index3,
            index4: io.index4,
            index5: io.index5,
            index6: io.index6,
            index7: io.index7,
            index_scales0: io.index_scales0,
            index_scales1: io.index_scales1,
            index_scales2: io.index_scales2,
            index_scales3: io.index_scales3,
            index_scales4: io.index_scales4,
            index_scales5: io.index_scales5,
            index_scales6: io.index_scales6,
            index_scales7: io.index_scales7,
            table: &io.table,
            starts: &io.starts,
            closed_4: &io.closed_4,
            told0: &mut io.told0,
            told1: &mut io.told1,
            told2: &mut io.told2,
            told3: &mut io.told3,
            told4: &mut io.told4,
            told5: &mut io.told5,
            told6: &mut io.told6,
            told7: &mut io.told7,
        },
    );
    choices_of_entries(l, io);
    in_ranges![];
}

#[cfg(test)]
#[path = "v4_search_tests.rs"]
mod tests;
