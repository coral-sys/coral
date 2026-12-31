//! What the CPU's kernels compute of a text with pictures: the parts that the contracts of the
//! cards are made of (coral-kernel-contract-parts), at the sizes of the tiny model. So a plan for
//! the CPU asks the engine for the same tables, by the same facts.
use super::builds::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::attention::groups_listed;
use coral_kernel_contract_parts::attention_group::attend_group;
use coral_kernel_contract_parts::paged::PagedKv;
use coral_kernel_contract_parts::table::{lookup_none_auxiliary, lookup_or_auxiliary};

/// A layer's pages in the tiny model: six query heads over two key heads of 8, 4 positions a page,
/// the keys before the values.
pub const TINY: PagedKv = PagedKv {
    HEADS: 6,
    KV_HEADS: 2,
    HEAD: 8,
    PAGE: 4,
    Q: 48,
    KV: 16,
    PAGE_BYTES: 512,
    K_AT: 0,
    V_AT: 256,
    MAX_LEN: 64,
    TABLE_ROW: 16,
    MAX_SLOTS: 32,
    MAX_PAGES: (1 << 31) / 4 - 1,
};

/// A word's row of the table times `NUM / DEN`, or the row of a picture that the word stands for.
#[kernel_contract(
    { binary: EMBED, VOCAB: 32, WIDTH: 24, NUM: 10_273_905, DEN: 2_097_152, PLACES: 4, UNITS: 16, on: UNSERVED },
    { binary: EMBED, VOCAB: 32, WIDTH: 24, NUM: 10_273_905, DEN: 2_097_152, PLACES: 4, UNITS: 2, on: UNSERVED },
)]
pub fn embed_auxiliary<
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const PLACES: usize,
    const UNITS: usize,
    rows: Live<ROWS>,
>(
    io: lookup_or_auxiliary::Buffers<f32, VOCAB, WIDTH, NUM, DEN, PLACES, UNITS, rows>,
) {
    let l = launch(
        [ROWS],
        binary {
            at: &io.at,
            kept: &io.kept,
            table: &io.table,
            out: &mut io.out,
            vocab: VOCAB,
            many: UNITS * PLACES,
            width: WIDTH,
            num: NUM,
            den: DEN,
        },
    );
    lookup_or_auxiliary(l, io);
    in_ranges![];
}

/// The same for a record in which no word stands for a picture's row: the kernel is given the table
/// in the place of the kept rows, and no such row.
#[kernel_contract(
    { binary: EMBED, VOCAB: 32, WIDTH: 24, NUM: 10_273_905, DEN: 2_097_152, PLACES: 4, NONE: 0, on: UNSERVED },
)]
pub fn embed_none_auxiliary<
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const PLACES: usize,
    const NONE: usize,
    rows: Live<ROWS>,
>(
    io: lookup_none_auxiliary::Buffers<f32, VOCAB, WIDTH, NUM, DEN, PLACES, rows>,
) {
    let l = launch(
        [ROWS],
        binary {
            at: &io.tok,
            kept: io.table,
            table: &io.table,
            out: &mut io.out,
            vocab: VOCAB,
            many: NONE,
            width: WIDTH,
            num: NUM,
            den: DEN,
        },
    );
    lookup_none_auxiliary(l, io);
    in_ranges![];
}

/// Attention of a record with pictures over a whole request: up to `RANGES` runs of positions a
/// request are the pictures that the step computes.
#[kernel_contract(
    { binary: ATTENTION, S: TINY, WINDOW: 64, SPAN: 64, GROUP: 4, RANGES: 4, ENDS: 2, SCALED: true, DIVISOR: 12, SEEN: 0, on: UNSERVED },
)]
pub fn attend_whole<
    const S: PagedKv,
    const WINDOW: usize,
    const SPAN: usize,
    const GROUP: usize,
    const RANGES: usize,
    const ENDS: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const SEEN: usize,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_group::Buffers<f32, S, WINDOW, SPAN, SCALED, DIVISOR, rows, requests, pages, slots>,
    runs: In![i32; REQS, RANGES, ENDS],
    from: Facts![i32; REQS],
) {
    let l = launch(
        [ROWS],
        binary {
            out: &mut io.out,
            q: &io.q,
            k: io.kv + S.K_AT,
            v: io.kv + S.V_AT,
            table: &io.table,
            lens: &io.listed,
            starts: &io.starts,
            runs: &runs,
            requests: REQS,
            heads: S.HEADS,
            kv_heads: S.KV_HEADS,
            dim: S.HEAD,
            entries: S.TABLE_ROW,
            page: S.PAGE,
            page_bytes: S.PAGE_BYTES,
            window: SEEN,
            most: RANGES,
            divisor: DIVISOR,
        },
    );
    checks![WINDOW == S.MAX_LEN, SPAN == S.MAX_LEN,];
    requires![at l:
        groups_listed::<RANGES, ENDS, GROUP, rows, requests>(runs, io.listed, io.starts, io.lens, from, io.high),
        forall |r < requests| from[r] == S.PAGE * io.first[r],
    ];
    attend_group(l, io);
    in_ranges![];
}

/// The same over the last `WINDOW` positions of a row's own and its whole picture, with a table and
/// lengths that count from the first page kept.
#[kernel_contract(
    { binary: ATTENTION, S: TINY, WINDOW: 8, GROUP: 4, SPAN: 11, RANGES: 4, ENDS: 2, SCALED: true, DIVISOR: 12, on: UNSERVED },
)]
pub fn attend_window<
    const S: PagedKv,
    const WINDOW: usize,
    const GROUP: usize,
    const SPAN: usize,
    const RANGES: usize,
    const ENDS: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend_group::Buffers<f32, S, WINDOW, SPAN, SCALED, DIVISOR, rows, requests, pages, slots>,
    runs: In![i32; REQS, RANGES, ENDS],
    from: Facts![i32; REQS],
) {
    let l = launch(
        [ROWS],
        binary {
            out: &mut io.out,
            q: &io.q,
            k: io.kv + S.K_AT,
            v: io.kv + S.V_AT,
            table: &io.table,
            lens: &io.listed,
            starts: &io.starts,
            runs: &runs,
            requests: REQS,
            heads: S.HEADS,
            kv_heads: S.KV_HEADS,
            dim: S.HEAD,
            entries: S.TABLE_ROW,
            page: S.PAGE,
            page_bytes: S.PAGE_BYTES,
            window: WINDOW,
            most: RANGES,
            divisor: DIVISOR,
        },
    );
    checks![SPAN + 1 == WINDOW + GROUP, GROUP <= WINDOW,];
    requires![at l:
        groups_listed::<RANGES, ENDS, GROUP, rows, requests>(runs, io.listed, io.starts, io.lens, from, io.high),
        forall |r < requests| from[r] == S.PAGE * io.first[r],
    ];
    attend_group(l, io);
    in_ranges![];
}
