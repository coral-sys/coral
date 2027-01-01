//! Written by `make_eight.py` from `v4_search.toml`: change that.
//! **DeepSeek-V4-Flash's search of the index on eight chips**: each has the whole index and scores
//! a part of a text's entries, and one choice is made of the eight lists.
use super::v4_tables::before_rows;
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::index::{closed_blocks, IndexRows};
use coral_kernel_contract_parts::paged::{lengths, rows_by_request};

/// The best `CHOSEN` entries of each row's text, all where no more blocks are closed at its
/// position. Rank `k` turns and rounds the row's `S.HEADS` queries of its own copy and scores the
/// text's entries of runs `k`, `k + RANKS` and so on, `RUN` entries each: `PLACES` at the most.
/// **How many there are is a node of its own**, without rounding: it says which of the scores the
/// choice may take, and scores may be rounded in any way. It stands behind them in the rank's list.
/// **One choice is made of all eight lists**, a truth for each entry of the longest text, 32 in a
/// whole number, and every rank stores it.
///
/// `closed_4[t]` entries can be read at row `t`, and `before_4[r]` of request `r`'s were kept
/// before the step. The launch reads all pages that the table names, whichever entries are chosen.
#[part]
pub fn choices_of_entries<
    F: Format,
    const S: IndexRows,
    const CHOSEN: usize,
    const RUN: usize,
    const PLACES: usize,
    const TABLE_ROWS: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    q0: In![F; n, S.HEADS * S.WIDTH],
    q1: In![F; n, S.HEADS * S.WIDTH],
    q2: In![F; n, S.HEADS * S.WIDTH],
    q3: In![F; n, S.HEADS * S.WIDTH],
    q4: In![F; n, S.HEADS * S.WIDTH],
    q5: In![F; n, S.HEADS * S.WIDTH],
    q6: In![F; n, S.HEADS * S.WIDTH],
    q7: In![F; n, S.HEADS * S.WIDTH],
    weight0: In![F; n, S.HEADS],
    weight1: In![F; n, S.HEADS],
    weight2: In![F; n, S.HEADS],
    weight3: In![F; n, S.HEADS],
    weight4: In![F; n, S.HEADS],
    weight5: In![F; n, S.HEADS],
    weight6: In![F; n, S.HEADS],
    weight7: In![F; n, S.HEADS],
    pos: In![i64; n],
    turns0: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns1: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns2: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns3: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns4: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns5: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns6: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    turns7: In![f32; TABLE_ROWS, S.PAIRS + S.PAIRS],
    index0: Pool![u8; pages],
    index1: Pool![u8; pages],
    index2: Pool![u8; pages],
    index3: Pool![u8; pages],
    index4: Pool![u8; pages],
    index5: Pool![u8; pages],
    index6: Pool![u8; pages],
    index7: Pool![u8; pages],
    index_scales0: Pool![f32; pages],
    index_scales1: Pool![f32; pages],
    index_scales2: Pool![f32; pages],
    index_scales3: Pool![f32; pages],
    index_scales4: Pool![f32; pages],
    index_scales5: Pool![f32; pages],
    index_scales6: Pool![f32; pages],
    index_scales7: Pool![f32; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    closed_4: In![i32; ROWS],
    before_4: Facts![i32; REQS],
    told0: Out![u32; n, RANKS * PLACES / 32],
    told1: Out![u32; n, RANKS * PLACES / 32],
    told2: Out![u32; n, RANKS * PLACES / 32],
    told3: Out![u32; n, RANKS * PLACES / 32],
    told4: Out![u32; n, RANKS * PLACES / 32],
    told5: Out![u32; n, RANKS * PLACES / 32],
    told6: Out![u32; n, RANKS * PLACES / 32],
    told7: Out![u32; n, RANKS * PLACES / 32],
) {
    checks![
        RANKS == 8,
        RUN == 32,
        S.WIDTH == S.STAYS + S.PAIRS + S.PAIRS,
        S.MAX_LEN == S.BLOCK * S.EACH * S.TABLE_ROW,
        S.EACH * S.TABLE_ROW == RANKS * PLACES
    ];
    items![n];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let page_at = |r, p| S.PAGE_BYTES * table[r * S.TABLE_ROW + p];
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        REQS <= held,
        held <= S.MAX_SLOTS,
        forall |x < held * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        closed_blocks::<{ S.BLOCK }, { S.EACH * S.TABLE_ROW }, n, s>(closed_4, lens, starts),
        before_rows::<{ S.BLOCK }, s>(before_4, lens, starts),
        forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS,
    ];
    let [pos] = ports![pos];
    reads![at l:
        index0[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales0[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query0, weight0, turns0] = ports![q0, weight0, flat(turns0, n)];
    let codes0 = port![
        index0[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales0 = port![
        index_scales0[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles0: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns0],
    );
    let cos0: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles0]);
    let sin0: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles0],
    );
    let stays0: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query0]);
    let ends0: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query0],
    );
    let turned0: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends0, cos0, sin0],
    );
    let whole0: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays0, turned0],
    );
    let rounded0: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole0],
    );
    let scores0: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 0, PLACES],
        [rounded0, weight0, codes0, scales0],
    );
    let count0: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 0, PLACES], [scales0]);
    let list0: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores0, count0]);
    reads![at l:
        index1[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales1[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query1, weight1, turns1] = ports![q1, weight1, flat(turns1, n)];
    let codes1 = port![
        index1[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales1 = port![
        index_scales1[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles1: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns1],
    );
    let cos1: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles1]);
    let sin1: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles1],
    );
    let stays1: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query1]);
    let ends1: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query1],
    );
    let turned1: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends1, cos1, sin1],
    );
    let whole1: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays1, turned1],
    );
    let rounded1: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole1],
    );
    let scores1: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 1, PLACES],
        [rounded1, weight1, codes1, scales1],
    );
    let count1: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 1, PLACES], [scales1]);
    let list1: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores1, count1]);
    reads![at l:
        index2[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales2[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query2, weight2, turns2] = ports![q2, weight2, flat(turns2, n)];
    let codes2 = port![
        index2[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales2 = port![
        index_scales2[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles2: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns2],
    );
    let cos2: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles2]);
    let sin2: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles2],
    );
    let stays2: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query2]);
    let ends2: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query2],
    );
    let turned2: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends2, cos2, sin2],
    );
    let whole2: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays2, turned2],
    );
    let rounded2: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole2],
    );
    let scores2: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 2, PLACES],
        [rounded2, weight2, codes2, scales2],
    );
    let count2: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 2, PLACES], [scales2]);
    let list2: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores2, count2]);
    reads![at l:
        index3[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales3[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query3, weight3, turns3] = ports![q3, weight3, flat(turns3, n)];
    let codes3 = port![
        index3[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales3 = port![
        index_scales3[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles3: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns3],
    );
    let cos3: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles3]);
    let sin3: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles3],
    );
    let stays3: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query3]);
    let ends3: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query3],
    );
    let turned3: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends3, cos3, sin3],
    );
    let whole3: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays3, turned3],
    );
    let rounded3: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole3],
    );
    let scores3: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 3, PLACES],
        [rounded3, weight3, codes3, scales3],
    );
    let count3: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 3, PLACES], [scales3]);
    let list3: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores3, count3]);
    reads![at l:
        index4[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales4[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query4, weight4, turns4] = ports![q4, weight4, flat(turns4, n)];
    let codes4 = port![
        index4[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales4 = port![
        index_scales4[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles4: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns4],
    );
    let cos4: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles4]);
    let sin4: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles4],
    );
    let stays4: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query4]);
    let ends4: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query4],
    );
    let turned4: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends4, cos4, sin4],
    );
    let whole4: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays4, turned4],
    );
    let rounded4: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole4],
    );
    let scores4: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 4, PLACES],
        [rounded4, weight4, codes4, scales4],
    );
    let count4: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 4, PLACES], [scales4]);
    let list4: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores4, count4]);
    reads![at l:
        index5[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales5[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query5, weight5, turns5] = ports![q5, weight5, flat(turns5, n)];
    let codes5 = port![
        index5[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales5 = port![
        index_scales5[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles5: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns5],
    );
    let cos5: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles5]);
    let sin5: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles5],
    );
    let stays5: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query5]);
    let ends5: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query5],
    );
    let turned5: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends5, cos5, sin5],
    );
    let whole5: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays5, turned5],
    );
    let rounded5: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole5],
    );
    let scores5: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 5, PLACES],
        [rounded5, weight5, codes5, scales5],
    );
    let count5: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 5, PLACES], [scales5]);
    let list5: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores5, count5]);
    reads![at l:
        index6[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales6[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query6, weight6, turns6] = ports![q6, weight6, flat(turns6, n)];
    let codes6 = port![
        index6[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales6 = port![
        index_scales6[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles6: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns6],
    );
    let cos6: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles6]);
    let sin6: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles6],
    );
    let stays6: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query6]);
    let ends6: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query6],
    );
    let turned6: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends6, cos6, sin6],
    );
    let whole6: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays6, turned6],
    );
    let rounded6: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole6],
    );
    let scores6: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 6, PLACES],
        [rounded6, weight6, codes6, scales6],
    );
    let count6: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 6, PLACES], [scales6]);
    let list6: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores6, count6]);
    reads![at l:
        index7[page_at(r, p) + b][r < REQS, p < S.TABLE_ROW, b < S.EACH * S.WIDTH],
        index_scales7[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * b][r < REQS, p < S.TABLE_ROW, b < S.EACH],
    ];
    let [query7, weight7, turns7] = ports![q7, weight7, flat(turns7, n)];
    let codes7 = port![
        index7[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let scales7 = port![
        index_scales7[size(f32) * S.EACH * table[r * S.TABLE_ROW + p] + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed_4[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed_4[t]
    ];
    let angles7: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, S.PAIRS + S.PAIRS],
        [pos, turns7],
    );
    let cos7: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles7]);
    let sin7: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles7],
    );
    let stays7: [_; S.HEADS * S.STAYS] =
        op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [query7]);
    let ends7: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [query7],
    );
    let turned7: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends7, cos7, sin7],
    );
    let whole7: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays7, turned7],
    );
    let rounded7: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole7],
    );
    let scores7: [_; PLACES] = op(
        "coral/block-scores",
        [S.HEADS, S.WIDTH, S.BLOCK, S.WIDTH, RUN, RANKS, 7, PLACES],
        [rounded7, weight7, codes7, scales7],
    );
    let count7: [_; 1] = op("coral/entries-of-part", [RUN, RANKS, 7, PLACES], [scales7]);
    let list7: [_; PLACES + 1] = op("coral/concat", [1, PLACES, 1], [scores7, count7]);
    let truths: [_; RANKS * PLACES / 32] = op(
        "coral/choice-by-scores",
        [RANKS, CHOSEN, RUN, PLACES],
        [list0, list1, list2, list3, list4, list5, list6, list7],
    );
    told0 = truths;
    told1 = truths;
    told2 = truths;
    told3 = truths;
    told4 = truths;
    told5 = truths;
    told6 = truths;
    told7 = truths;
}
