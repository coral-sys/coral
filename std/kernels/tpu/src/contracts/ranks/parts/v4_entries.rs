//! Written by `make_eight.py` from `v4_entries.toml`: change that.
//! **DeepSeek-V4-Flash's entries of closed blocks, a rank's own in each rank's pools**
//! ([`crate::pools::v4`]).
use crate::pools::v4::{ScaledRows, CompressorRows};
use super::v4_tables::{closing_rows, had_rows};
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::index::{closed_blocks, IndexRows};
use coral_kernel_contract_parts::kept::slid_rows;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request, slots_of};

/// The entry of a block of `BLOCK` positions, made and kept in the row that ends it: the mean of
/// the values that are kept for the last `WINDOW` positions, `BLOCK` times one more than `BEFORE`,
/// or of all where there are fewer, weighted by the softmax of the kept gates; its norm; its last
/// numbers turned by the block's first position, and the first rounded to `BITS` bits, with a power
/// of two, `2^-LEAST` or more, for `S.SCALE` of them. Any other row keeps nothing.
///
/// **Each rank makes `PART` of its numbers**, of the values and gates that it keeps: a number of an
/// entry hangs on the gates for that number alone. The ranks' parts side by side are the entry,
/// which each rank norms, turns, rounds and stores whole. Made of two blocks, a rank has its eighth
/// of each half of a raw row.
///
/// **Two stores.** The raw rows give old pages back: `first[r]` pages of request `r` have left,
/// `low[t]` is the first position that row `t` reads and `listed[r]` the positions on the pages
/// that are left. Of the rows that row `t` reads `had[t]` were kept before the step, and the others
/// are the step's own. The entries' store keeps every page; a page has `S.PAGE` entries, and
/// `slots_2[t]` is row `t`'s place among positions, `BLOCK` for each entry. **So the entry that row
/// `t` makes is number `(slots_2[t] + 1) / BLOCK - 1` of the store**, where `slots_2[t] + 1` is a
/// multiple of `BLOCK`, and two rows never make one entry, since no two have one place.
///
/// **The host names the rows that end a block**, `which`, so a text makes an entry for each of
/// these and for no other row.
///
/// **A row's position is its place by the length of its request**, for a text that finds the
/// block's rows by `pos`. **An entry in which any number is none** is stored with every scale byte
/// 255, and the bytes behind the scales are written as zeros: both as
/// [`super::v4_stores::window_rows`] has them.
#[part]
pub fn entry_rows<
    F: Format,
    const W: CompressorRows,
    const S: ScaledRows,
    const BLOCK: usize,
    const BEFORE: usize,
    const WINDOW: usize,
    const PART: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TABLE_ROWS: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    raw_pages: Live<PAGES, 1>,
    pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    l: Launch,
    raw0: Pool![f32; raw_pages],
    raw1: Pool![f32; raw_pages],
    raw2: Pool![f32; raw_pages],
    raw3: Pool![f32; raw_pages],
    raw4: Pool![f32; raw_pages],
    raw5: Pool![f32; raw_pages],
    raw6: Pool![f32; raw_pages],
    raw7: Pool![f32; raw_pages],
    table: Table![i32; REQS of held <= W.MAX_SLOTS, W.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    had: Facts![i32; ROWS],
    listed: In![i32; REQS],
    which: In![i32; div_ceil(ROWS, BLOCK) + REQS],
    nth: Facts![i32; ROWS],
    closed_4: Facts![i32; ROWS],
    weight0: In![F; S.STAYS + S.TURNED],
    weight1: In![F; S.STAYS + S.TURNED],
    weight2: In![F; S.STAYS + S.TURNED],
    weight3: In![F; S.STAYS + S.TURNED],
    weight4: In![F; S.STAYS + S.TURNED],
    weight5: In![F; S.STAYS + S.TURNED],
    weight6: In![F; S.STAYS + S.TURNED],
    weight7: In![F; S.STAYS + S.TURNED],
    pos: In![i64; n],
    turns0: In![f32; TABLE_ROWS, S.TURNED],
    turns1: In![f32; TABLE_ROWS, S.TURNED],
    turns2: In![f32; TABLE_ROWS, S.TURNED],
    turns3: In![f32; TABLE_ROWS, S.TURNED],
    turns4: In![f32; TABLE_ROWS, S.TURNED],
    turns5: In![f32; TABLE_ROWS, S.TURNED],
    turns6: In![f32; TABLE_ROWS, S.TURNED],
    turns7: In![f32; TABLE_ROWS, S.TURNED],
    coded0: Pool![u8; pages],
    coded1: Pool![u8; pages],
    coded2: Pool![u8; pages],
    coded3: Pool![u8; pages],
    coded4: Pool![u8; pages],
    coded5: Pool![u8; pages],
    coded6: Pool![u8; pages],
    coded7: Pool![u8; pages],
    turned0: Pool![F; pages],
    turned1: Pool![F; pages],
    turned2: Pool![F; pages],
    turned3: Pool![F; pages],
    turned4: Pool![F; pages],
    turned5: Pool![F; pages],
    turned6: Pool![F; pages],
    turned7: Pool![F; pages],
    slots_2: In![i64; n],
    table_2: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
) {
    checks![
        RANKS == 8,
        WINDOW == (1 + BEFORE) * BLOCK,
        RANKS * PART == S.STAYS + S.TURNED,
        W.WIDTH == (1 + BEFORE) * PART,
        S.STAYS + S.STAYS / S.SCALE + 1 <= S.ROW,
        S.TURNED_AT + size(F) * S.TURNED <= S.TURNED_ROW
    ];
    items![n];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ W.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ W.PAGE }, { W.TABLE_ROW }, { W.MAX_LEN }, { W.MAX_SLOTS }, WINDOW, n, s, raw_pages, held>(
            table, lens, starts, first, low, listed
        ),
        slots_of::<{ S.PAGE * BLOCK }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots_2, table_2, lens, starts
        ),

        forall |t < n| -1 <= slots_2[t],
        REQS <= held,
        held <= W.MAX_SLOTS,
        had_rows::<n, s>(had, low, lens, starts),
        closed_blocks::<BLOCK, { div_ceil(S.MAX_LEN, BLOCK) }, n, s>(closed_4, lens, starts),
        closing_rows::<BLOCK, n, s>(which, nth, closed_4, lens, starts),
        forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1]
            ==> lens[r] - starts[r + 1] + t <= pos[t] && pos[t] <= lens[r] - starts[r + 1] + t,
    ];
    reads![at l: live_rows(slots_2)];
    let [pos] = ports![pos];
    reads![at l:
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values0 = port![
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates0 = port![
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes0 = view![
        coded0[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales0 = view![
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats0 = view![
        turned0[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded0[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned0[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight0, turns0] = ports![flat(weight0, n), flat(turns0, n)];
    let part0: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values0, gates0],
    );
    reads![at l:
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values1 = port![
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates1 = port![
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes1 = view![
        coded1[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales1 = view![
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats1 = view![
        turned1[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded1[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned1[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight1, turns1] = ports![flat(weight1, n), flat(turns1, n)];
    let part1: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values1, gates1],
    );
    reads![at l:
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values2 = port![
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates2 = port![
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes2 = view![
        coded2[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales2 = view![
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats2 = view![
        turned2[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded2[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned2[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight2, turns2] = ports![flat(weight2, n), flat(turns2, n)];
    let part2: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values2, gates2],
    );
    reads![at l:
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values3 = port![
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates3 = port![
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes3 = view![
        coded3[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales3 = view![
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats3 = view![
        turned3[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded3[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned3[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight3, turns3] = ports![flat(weight3, n), flat(turns3, n)];
    let part3: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values3, gates3],
    );
    reads![at l:
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values4 = port![
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates4 = port![
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes4 = view![
        coded4[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales4 = view![
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats4 = view![
        turned4[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded4[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned4[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight4, turns4] = ports![flat(weight4, n), flat(turns4, n)];
    let part4: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values4, gates4],
    );
    reads![at l:
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values5 = port![
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates5 = port![
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes5 = view![
        coded5[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales5 = view![
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats5 = view![
        turned5[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded5[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned5[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight5, turns5] = ports![flat(weight5, n), flat(turns5, n)];
    let part5: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values5, gates5],
    );
    reads![at l:
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values6 = port![
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates6 = port![
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes6 = view![
        coded6[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales6 = view![
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats6 = view![
        turned6[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded6[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned6[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight6, turns6] = ports![flat(weight6, n), flat(turns6, n)];
    let part6: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values6, gates6],
    );
    reads![at l:
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values7 = port![
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates7 = port![
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes7 = view![
        coded7[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales7 = view![
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats7 = view![
        turned7[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded7[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned7[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight7, turns7] = ports![flat(weight7, n), flat(turns7, n)];
    let part7: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values7, gates7],
    );
    let parts = list![part0, part1, part2, part3, part4, part5, part6, part7];
    let made = over(
        "coral/concat",
        [1],
        [PART; RANKS],
        parts,
        S.STAYS + S.TURNED,
    );
    let normed0: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight0],
    );
    let angles0: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns0],
    );
    let cos0: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles0]);
    let sin0: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles0],
    );
    let stays0: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed0],
    );
    let made_codes0: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays0]);
    let made_scales0: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays0]);
    let ends0: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed0],
    );
    let made_floats0: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends0, cos0, sin0],
    );
    output![codes0] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes0,
    );
    output![scales0] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales0,
    );
    output![floats0] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats0,
    );
    let normed1: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight1],
    );
    let angles1: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns1],
    );
    let cos1: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles1]);
    let sin1: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles1],
    );
    let stays1: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed1],
    );
    let made_codes1: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays1]);
    let made_scales1: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays1]);
    let ends1: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed1],
    );
    let made_floats1: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends1, cos1, sin1],
    );
    output![codes1] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes1,
    );
    output![scales1] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales1,
    );
    output![floats1] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats1,
    );
    let normed2: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight2],
    );
    let angles2: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns2],
    );
    let cos2: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles2]);
    let sin2: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles2],
    );
    let stays2: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed2],
    );
    let made_codes2: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays2]);
    let made_scales2: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays2]);
    let ends2: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed2],
    );
    let made_floats2: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends2, cos2, sin2],
    );
    output![codes2] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes2,
    );
    output![scales2] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales2,
    );
    output![floats2] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats2,
    );
    let normed3: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight3],
    );
    let angles3: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns3],
    );
    let cos3: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles3]);
    let sin3: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles3],
    );
    let stays3: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed3],
    );
    let made_codes3: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays3]);
    let made_scales3: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays3]);
    let ends3: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed3],
    );
    let made_floats3: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends3, cos3, sin3],
    );
    output![codes3] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes3,
    );
    output![scales3] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales3,
    );
    output![floats3] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats3,
    );
    let normed4: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight4],
    );
    let angles4: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns4],
    );
    let cos4: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles4]);
    let sin4: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles4],
    );
    let stays4: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed4],
    );
    let made_codes4: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays4]);
    let made_scales4: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays4]);
    let ends4: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed4],
    );
    let made_floats4: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends4, cos4, sin4],
    );
    output![codes4] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes4,
    );
    output![scales4] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales4,
    );
    output![floats4] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats4,
    );
    let normed5: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight5],
    );
    let angles5: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns5],
    );
    let cos5: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles5]);
    let sin5: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles5],
    );
    let stays5: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed5],
    );
    let made_codes5: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays5]);
    let made_scales5: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays5]);
    let ends5: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed5],
    );
    let made_floats5: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends5, cos5, sin5],
    );
    output![codes5] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes5,
    );
    output![scales5] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales5,
    );
    output![floats5] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats5,
    );
    let normed6: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight6],
    );
    let angles6: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns6],
    );
    let cos6: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles6]);
    let sin6: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles6],
    );
    let stays6: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed6],
    );
    let made_codes6: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays6]);
    let made_scales6: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays6]);
    let ends6: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed6],
    );
    let made_floats6: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends6, cos6, sin6],
    );
    output![codes6] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes6,
    );
    output![scales6] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales6,
    );
    output![floats6] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats6,
    );
    let normed7: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight7],
    );
    let angles7: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns7],
    );
    let cos7: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles7]);
    let sin7: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles7],
    );
    let stays7: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed7],
    );
    let made_codes7: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays7]);
    let made_scales7: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays7]);
    let ends7: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed7],
    );
    let made_floats7: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends7, cos7, sin7],
    );
    output![codes7] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes7,
    );
    output![scales7] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales7,
    );
    output![floats7] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats7,
    );
}

/// [`entry_rows`] with the count of closed blocks by the name that those of 128 positions have.
#[part]
pub fn entry_rows_of_128<
    F: Format,
    const W: CompressorRows,
    const S: ScaledRows,
    const BLOCK: usize,
    const BEFORE: usize,
    const WINDOW: usize,
    const PART: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TABLE_ROWS: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    raw_pages: Live<PAGES, 1>,
    pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    l: Launch,
    raw0: Pool![f32; raw_pages],
    raw1: Pool![f32; raw_pages],
    raw2: Pool![f32; raw_pages],
    raw3: Pool![f32; raw_pages],
    raw4: Pool![f32; raw_pages],
    raw5: Pool![f32; raw_pages],
    raw6: Pool![f32; raw_pages],
    raw7: Pool![f32; raw_pages],
    table: Table![i32; REQS of held <= W.MAX_SLOTS, W.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    had: Facts![i32; ROWS],
    listed: In![i32; REQS],
    which: In![i32; div_ceil(ROWS, BLOCK) + REQS],
    nth: Facts![i32; ROWS],
    closed_128: Facts![i32; ROWS],
    weight0: In![F; S.STAYS + S.TURNED],
    weight1: In![F; S.STAYS + S.TURNED],
    weight2: In![F; S.STAYS + S.TURNED],
    weight3: In![F; S.STAYS + S.TURNED],
    weight4: In![F; S.STAYS + S.TURNED],
    weight5: In![F; S.STAYS + S.TURNED],
    weight6: In![F; S.STAYS + S.TURNED],
    weight7: In![F; S.STAYS + S.TURNED],
    pos: In![i64; n],
    turns0: In![f32; TABLE_ROWS, S.TURNED],
    turns1: In![f32; TABLE_ROWS, S.TURNED],
    turns2: In![f32; TABLE_ROWS, S.TURNED],
    turns3: In![f32; TABLE_ROWS, S.TURNED],
    turns4: In![f32; TABLE_ROWS, S.TURNED],
    turns5: In![f32; TABLE_ROWS, S.TURNED],
    turns6: In![f32; TABLE_ROWS, S.TURNED],
    turns7: In![f32; TABLE_ROWS, S.TURNED],
    coded0: Pool![u8; pages],
    coded1: Pool![u8; pages],
    coded2: Pool![u8; pages],
    coded3: Pool![u8; pages],
    coded4: Pool![u8; pages],
    coded5: Pool![u8; pages],
    coded6: Pool![u8; pages],
    coded7: Pool![u8; pages],
    turned0: Pool![F; pages],
    turned1: Pool![F; pages],
    turned2: Pool![F; pages],
    turned3: Pool![F; pages],
    turned4: Pool![F; pages],
    turned5: Pool![F; pages],
    turned6: Pool![F; pages],
    turned7: Pool![F; pages],
    slots_2: In![i64; n],
    table_2: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
) {
    checks![
        RANKS == 8,
        WINDOW == (1 + BEFORE) * BLOCK,
        RANKS * PART == S.STAYS + S.TURNED,
        W.WIDTH == (1 + BEFORE) * PART,
        S.STAYS + S.STAYS / S.SCALE + 1 <= S.ROW,
        S.TURNED_AT + size(F) * S.TURNED <= S.TURNED_ROW
    ];
    items![n];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ W.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ W.PAGE }, { W.TABLE_ROW }, { W.MAX_LEN }, { W.MAX_SLOTS }, WINDOW, n, s, raw_pages, held>(
            table, lens, starts, first, low, listed
        ),
        slots_of::<{ S.PAGE * BLOCK }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots_2, table_2, lens, starts
        ),

        forall |t < n| -1 <= slots_2[t],
        REQS <= held,
        held <= W.MAX_SLOTS,
        had_rows::<n, s>(had, low, lens, starts),
        closed_blocks::<BLOCK, { div_ceil(S.MAX_LEN, BLOCK) }, n, s>(closed_128, lens, starts),
        closing_rows::<BLOCK, n, s>(which, nth, closed_128, lens, starts),
        forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1]
            ==> lens[r] - starts[r + 1] + t <= pos[t] && pos[t] <= lens[r] - starts[r + 1] + t,
    ];
    reads![at l: live_rows(slots_2)];
    let [pos] = ports![pos];
    reads![at l:
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values0 = port![
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates0 = port![
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes0 = view![
        coded0[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales0 = view![
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats0 = view![
        turned0[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded0[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned0[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight0, turns0] = ports![flat(weight0, n), flat(turns0, n)];
    let part0: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values0, gates0],
    );
    reads![at l:
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values1 = port![
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates1 = port![
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes1 = view![
        coded1[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales1 = view![
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats1 = view![
        turned1[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded1[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned1[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight1, turns1] = ports![flat(weight1, n), flat(turns1, n)];
    let part1: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values1, gates1],
    );
    reads![at l:
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values2 = port![
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates2 = port![
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes2 = view![
        coded2[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales2 = view![
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats2 = view![
        turned2[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded2[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned2[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight2, turns2] = ports![flat(weight2, n), flat(turns2, n)];
    let part2: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values2, gates2],
    );
    reads![at l:
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values3 = port![
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates3 = port![
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes3 = view![
        coded3[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales3 = view![
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats3 = view![
        turned3[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded3[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned3[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight3, turns3] = ports![flat(weight3, n), flat(turns3, n)];
    let part3: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values3, gates3],
    );
    reads![at l:
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values4 = port![
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates4 = port![
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes4 = view![
        coded4[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales4 = view![
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats4 = view![
        turned4[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded4[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned4[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight4, turns4] = ports![flat(weight4, n), flat(turns4, n)];
    let part4: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values4, gates4],
    );
    reads![at l:
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values5 = port![
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates5 = port![
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes5 = view![
        coded5[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales5 = view![
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats5 = view![
        turned5[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded5[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned5[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight5, turns5] = ports![flat(weight5, n), flat(turns5, n)];
    let part5: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values5, gates5],
    );
    reads![at l:
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values6 = port![
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates6 = port![
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes6 = view![
        coded6[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales6 = view![
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats6 = view![
        turned6[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded6[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned6[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight6, turns6] = ports![flat(weight6, n), flat(turns6, n)];
    let part6: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values6, gates6],
    );
    reads![at l:
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values7 = port![
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates7 = port![
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes7 = view![
        coded7[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales7 = view![
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats7 = view![
        turned7[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    writes![at l:
        coded7[S.ROW * (S.PAGE * p + i) + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        turned7[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el]
            [t < n, _ < 1, el < S.TURNED, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight7, turns7] = ports![flat(weight7, n), flat(turns7, n)];
    let part7: [_; PART] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, PART, code(F)],
        [values7, gates7],
    );
    let parts = list![part0, part1, part2, part3, part4, part5, part6, part7];
    let made = over(
        "coral/concat",
        [1],
        [PART; RANKS],
        parts,
        S.STAYS + S.TURNED,
    );
    let normed0: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight0],
    );
    let angles0: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns0],
    );
    let cos0: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles0]);
    let sin0: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles0],
    );
    let stays0: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed0],
    );
    let made_codes0: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays0]);
    let made_scales0: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays0]);
    let ends0: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed0],
    );
    let made_floats0: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends0, cos0, sin0],
    );
    output![codes0] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes0,
    );
    output![scales0] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales0,
    );
    output![floats0] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats0,
    );
    let normed1: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight1],
    );
    let angles1: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns1],
    );
    let cos1: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles1]);
    let sin1: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles1],
    );
    let stays1: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed1],
    );
    let made_codes1: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays1]);
    let made_scales1: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays1]);
    let ends1: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed1],
    );
    let made_floats1: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends1, cos1, sin1],
    );
    output![codes1] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes1,
    );
    output![scales1] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales1,
    );
    output![floats1] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats1,
    );
    let normed2: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight2],
    );
    let angles2: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns2],
    );
    let cos2: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles2]);
    let sin2: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles2],
    );
    let stays2: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed2],
    );
    let made_codes2: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays2]);
    let made_scales2: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays2]);
    let ends2: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed2],
    );
    let made_floats2: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends2, cos2, sin2],
    );
    output![codes2] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes2,
    );
    output![scales2] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales2,
    );
    output![floats2] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats2,
    );
    let normed3: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight3],
    );
    let angles3: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns3],
    );
    let cos3: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles3]);
    let sin3: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles3],
    );
    let stays3: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed3],
    );
    let made_codes3: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays3]);
    let made_scales3: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays3]);
    let ends3: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed3],
    );
    let made_floats3: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends3, cos3, sin3],
    );
    output![codes3] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes3,
    );
    output![scales3] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales3,
    );
    output![floats3] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats3,
    );
    let normed4: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight4],
    );
    let angles4: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns4],
    );
    let cos4: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles4]);
    let sin4: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles4],
    );
    let stays4: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed4],
    );
    let made_codes4: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays4]);
    let made_scales4: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays4]);
    let ends4: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed4],
    );
    let made_floats4: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends4, cos4, sin4],
    );
    output![codes4] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes4,
    );
    output![scales4] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales4,
    );
    output![floats4] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats4,
    );
    let normed5: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight5],
    );
    let angles5: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns5],
    );
    let cos5: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles5]);
    let sin5: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles5],
    );
    let stays5: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed5],
    );
    let made_codes5: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays5]);
    let made_scales5: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays5]);
    let ends5: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed5],
    );
    let made_floats5: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends5, cos5, sin5],
    );
    output![codes5] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes5,
    );
    output![scales5] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales5,
    );
    output![floats5] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats5,
    );
    let normed6: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight6],
    );
    let angles6: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns6],
    );
    let cos6: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles6]);
    let sin6: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles6],
    );
    let stays6: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed6],
    );
    let made_codes6: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays6]);
    let made_scales6: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays6]);
    let ends6: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed6],
    );
    let made_floats6: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends6, cos6, sin6],
    );
    output![codes6] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes6,
    );
    output![scales6] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales6,
    );
    output![floats6] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats6,
    );
    let normed7: [_; S.STAYS + S.TURNED] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.TURNED, EPS_NUM, EPS_DEN, code(F)],
        [made, weight7],
    );
    let angles7: [_; S.TURNED] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.TURNED, BLOCK - 1],
        [pos, turns7],
    );
    let cos7: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles7]);
    let sin7: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles7],
    );
    let stays7: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, 0, S.STAYS],
        [normed7],
    );
    let made_codes7: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays7]);
    let made_scales7: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays7]);
    let ends7: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [normed7],
    );
    let made_floats7: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends7, cos7, sin7],
    );
    output![codes7] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes7,
    );
    output![scales7] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales7,
    );
    output![floats7] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats7,
    );
}

/// The index's entry of a block, made and kept in the row that ends it, as [`entry_rows`] makes an
/// entry of the attention: the mean of the values kept for the last `WINDOW` positions, weighted by
/// the softmax of the kept gates; its norm; its last numbers turned by the block's first position.
/// **All of it is then rounded**, to `BITS` bits with one power of two, `2^-LEAST` or more, so an
/// entry is two values, its codes and its scale in 32 bits, each in an array of its own. A
/// number of it that is none has the code 7F, where `coral/fp8-e4m3` has no number, and not the
/// scale: that is a number there, and says nothing. The raw
/// rows are those of the attention's compressor's lines, from number `W.AT` of each on. All else,
/// the two stores with their tables, the closing rows and the place that an entry goes to, is as
/// [`entry_rows`] has it.
#[part]
pub fn index_entry_rows<
    F: Format,
    const W: CompressorRows,
    const S: IndexRows,
    const BEFORE: usize,
    const WINDOW: usize,
    const PART: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TABLE_ROWS: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    raw_pages: Live<PAGES, 1>,
    pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    l: Launch,
    raw0: Pool![f32; raw_pages],
    raw1: Pool![f32; raw_pages],
    raw2: Pool![f32; raw_pages],
    raw3: Pool![f32; raw_pages],
    raw4: Pool![f32; raw_pages],
    raw5: Pool![f32; raw_pages],
    raw6: Pool![f32; raw_pages],
    raw7: Pool![f32; raw_pages],
    table: Table![i32; REQS of held <= W.MAX_SLOTS, W.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    had: Facts![i32; ROWS],
    listed: In![i32; REQS],
    which: In![i32; div_ceil(ROWS, S.BLOCK) + REQS],
    nth: Facts![i32; ROWS],
    closed_4: Facts![i32; ROWS],
    weight0: In![F; S.WIDTH],
    weight1: In![F; S.WIDTH],
    weight2: In![F; S.WIDTH],
    weight3: In![F; S.WIDTH],
    weight4: In![F; S.WIDTH],
    weight5: In![F; S.WIDTH],
    weight6: In![F; S.WIDTH],
    weight7: In![F; S.WIDTH],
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
    slots_2: In![i64; n],
    table_2: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
) {
    checks![
        RANKS == 8,
        S.WIDTH == S.STAYS + S.PAIRS + S.PAIRS,
        RANKS * PART == S.WIDTH,
        W.WIDTH == (1 + BEFORE) * PART,
        WINDOW == (1 + BEFORE) * S.BLOCK
    ];
    items![n];
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ W.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ W.PAGE }, { W.TABLE_ROW }, { W.MAX_LEN }, { W.MAX_SLOTS }, WINDOW, n, s, raw_pages, held>(
            table, lens, starts, first, low, listed
        ),
        slots_of::<{ S.EACH * S.BLOCK }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots_2, table_2, lens, starts
        ),

        forall |t < n| -1 <= slots_2[t],
        REQS <= held,
        held <= W.MAX_SLOTS,
        had_rows::<n, s>(had, low, lens, starts),
        closed_blocks::<{ S.BLOCK }, { div_ceil(S.MAX_LEN, S.BLOCK) }, n, s>(closed_4, lens, starts),
        closing_rows::<{ S.BLOCK }, n, s>(which, nth, closed_4, lens, starts),
        forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1]
            ==> lens[r] - starts[r + 1] + t <= pos[t] && pos[t] <= lens[r] - starts[r + 1] + t,
    ];
    reads![at l: live_rows(slots_2)];
    let [pos] = ports![pos];
    reads![at l:
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values0 = port![
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates0 = port![
        raw0[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes0 = view![
        index0[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales0 = view![
        index_scales0[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index0[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales0[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight0, turns0] = ports![flat(weight0, n), flat(turns0, n)];
    let part0: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values0, gates0],
    );
    reads![at l:
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values1 = port![
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates1 = port![
        raw1[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes1 = view![
        index1[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales1 = view![
        index_scales1[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index1[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales1[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight1, turns1] = ports![flat(weight1, n), flat(turns1, n)];
    let part1: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values1, gates1],
    );
    reads![at l:
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values2 = port![
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates2 = port![
        raw2[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes2 = view![
        index2[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales2 = view![
        index_scales2[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index2[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales2[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight2, turns2] = ports![flat(weight2, n), flat(turns2, n)];
    let part2: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values2, gates2],
    );
    reads![at l:
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values3 = port![
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates3 = port![
        raw3[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes3 = view![
        index3[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales3 = view![
        index_scales3[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index3[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales3[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight3, turns3] = ports![flat(weight3, n), flat(turns3, n)];
    let part3: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values3, gates3],
    );
    reads![at l:
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values4 = port![
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates4 = port![
        raw4[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes4 = view![
        index4[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales4 = view![
        index_scales4[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index4[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales4[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight4, turns4] = ports![flat(weight4, n), flat(turns4, n)];
    let part4: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values4, gates4],
    );
    reads![at l:
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values5 = port![
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates5 = port![
        raw5[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes5 = view![
        index5[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales5 = view![
        index_scales5[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index5[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales5[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight5, turns5] = ports![flat(weight5, n), flat(turns5, n)];
    let part5: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values5, gates5],
    );
    reads![at l:
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values6 = port![
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates6 = port![
        raw6[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes6 = view![
        index6[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales6 = view![
        index_scales6[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index6[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales6[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight6, turns6] = ports![flat(weight6, n), flat(turns6, n)];
    let part6: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values6, gates6],
    );
    reads![at l:
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * j + W.AT + b)]
            [r < REQS, i < W.PAGE * W.TABLE_ROW, b < W.WIDTH + W.WIDTH, (p, j) = split(i, W.PAGE)],
    ];
    let values7 = port![
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates7 = port![
        raw7[size(f32) * W.ROW * W.PAGE * table[r * W.TABLE_ROW + p] + size(f32) * (W.ROW * i + W.AT + W.WIDTH + el)]
            [t < n, j < WINDOW, el < W.WIDTH, r < s, p < W.TABLE_ROW, i < W.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && W.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - W.PAGE * (first[r] + p) - i <= 0
            && W.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let codes7 = view![
        index7[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales7 = view![
        index_scales7[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    writes![at l:
        index7[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        index_scales7[size(f32) * (S.EACH * p + i) + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight7, turns7] = ports![flat(weight7, n), flat(turns7, n)];
    let part7: [_; PART] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, PART, code(F)],
        [values7, gates7],
    );
    let parts = list![part0, part1, part2, part3, part4, part5, part6, part7];
    let made = over("coral/concat", [1], [PART; RANKS], parts, S.WIDTH);
    let normed0: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight0],
    );
    let angles0: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns0],
    );
    let cos0: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles0]);
    let sin0: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles0],
    );
    let stays0: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed0]);
    let ends0: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed0],
    );
    let turned0: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends0, cos0, sin0],
    );
    let whole0: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays0, turned0],
    );
    let made_codes0: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole0]);
    let made_scales0: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole0]);
    output![codes0] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes0,
    );
    output![scales0] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales0,
    );
    let normed1: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight1],
    );
    let angles1: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns1],
    );
    let cos1: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles1]);
    let sin1: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles1],
    );
    let stays1: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed1]);
    let ends1: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed1],
    );
    let turned1: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends1, cos1, sin1],
    );
    let whole1: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays1, turned1],
    );
    let made_codes1: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole1]);
    let made_scales1: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole1]);
    output![codes1] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes1,
    );
    output![scales1] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales1,
    );
    let normed2: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight2],
    );
    let angles2: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns2],
    );
    let cos2: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles2]);
    let sin2: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles2],
    );
    let stays2: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed2]);
    let ends2: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed2],
    );
    let turned2: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends2, cos2, sin2],
    );
    let whole2: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays2, turned2],
    );
    let made_codes2: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole2]);
    let made_scales2: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole2]);
    output![codes2] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes2,
    );
    output![scales2] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales2,
    );
    let normed3: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight3],
    );
    let angles3: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns3],
    );
    let cos3: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles3]);
    let sin3: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles3],
    );
    let stays3: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed3]);
    let ends3: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed3],
    );
    let turned3: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends3, cos3, sin3],
    );
    let whole3: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays3, turned3],
    );
    let made_codes3: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole3]);
    let made_scales3: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole3]);
    output![codes3] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes3,
    );
    output![scales3] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales3,
    );
    let normed4: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight4],
    );
    let angles4: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns4],
    );
    let cos4: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles4]);
    let sin4: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles4],
    );
    let stays4: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed4]);
    let ends4: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed4],
    );
    let turned4: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends4, cos4, sin4],
    );
    let whole4: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays4, turned4],
    );
    let made_codes4: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole4]);
    let made_scales4: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole4]);
    output![codes4] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes4,
    );
    output![scales4] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales4,
    );
    let normed5: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight5],
    );
    let angles5: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns5],
    );
    let cos5: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles5]);
    let sin5: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles5],
    );
    let stays5: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed5]);
    let ends5: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed5],
    );
    let turned5: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends5, cos5, sin5],
    );
    let whole5: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays5, turned5],
    );
    let made_codes5: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole5]);
    let made_scales5: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole5]);
    output![codes5] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes5,
    );
    output![scales5] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales5,
    );
    let normed6: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight6],
    );
    let angles6: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns6],
    );
    let cos6: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles6]);
    let sin6: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles6],
    );
    let stays6: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed6]);
    let ends6: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed6],
    );
    let turned6: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends6, cos6, sin6],
    );
    let whole6: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays6, turned6],
    );
    let made_codes6: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole6]);
    let made_scales6: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole6]);
    output![codes6] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes6,
    );
    output![scales6] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales6,
    );
    let normed7: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight7],
    );
    let angles7: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [TABLE_ROWS, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns7],
    );
    let cos7: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles7]);
    let sin7: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles7],
    );
    let stays7: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed7]);
    let ends7: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed7],
    );
    let turned7: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends7, cos7, sin7],
    );
    let whole7: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays7, turned7],
    );
    let made_codes7: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole7]);
    let made_scales7: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole7]);
    output![codes7] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes7,
    );
    output![scales7] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales7,
    );
}
