//! **DeepSeek-V4-Flash's attention over kept rows, a rank's own in each rank's pools**
//! ([`crate::pools::v4`]).
use super::v4_tables::{before_rows, had_rows};
use crate::pools::v4::ScaledRows;
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::index::closed_blocks;
use coral_kernel_contract_parts::kept::slid_rows;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request};

/// A rank's `HEADS` queries over the last `WINDOW` kept rows of their request, their own among
/// them, and over one sink a head: [`coral_kernel_contract_parts::kept::attend_kept`] with the rows
/// as [`super::v4_stores::window_rows`] keeps them.
///
/// The store gives old pages back: `first[r]` pages of request `r` have left, `low[t]` is the first
/// position that row `t` reads and `listed[r]` the positions on the pages that are left. Of the
/// rows that row `t` reads `had[t]` were kept before the step, and the others are the step's own.
///
/// **The launch reads all pages that the table names.** A row that was no number is stored with
/// the scales 255, of which [`super::v4_stores::window_rows`] says why: a port has no number there,
/// and nothing is claimed of a result that the row is in. No place that is read goes by a scale.
#[part]
pub fn attend_window<
    F: Format,
    const S: ScaledRows,
    const HEADS: usize,
    const WINDOW: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    q0: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q1: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q2: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q3: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q4: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q5: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q6: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q7: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    sink0: In![f32; HEADS],
    sink1: In![f32; HEADS],
    sink2: In![f32; HEADS],
    sink3: In![f32; HEADS],
    sink4: In![f32; HEADS],
    sink5: In![f32; HEADS],
    sink6: In![f32; HEADS],
    sink7: In![f32; HEADS],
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
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    had: Facts![i32; ROWS],
    listed: In![i32; REQS],
    out0: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out1: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out2: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out3: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out4: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out5: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out6: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out7: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    checks![RANKS == 8];
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
            table, lens, starts, first, low, listed
        ),
        REQS <= held,
        held <= S.MAX_SLOTS,
        had_rows::<n, s>(had, low, lens, starts),
    ];
    items![n];
    reads![at l:
        coded0[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned0[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query0, own_sink0] = ports![q0, flat(sink0, n)];
    let codes0 = port![
        coded0[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales0 = port![
        coded0[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats0 = port![
        turned0[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out0 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query0, own_sink0, codes0, scales0, floats0],
    );
    reads![at l:
        coded1[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned1[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query1, own_sink1] = ports![q1, flat(sink1, n)];
    let codes1 = port![
        coded1[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales1 = port![
        coded1[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats1 = port![
        turned1[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out1 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query1, own_sink1, codes1, scales1, floats1],
    );
    reads![at l:
        coded2[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned2[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query2, own_sink2] = ports![q2, flat(sink2, n)];
    let codes2 = port![
        coded2[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales2 = port![
        coded2[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats2 = port![
        turned2[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out2 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query2, own_sink2, codes2, scales2, floats2],
    );
    reads![at l:
        coded3[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned3[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query3, own_sink3] = ports![q3, flat(sink3, n)];
    let codes3 = port![
        coded3[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales3 = port![
        coded3[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats3 = port![
        turned3[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out3 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query3, own_sink3, codes3, scales3, floats3],
    );
    reads![at l:
        coded4[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned4[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query4, own_sink4] = ports![q4, flat(sink4, n)];
    let codes4 = port![
        coded4[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales4 = port![
        coded4[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats4 = port![
        turned4[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out4 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query4, own_sink4, codes4, scales4, floats4],
    );
    reads![at l:
        coded5[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned5[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query5, own_sink5] = ports![q5, flat(sink5, n)];
    let codes5 = port![
        coded5[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales5 = port![
        coded5[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats5 = port![
        turned5[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out5 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query5, own_sink5, codes5, scales5, floats5],
    );
    reads![at l:
        coded6[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned6[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query6, own_sink6] = ports![q6, flat(sink6, n)];
    let codes6 = port![
        coded6[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales6 = port![
        coded6[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats6 = port![
        turned6[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out6 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query6, own_sink6, codes6, scales6, floats6],
    );
    reads![at l:
        coded7[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned7[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query7, own_sink7] = ports![q7, flat(sink7, n)];
    let codes7 = port![
        coded7[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales7 = port![
        coded7[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats7 = port![
        turned7[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    out7 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [query7, own_sink7, codes7, scales7, floats7],
    );
}

/// [`attend_window`], and over the entries of every block of `BLOCK` positions that is closed at
/// the row's position, its own block's among them where it ends one: `closed_128[t]` of them, of
/// which `before_128[r]` of request `r` were kept before the step. They stand in arrays of their
/// own, as [`super::v4_entries::entry_rows`] keeps them, by a table of their own, and none is given
/// back.
#[part]
pub fn attend_entries<
    F: Format,
    const S: ScaledRows,
    const E: ScaledRows,
    const HEADS: usize,
    const WINDOW: usize,
    const BLOCK: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    entry_pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    l: Launch,
    q0: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q1: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q2: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q3: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q4: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q5: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q6: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    q7: In![F; n, HEADS * (S.STAYS + S.TURNED)],
    sink0: In![f32; HEADS],
    sink1: In![f32; HEADS],
    sink2: In![f32; HEADS],
    sink3: In![f32; HEADS],
    sink4: In![f32; HEADS],
    sink5: In![f32; HEADS],
    sink6: In![f32; HEADS],
    sink7: In![f32; HEADS],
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
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: In![i32; REQS + 1],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    had: Facts![i32; ROWS],
    listed: In![i32; REQS],
    entries0: Pool![u8; entry_pages],
    entries1: Pool![u8; entry_pages],
    entries2: Pool![u8; entry_pages],
    entries3: Pool![u8; entry_pages],
    entries4: Pool![u8; entry_pages],
    entries5: Pool![u8; entry_pages],
    entries6: Pool![u8; entry_pages],
    entries7: Pool![u8; entry_pages],
    entry_turned0: Pool![F; entry_pages],
    entry_turned1: Pool![F; entry_pages],
    entry_turned2: Pool![F; entry_pages],
    entry_turned3: Pool![F; entry_pages],
    entry_turned4: Pool![F; entry_pages],
    entry_turned5: Pool![F; entry_pages],
    entry_turned6: Pool![F; entry_pages],
    entry_turned7: Pool![F; entry_pages],
    table_2: Table![i32; REQS of held <= E.MAX_SLOTS, E.TABLE_ROW],
    closed_128: In![i32; ROWS],
    before_128: Facts![i32; REQS],
    out0: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out1: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out2: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out3: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out4: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out5: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out6: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
    out7: Out![F; n, HEADS * (S.STAYS + S.TURNED)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    checks![
        RANKS == 8,
        E.STAYS == S.STAYS,
        E.TURNED == S.TURNED,
        E.SCALE == S.SCALE,
        BLOCK * E.PAGE * E.TABLE_ROW == E.MAX_LEN,
        S.MAX_LEN <= E.MAX_LEN
    ];
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
            table, lens, starts, first, low, listed
        ),
        REQS <= held,
        held <= S.MAX_SLOTS,
        had_rows::<n, s>(had, low, lens, starts),
        forall |x < held * E.TABLE_ROW| 0 <= table_2[x] && table_2[x] < entry_pages,
        held <= E.MAX_SLOTS,
        closed_blocks::<BLOCK, { E.PAGE * E.TABLE_ROW }, n, s>(closed_128, lens, starts),
        before_rows::<BLOCK, s>(before_128, lens, starts),
    ];
    items![n];
    reads![at l:
        coded0[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned0[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query0, own_sink0] = ports![q0, flat(sink0, n)];
    let codes0 = port![
        coded0[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales0 = port![
        coded0[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats0 = port![
        turned0[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries0[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned0[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes0 = port![
        entries0[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales0 = port![
        entries0[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats0 = port![
        entry_turned0[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out0 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query0,
            own_sink0,
            codes0,
            scales0,
            floats0,
            entry_codes0,
            entry_scales0,
            entry_floats0,
        ],
    );
    reads![at l:
        coded1[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned1[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query1, own_sink1] = ports![q1, flat(sink1, n)];
    let codes1 = port![
        coded1[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales1 = port![
        coded1[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats1 = port![
        turned1[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries1[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned1[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes1 = port![
        entries1[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales1 = port![
        entries1[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats1 = port![
        entry_turned1[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out1 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query1,
            own_sink1,
            codes1,
            scales1,
            floats1,
            entry_codes1,
            entry_scales1,
            entry_floats1,
        ],
    );
    reads![at l:
        coded2[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned2[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query2, own_sink2] = ports![q2, flat(sink2, n)];
    let codes2 = port![
        coded2[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales2 = port![
        coded2[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats2 = port![
        turned2[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries2[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned2[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes2 = port![
        entries2[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales2 = port![
        entries2[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats2 = port![
        entry_turned2[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out2 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query2,
            own_sink2,
            codes2,
            scales2,
            floats2,
            entry_codes2,
            entry_scales2,
            entry_floats2,
        ],
    );
    reads![at l:
        coded3[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned3[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query3, own_sink3] = ports![q3, flat(sink3, n)];
    let codes3 = port![
        coded3[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales3 = port![
        coded3[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats3 = port![
        turned3[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries3[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned3[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes3 = port![
        entries3[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales3 = port![
        entries3[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats3 = port![
        entry_turned3[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out3 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query3,
            own_sink3,
            codes3,
            scales3,
            floats3,
            entry_codes3,
            entry_scales3,
            entry_floats3,
        ],
    );
    reads![at l:
        coded4[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned4[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query4, own_sink4] = ports![q4, flat(sink4, n)];
    let codes4 = port![
        coded4[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales4 = port![
        coded4[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats4 = port![
        turned4[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries4[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned4[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes4 = port![
        entries4[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales4 = port![
        entries4[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats4 = port![
        entry_turned4[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out4 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query4,
            own_sink4,
            codes4,
            scales4,
            floats4,
            entry_codes4,
            entry_scales4,
            entry_floats4,
        ],
    );
    reads![at l:
        coded5[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned5[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query5, own_sink5] = ports![q5, flat(sink5, n)];
    let codes5 = port![
        coded5[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales5 = port![
        coded5[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats5 = port![
        turned5[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries5[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned5[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes5 = port![
        entries5[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales5 = port![
        entries5[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats5 = port![
        entry_turned5[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out5 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query5,
            own_sink5,
            codes5,
            scales5,
            floats5,
            entry_codes5,
            entry_scales5,
            entry_floats5,
        ],
    );
    reads![at l:
        coded6[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned6[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query6, own_sink6] = ports![q6, flat(sink6, n)];
    let codes6 = port![
        coded6[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales6 = port![
        coded6[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats6 = port![
        turned6[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries6[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned6[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes6 = port![
        entries6[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales6 = port![
        entries6[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats6 = port![
        entry_turned6[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out6 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query6,
            own_sink6,
            codes6,
            scales6,
            floats6,
            entry_codes6,
            entry_scales6,
            entry_floats6,
        ],
    );
    reads![at l:
        coded7[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * j + b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.STAYS + S.STAYS / S.SCALE, (p, j) = split(i, S.PAGE)],
        turned7[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * j + S.TURNED_AT + size(F) * b]
            [r < REQS, i < S.PAGE * S.TABLE_ROW, b < S.TURNED, (p, j) = split(i, S.PAGE)],
    ];
    let [query7, own_sink7] = ports![q7, flat(sink7, n)];
    let codes7 = port![
        coded7[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales7 = port![
        coded7[S.ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats7 = port![
        turned7[S.TURNED_ROW * S.PAGE * table[r * S.TABLE_ROW + p] + S.TURNED_ROW * i + S.TURNED_AT + size(F) * el]
            [t < n, j < WINDOW, el < S.TURNED, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    reads![at l:
        entries7[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * j + b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.STAYS + E.STAYS / E.SCALE, (p, j) = split(i, E.PAGE)],
        entry_turned7[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * j + E.TURNED_AT + size(F) * b]
            [r < REQS, i < E.PAGE * E.TABLE_ROW, b < E.TURNED, (p, j) = split(i, E.PAGE)],
    ];
    let entry_codes7 = port![
        entries7[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_scales7 = port![
        entries7[E.ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.ROW * i + E.STAYS + el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    let entry_floats7 = port![
        entry_turned7[E.TURNED_ROW * E.PAGE * table_2[r * E.TABLE_ROW + p] + E.TURNED_ROW * i + E.TURNED_AT + size(F) * el]
            [t < n, j < E.PAGE * E.TABLE_ROW, el < E.TURNED, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed_128[t]
        key(position, BLOCK * j + BLOCK - 1) members closed_128[t]
    ];
    out7 = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.TURNED,
            S.TURNED,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            query7,
            own_sink7,
            codes7,
            scales7,
            floats7,
            entry_codes7,
            entry_scales7,
            entry_floats7,
        ],
    );
}
