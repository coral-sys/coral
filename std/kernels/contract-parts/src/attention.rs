//! Attention over the paged pool with another reach than "all positions up to the row's own".
use crate::paged::{lengths, paged, rows_by_request, PagedKv};
use coral_kernel_contract_forms::part;

/// The attention of a layer that may see less than every position, or divide its scores by another
/// number than [`crate::paged::attend`]. Row `t` of request `r` sees its request's positions up to
/// its own, and only the last `WINDOW` of them where that is not 0: the window that its kernel is
/// built with and that its operator's words name. Its scores are divided by the root of `S.HEAD`
/// or, where `SCALED`, by the root of `DIVISOR`, a number of the model's.
///
/// A windowed layer's keys and values are asked for at every position up to the row's own, also
/// before the window: its operator leaves those out by its words. So a plan keeps every page of
/// such a layer. The ports get the window's start when a plan gives pages back from the front, as
/// [`attend_slid`]'s have. `APART`: no launch of the contract is given both the lengths and the
/// first rows, so the contract itself says at which ones [`rows_by_request`] and [`lengths`] hold.
#[part]
pub fn attend_layer<
    F: Format,
    const S: PagedKv,
    const WINDOW: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    const APART: bool,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    begun: Launches,
    measured: Launches,
    reader: Launches,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at reader.clone():
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    if APART {
        // The keys end by the lengths, so a launch that reads them asks that these are written.
        requires![at measured: forall |r < REQS| 0 <= lens[r] && lens[r] <= S.MAX_LEN];
    } else {
        requires![at begun: rows_by_request::<n, s>(starts)];
        requires![at measured: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    }
    reads![at reader:
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where j < lens[r],
    ];
    items![n];
    let [query] = ports![q];
    let k = port![
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let v = port![
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    // The mask is `any`: the operator's words are well formed with a window exactly where the mask
    // is 2, so the window says whether it is 2. Between 0 and 1 nothing differs: a member is one
    // place and the query is the last member's, so no key that it is given lies behind it.
    if SCALED {
        out = op(
            "coral/attention-scaled",
            [
                1,
                S.HEADS,
                S.KV_HEADS,
                S.HEAD,
                any,
                WINDOW,
                0,
                code(F),
                DIVISOR,
            ],
            [query, k, v],
        );
    } else {
        out = op(
            "coral/attention",
            [1, S.HEADS, S.KV_HEADS, S.HEAD, any, WINDOW, 0, code(F)],
            [query, k, v],
        );
    }
}

/// Attention over the last `WINDOW` positions up to the row's own, where old pages have left the
/// front of the table, as [`crate::paged::kv_store_slid`] writes it. `first[r]` is the first page
/// that request `r` still lists, `low[t]` the first position that row `t` reads, `lens[r]` the
/// request's length. The kernel counts from the first listed page: `listed[r]` positions, and
/// position `i` of them in entry `i / PAGE`. No launch is given `first`, `low` or `lens`. Member
/// `j` of a row is position `low[t] + j`, in row `i` of page `first[r] + p`. A row reads a whole
/// window but for its request's first ones, and nothing of a page that has left: each position lies
/// on a listed entry, before `listed[r]`. The scores are divided as [`attend_layer`]'s are. `SEEN`
/// is the window that the operator's words name: `WINDOW`, or 0 where they mask no key, since a row
/// is given those that it sees and no other.
#[part]
pub fn attend_slid<
    F: Format,
    const S: PagedKv,
    const WINDOW: usize,
    const SEEN: usize,
    const CAP: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    begun: Launches,
    reader: Launches,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    listed: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at begun:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        forall |r < REQS| 0 <= listed[r] && listed[r] <= S.PAGE * S.TABLE_ROW,
        forall |r < s| 0 <= first[r] && first[r] <= (S.MAX_LEN - WINDOW) / S.PAGE && listed[r] == lens[r] - S.PAGE * first[r],
        forall |r < s| lens[r] - S.PAGE * first[r] <= S.PAGE * S.TABLE_ROW,
        forall |t < n| 0 <= low[t] && low[t] <= S.MAX_LEN - WINDOW,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] ==> S.PAGE * first[r] <= low[t] && last(t, r) - low[t] < WINDOW,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] && 1 <= low[t] ==> low[t] + WINDOW <= last(t, r) + 1,
    ];
    requires![at reader.clone():
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at reader:
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * c + el)][t < ROWS, i < S.MAX_LEN, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * c + el)][t < ROWS, i < S.MAX_LEN, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    items![n];
    let [query] = ports![q];
    let k = port![
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    let v = port![
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < n, j < WINDOW, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j <= last(t, r) - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members last(t, r) - low[t] + 1 key(position, low[t] + j)
    ];
    if SCALED {
        out = op(
            "coral/attention-scaled",
            [
                1,
                S.HEADS,
                S.KV_HEADS,
                S.HEAD,
                any,
                SEEN,
                CAP,
                code(F),
                DIVISOR,
            ],
            [query, k, v],
        );
    } else {
        out = op(
            "coral/attention",
            [1, S.HEADS, S.KV_HEADS, S.HEAD, any, SEEN, CAP, code(F)],
            [query, k, v],
        );
    }
}

#[part]
/// **The groups of a step as a kernel reads them**: for each request up to `RANGES` runs of
/// positions, the first and the last of each, counted from `from[r]`; a run whose last is not
/// behind its first is none. A row in a run has `high[t]` one behind the run's last. Every other
/// row is alone: before the first run, between two, or behind the last that is there.
///
/// A record's block is asked these facts, so each has the row as its last coordinate and no word of
/// it in a guard: whoever asks them goes through a run's own rows and no other's (`last_room` of
/// coral-runtime-table-checks), and through each row of the record once.
pub fn groups_listed<
    const RANGES: usize,
    const ENDS: usize,
    const GROUP: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    runs: In![i32; REQS, RANGES, ENDS],
    counted: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    from: Facts![i32; REQS],
    high: Facts![i32; n],
) {
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        forall |r < REQS, i < RANGES, e < ENDS| 0 <= runs[(r * RANGES + i) * ENDS + e],
        forall |r < s, i < RANGES| runs[(r * RANGES + i) * ENDS + 1] <= counted[r] && runs[(r * RANGES + i) * ENDS + 1] - runs[(r * RANGES + i) * ENDS] < GROUP,
        forall |r < s, i < RANGES, t < n| starts[r] <= t && t < starts[r + 1] && runs[(r * RANGES + i) * ENDS] < runs[(r * RANGES + i) * ENDS + 1]
            && from[r] + runs[(r * RANGES + i) * ENDS] <= last(t, r) && last(t, r) <= from[r] + runs[(r * RANGES + i) * ENDS + 1] ==> high[t] == from[r] + runs[(r * RANGES + i) * ENDS + 1] + 1,
        forall |r < s, t < n| starts[r] <= t && t < starts[r + 1] && runs[r * RANGES * ENDS + 1] <= runs[r * RANGES * ENDS] ==> high[t] <= last(t, r) + 1,
        forall |r < s, t < n| starts[r] <= t && t < starts[r + 1] && last(t, r) < from[r] + runs[r * RANGES * ENDS] ==> high[t] <= last(t, r) + 1,
        forall |r < s, i < RANGES - 1, t < n| starts[r] <= t && t < starts[r + 1] && runs[(r * RANGES + i) * ENDS] < runs[(r * RANGES + i) * ENDS + 1]
            && from[r] + runs[(r * RANGES + i) * ENDS + 1] < last(t, r) && last(t, r) < from[r] + runs[(r * RANGES + i + 1) * ENDS] ==> high[t] <= last(t, r) + 1,
        forall |r < s, i < RANGES - 1, t < n| starts[r] <= t && t < starts[r + 1] && runs[(r * RANGES + i) * ENDS] < runs[(r * RANGES + i) * ENDS + 1]
            && from[r] + runs[(r * RANGES + i) * ENDS + 1] < last(t, r) && runs[(r * RANGES + i + 1) * ENDS + 1] <= runs[(r * RANGES + i + 1) * ENDS] ==> high[t] <= last(t, r) + 1,
        forall |r < s, t < n| starts[r] <= t && t < starts[r + 1] && runs[(r * RANGES + RANGES - 1) * ENDS] < runs[(r * RANGES + RANGES - 1) * ENDS + 1]
            && from[r] + runs[(r * RANGES + RANGES - 1) * ENDS + 1] < last(t, r) ==> high[t] <= last(t, r) + 1,
    ];
}
