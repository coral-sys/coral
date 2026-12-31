//! Attention where a group of positions is computed as one, such as the places of a picture.
use crate::paged::{lengths, paged, rows_by_request, PagedKv};
use coral_kernel_contract_forms::part;

/// **Attention where a group of positions is computed as one**, such as the places of a picture:
/// row `t`, position `pos[t]` of request `req[t]`, sees that request's positions from `low[t]` up
/// to the one before `high[t]`, where its group ends: for a row alone its own is the last. They are
/// `SPAN` at most. Member `j` is position `low[t] + j`, in row `i` of page `first[r] + p`, as in
/// [`crate::attention::attend_slid`], whose old pages have left the front of the table. `low[t]` is
/// the first of the last `WINDOW` positions up to the row's own, or 0: the kernel goes by the row's
/// place there, so a `low[t]` behind it would leave out positions that it reads. Attention over a
/// whole request has a `WINDOW` as long as the longest one, so its `low` and `first` are 0. The
/// operator is given the positions that a row sees and no other, so its words ask for every key
/// that it is given: mask 0, or 1, by which a row sees the keys up to the last.
#[part]
pub fn attend_group<
    F: Format,
    const S: PagedKv,
    const WINDOW: usize,
    const SPAN: usize,
    const SCALED: bool,
    const DIVISOR: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    listed: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    high: Facts![i32; n],
    req: Facts![i32; n],
    pos: Facts![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        forall |r < REQS| 0 <= listed[r] && listed[r] <= S.PAGE * S.TABLE_ROW,
        forall |r < s| 0 <= first[r] && first[r] <= (S.MAX_LEN - WINDOW) / S.PAGE && listed[r] == lens[r] - S.PAGE * first[r],
        forall |r < s| lens[r] - S.PAGE * first[r] <= S.PAGE * S.TABLE_ROW,
        forall |t < n| 0 <= low[t] && low[t] <= S.MAX_LEN - WINDOW,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] ==> S.PAGE * first[r] <= low[t] && last(t, r) - low[t] < WINDOW,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] && 1 <= low[t] ==> low[t] + WINDOW <= last(t, r) + 1,
        forall |t < n| 0 <= high[t] && high[t] <= S.MAX_LEN && high[t] - low[t] <= SPAN,
        forall |t < n| low[t] < high[t],
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] ==> last(t, r) < high[t] && high[t] <= lens[r],
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] ==> req[t] == r && pos[t] == last(t, r),
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at l:
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * c + el)][t < ROWS, i < S.MAX_LEN, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * c + el)][t < ROWS, i < S.MAX_LEN, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    items![n];
    // Every place of a group reads the same keys, so none of them says which place reads: the row's
    // own query does, by its request and its position.
    let query = port![q[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k = port![
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v = port![
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    if SCALED {
        out = op(
            "coral/attention-scaled",
            [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
            [query, k, v],
        );
    } else {
        out = op(
            "coral/attention",
            [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
            [query, k, v],
        );
    }
}
