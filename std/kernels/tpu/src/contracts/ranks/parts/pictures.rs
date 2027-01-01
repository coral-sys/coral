//! **What a step of a model of the Gemma 3 family that takes pictures computes besides the text's
//! operators**, in any size: the first operator, with rows of a kept picture and without, and the
//! attention of a step with a picture. A name's number is the rank that has the value; a table that
//! the host alone writes is there once.
//!
//! These are the MI210's contracts over ranks. Each is held whole against a second text that was
//! written apart (`tests/one-chip-kernels`, `ranks_alike`).
use crate::contracts::pages::{kept as kept_at, listed as page_of};
use crate::pools::PairedKv;
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::facts::tokens;
use coral_kernel_contract_parts::paged::{lengths, rows_by_request};

/// **The first operator of a step in which no word stands for a picture's row**
/// (`coral_kernel_contract_parts::table::lookup_none_auxiliary`): each rank has the whole table and
/// gets the token's row, times `NUM / DEN`.
#[part]
pub fn embeds_none_auxiliary<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const AUXILIARY: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    table0: In![F; VOCAB, WIDTH],
    table1: In![F; VOCAB, WIDTH],
    table2: In![F; VOCAB, WIDTH],
    table3: In![F; VOCAB, WIDTH],
    table4: In![F; VOCAB, WIDTH],
    table5: In![F; VOCAB, WIDTH],
    table6: In![F; VOCAB, WIDTH],
    table7: In![F; VOCAB, WIDTH],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok] = ports![tok];
    // No row has a member here, so the views have no point and nothing has to have stored one. They
    // name a cell all the same, in a buffer that the launch is given: here the table's.
    let [words0] = ports![flat(table0, n)];
    let none0 = port![table0[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out0 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words0, none0],
    );
    let [words1] = ports![flat(table1, n)];
    let none1 = port![table1[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out1 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words1, none1],
    );
    let [words2] = ports![flat(table2, n)];
    let none2 = port![table2[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out2 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words2, none2],
    );
    let [words3] = ports![flat(table3, n)];
    let none3 = port![table3[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out3 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words3, none3],
    );
    let [words4] = ports![flat(table4, n)];
    let none4 = port![table4[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out4 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words4, none4],
    );
    let [words5] = ports![flat(table5, n)];
    let none5 = port![table5[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out5 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words5, none5],
    );
    let [words6] = ports![flat(table6, n)];
    let none6 = port![table6[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out6 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words6, none6],
    );
    let [words7] = ports![flat(table7, n)];
    let none7 = port![table7[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out7 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words7, none7],
    );
}

/// **The first operator of a step with a picture**
/// (`coral_kernel_contract_parts::table::lookup_or_auxiliary`): for a token of the vocabulary its
/// row of the table, times `NUM / DEN`; for the token `VOCAB + k` row `k` of the kept picture that
/// the row uses, as it is. Each rank has the table and all `UNITS` kept pictures, one behind the
/// other. The program is given `at` alone: below `VOCAB` it is the token, and else row
/// `at[t] - VOCAB` of all kept rows.
#[part]
pub fn embeds_auxiliary<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const AUXILIARY: usize,
    const UNITS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    word: Facts![i32; n],
    table0: In![F; VOCAB, WIDTH],
    table1: In![F; VOCAB, WIDTH],
    table2: In![F; VOCAB, WIDTH],
    table3: In![F; VOCAB, WIDTH],
    table4: In![F; VOCAB, WIDTH],
    table5: In![F; VOCAB, WIDTH],
    table6: In![F; VOCAB, WIDTH],
    table7: In![F; VOCAB, WIDTH],
    kept0: In![F; UNITS, AUXILIARY * WIDTH],
    kept1: In![F; UNITS, AUXILIARY * WIDTH],
    kept2: In![F; UNITS, AUXILIARY * WIDTH],
    kept3: In![F; UNITS, AUXILIARY * WIDTH],
    kept4: In![F; UNITS, AUXILIARY * WIDTH],
    kept5: In![F; UNITS, AUXILIARY * WIDTH],
    kept6: In![F; UNITS, AUXILIARY * WIDTH],
    kept7: In![F; UNITS, AUXILIARY * WIDTH],
    at: In![i32; n],
    unit: Facts![i32; n],
    has: Facts![i32; n],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: forall |t < ROWS| 0 <= has[t] && has[t] <= 1,
        forall |t < ROWS| 0 <= unit[t] && unit[t] < UNITS,
        forall |t < n| 0 <= word[t] && word[t] < VOCAB + AUXILIARY,
        forall |t < n| has[t] <= 0 ==> word[t] < VOCAB && at[t] == word[t],
        forall |t < n| 1 <= has[t] ==> VOCAB <= word[t] && at[t] == word[t] + AUXILIARY * unit[t],
    ];
    let [own] = ports![word];
    let [words0] = ports![flat(table0, n)];
    let rows0 = port![
        kept0[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out0 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words0, rows0],
    );
    let [words1] = ports![flat(table1, n)];
    let rows1 = port![
        kept1[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out1 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words1, rows1],
    );
    let [words2] = ports![flat(table2, n)];
    let rows2 = port![
        kept2[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out2 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words2, rows2],
    );
    let [words3] = ports![flat(table3, n)];
    let rows3 = port![
        kept3[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out3 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words3, rows3],
    );
    let [words4] = ports![flat(table4, n)];
    let rows4 = port![
        kept4[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out4 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words4, rows4],
    );
    let [words5] = ports![flat(table5, n)];
    let rows5 = port![
        kept5[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out5 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words5, rows5],
    );
    let [words6] = ports![flat(table6, n)];
    let rows6 = port![
        kept6[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out6 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words6, rows6],
    );
    let [words7] = ports![flat(table7, n)];
    let rows7 = port![
        kept7[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out7 = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, words7, rows7],
    );
}

/// **Attention where a group of positions is computed as one**, the places of a picture
/// (`coral_kernel_contract_parts::attention_group::attend_group`, here on each rank with that
/// rank's heads over its own pool): row `t`, position `pos[t]` of request `req[t]`, sees that
/// request's positions from `low[t]` up to the one before `high[t]`, where its group ends; for a
/// row alone its own is the last. They are `SPAN` at most. `low[t]` is the first of the last
/// `WINDOW` positions up to the row's own, or 0. Attention over a whole request has a `WINDOW` as
/// long as the longest one, so its `low` and `first` are 0. The store is that of
/// [`super::windowed::keeps_slid`].
///
/// The program is given `listed`, `starts` and `high`, and counts from the first listed page: row
/// `t` of request `r` is at position `listed[r] - starts[r + 1] + t` of them. `high` counts from
/// the request's first position, listed or not. So a program takes from it which rows are of one
/// group: neighbours of one request with the same number.
///
/// **A picture has `GROUP` rows and stands whole in the step**: a row that sees past itself has the
/// `high` of the next one, is at most `GROUP - 1` rows from the end, and the first row of a picture
/// just so many. So what a row is said to see is what its neighbours tell the program, and a step
/// of `n` rows has at most `n / GROUP` pictures, each of which adds two runs to one for each
/// request.
///
/// This is said of each row by itself, by its position and its group's end. That it is the picture
/// as a whole hangs on `rows_by_request`, on `pos` and on `high[t] <= lens[r]`, by which a
/// request's last row ends its group: whoever changes one of these changes this. No law of the
/// engine gives these facts, so each finished block is asked for them, and by request they would
/// take ten times as long.
#[part]
pub fn attends_group<
    F: Format,
    const S: PairedKv,
    const WINDOW: usize,
    const SPAN: usize,
    const GROUP: usize,
    const DIVISOR: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    l: Launch,
    out0: Out![F; n, S.Q],
    out1: Out![F; n, S.Q],
    out2: Out![F; n, S.Q],
    out3: Out![F; n, S.Q],
    out4: Out![F; n, S.Q],
    out5: Out![F; n, S.Q],
    out6: Out![F; n, S.Q],
    out7: Out![F; n, S.Q],
    q0: In![F; n, S.Q],
    q1: In![F; n, S.Q],
    q2: In![F; n, S.Q],
    q3: In![F; n, S.Q],
    q4: In![F; n, S.Q],
    q5: In![F; n, S.Q],
    q6: In![F; n, S.Q],
    q7: In![F; n, S.Q],
    kv0: Pool![F; pages],
    kv1: Pool![F; pages],
    kv2: Pool![F; pages],
    kv3: Pool![F; pages],
    kv4: Pool![F; pages],
    kv5: Pool![F; pages],
    kv6: Pool![F; pages],
    kv7: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    listed: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    first: Facts![i32; REQS],
    low: Facts![i32; n],
    high: In![i32; n],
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
        forall |t < n| high[t] - pos[t] <= GROUP,
        forall |t < n - 1| pos[t] + 2 <= high[t] ==> high[t + 1] == high[t],
        forall |t < 1| pos[t] + 2 <= high[t] ==> GROUP <= high[t] - pos[t],
        forall |t < n - 1| high[t] <= pos[t] + 1 && pos[t + 1] + 2 <= high[t + 1] ==> GROUP <= high[t + 1] - pos[t + 1],
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1] ==> req[t] == r && pos[t] == last(t, r),
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at l:
        kv0[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv0[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv1[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv1[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv2[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv2[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv3[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv3[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv4[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv4[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv5[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv5[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv6[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv6[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    reads![at l:
        kv7[kept_at(S, page_of(S, table, r, p), c, 0, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
        kv7[kept_at(S, page_of(S, table, r, p), c, 1, el)][t < ROWS, i < S.PAGE * S.TABLE_ROW, el < S.KV, r < REQS, (p, c) = split(i, S.PAGE)]
            where i < listed[r],
    ];
    items![n];
    // Every place of a group reads the same keys, so none of them says which place reads: the row's
    // own query does, by its request and its position.
    let query0 = port![q0[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k0 = port![
        kv0[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v0 = port![
        kv0[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out0 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query0, k0, v0],
    );
    let query1 = port![q1[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k1 = port![
        kv1[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v1 = port![
        kv1[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out1 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query1, k1, v1],
    );
    let query2 = port![q2[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k2 = port![
        kv2[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v2 = port![
        kv2[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out2 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query2, k2, v2],
    );
    let query3 = port![q3[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k3 = port![
        kv3[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v3 = port![
        kv3[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out3 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query3, k3, v3],
    );
    let query4 = port![q4[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k4 = port![
        kv4[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v4 = port![
        kv4[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out4 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query4, k4, v4],
    );
    let query5 = port![q5[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k5 = port![
        kv5[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v5 = port![
        kv5[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out5 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query5, k5, v5],
    );
    let query6 = port![q6[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k6 = port![
        kv6[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v6 = port![
        kv6[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out6 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query6, k6, v6],
    );
    let query7 = port![q7[size(F) * (S.Q * t + el)][t < n, _ < 1, el < S.Q] members 1 key(place, req[t], pos[t])];
    let k7 = port![
        kv7[kept_at(S, page_of(S, table, r, p), i, 0, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let v7 = port![
        kv7[kept_at(S, page_of(S, table, r, p), i, 1, el)][t < n, j < SPAN, el < S.KV, r < s, p < S.TABLE_ROW, i < S.PAGE]
            pin r (own(t, r)) where j < high[t] - low[t]
                && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
                && S.PAGE * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out7 = op(
        "coral/attention-scaled",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F), DIVISOR],
        [query7, k7, v7],
    );
}

/// The rows of a picture that a prompt takes ([`super::picture::picture_projections`]), left in the
/// store of the kept pictures, of which each rank has `UNITS`, one behind the other: the picture is
/// number `unit` of them, a parameter of the plan. The launch points at the store's first byte.
///
/// With one kept picture the parameter has the one value 0, so the program writes there. No
/// launch hands it a number.
#[part]
pub fn picture_projections_kept<
    F: Format,
    const PLACES: usize,
    const K: usize,
    const N0: usize,
    const UNITS: usize,
    n: Live<ROWS>,
    unit: Param,
>(
    l: Launch,
    x0: In![F; n, PLACES * K],
    x1: In![F; n, PLACES * K],
    x2: In![F; n, PLACES * K],
    x3: In![F; n, PLACES * K],
    x4: In![F; n, PLACES * K],
    x5: In![F; n, PLACES * K],
    x6: In![F; n, PLACES * K],
    x7: In![F; n, PLACES * K],
    w0: In![F; K * N0],
    w1: In![F; K * N0],
    w2: In![F; K * N0],
    w3: In![F; K * N0],
    w4: In![F; K * N0],
    w5: In![F; K * N0],
    w6: In![F; K * N0],
    w7: In![F; K * N0],
    y0: Out![F; UNITS, PLACES * N0],
    y1: Out![F; UNITS, PLACES * N0],
    y2: Out![F; UNITS, PLACES * N0],
    y3: Out![F; UNITS, PLACES * N0],
    y4: Out![F; UNITS, PLACES * N0],
    y5: Out![F; UNITS, PLACES * N0],
    y6: Out![F; UNITS, PLACES * N0],
    y7: Out![F; UNITS, PLACES * N0],
) {
    // The program is given no number of the place, so it writes the first one: there is no other.
    checks![UNITS == 1];
    requires![at l: 0 <= unit, unit < UNITS];
    writes![at l: y0[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y1[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y2[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y3[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y4[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y5[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y6[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0], y7[size(F) * (el + PLACES * N0 * unit)][i < ROWS, _ < 1, el < PLACES * N0]];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    let t0: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w0]);
    output![y0[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x0, t0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    let t1: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w1]);
    output![y1[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x1, t1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    let t2: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w2]);
    output![y2[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x2, t2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    let t3: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w3]);
    output![y3[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x3, t3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    let t4: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w4]);
    output![y4[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x4, t4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    let t5: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w5]);
    output![y5[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x5, t5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    let t6: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w6]);
    output![y6[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x6, t6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    let t7: [_; K * N0] = op("coral/swap-axes", [1, K, N0, 1], [w7]);
    output![y7[size(F) * (el + PLACES * N0 * unit)][i < n, _ < 1, el < PLACES * N0]] =
        op("coral/matmul", [PLACES, N0, K, code(F)], [x7, t7]);
}
