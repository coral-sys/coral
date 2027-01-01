//! Rows read from a table by an index word.
use crate::facts::{picks, tokens};
use coral_kernel_contract_forms::part;

/// `out[t] = table[tok[t]]`.
#[part]
pub fn lookup<F: Format, const VOCAB: usize, const WIDTH: usize, n: Live<ROWS>>(
    l: Launch,
    tok: In![i32; n],
    table: In![F; VOCAB, WIDTH],
    out: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok, table] = ports![tok, flat(table, n)];
    out = op("coral/lookup", [1, VOCAB, WIDTH], [tok, table]);
}

/// One card's part of [`lookup`] where the rows of the table are split over the cards: `held` are
/// the rows `FROM` to `FROM + HELD` of `VOCAB`, and a token whose row another card holds gives a
/// row of zeros. The sum over the cards is the lookup. `held` is one run of numbers, as the last
/// product reads it that has the same rows for its weight.
#[part]
pub fn lookup_rows<
    F: Format,
    const VOCAB: usize,
    const HELD: usize,
    const WIDTH: usize,
    const FROM: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok: In![i32; n],
    held: In![F; HELD * WIDTH],
    out: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok, held] = ports![tok, flat(held, n)];
    out = op("coral/lookup-rows", [1, HELD, WIDTH, FROM], [tok, held]);
}

/// `x = x * NUM / DEN`, in place: the scale of an embedding whose rows come from several cards,
/// behind their sum.
#[part]
pub fn scaled<F: Format, const WIDTH: usize, const NUM: usize, const DEN: usize, n: Live<ROWS>>(
    x: InOut![F; n, WIDTH],
) {
    items![n];
    let [old_x] = ports![x];
    x = op("coral/scale", [WIDTH, NUM, DEN, code(F)], [old_x]);
}

/// **The first operator of a model whose prompt has tokens that stand for the rows of an auxiliary
/// input of the request**: for a token of the vocabulary `table[word[t]] * NUM / DEN`, for the
/// token `VOCAB + k` row `k` of the value that the step uses, as it is. `UNITS` such values stay on
/// the card, one behind the other. The kernel is given one word a row, `at[t]`, which counts
/// through all of them: that of row `t`, moved by the values before its own. `unit[t]` says which
/// is its own, `has[t]` whether it uses one.
#[part]
pub fn lookup_or_auxiliary<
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
    table: In![F; VOCAB, WIDTH],
    kept: In![F; UNITS, AUXILIARY * WIDTH],
    at: In![i32; n],
    unit: Facts![i32; n],
    has: Facts![i32; n],
    out: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: forall |t < ROWS| 0 <= has[t] && has[t] <= 1,
        forall |t < ROWS| 0 <= unit[t] && unit[t] < UNITS,
        forall |t < n| 0 <= word[t] && word[t] < VOCAB + AUXILIARY,
        forall |t < n| has[t] <= 0 ==> word[t] < VOCAB && at[t] == word[t],
        forall |t < n| 1 <= has[t] ==> VOCAB <= word[t] && at[t] == word[t] + AUXILIARY * unit[t],
    ];
    // The kernel is given `at` and not `word`, which a fact ties to it; the contract states the
    // read of `word` all the same, since the operator's input is `word`: each byte that an input
    // shows stands in a stated read.
    reads![at l: word[4 * t][t < n, _ < 1, _ < 1]];
    let [own, table] = ports![word, flat(table, n)];
    let rows = port![
        kept[size(F) * (AUXILIARY * WIDTH * unit[t] + el)][t < n, _ < 1, el < AUXILIARY * WIDTH] when has[t] where 0 <= unit[t] && unit[t] < UNITS
        key(auxiliary, unit[t])
    ];
    out = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [own, table, rows],
    );
}

/// [`lookup_or_auxiliary`] for a record in which no word stands for such a row: no row has a value
/// to read.
#[part]
pub fn lookup_none_auxiliary<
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
    table: In![F; VOCAB, WIDTH],
    out: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok)];
    let [tok, words] = ports![tok, flat(table, n)];
    // No row has a member here, so the view has no point and nothing has to have stored one. It
    // names a cell all the same, in a buffer that the launch is given: here the table's.
    let none = port![table[size(F) * el][t < n, _ < 0, el < AUXILIARY * WIDTH] members 0 key(auxiliary, 0)];
    out = op(
        "coral/lookup-or-auxiliary",
        [VOCAB, WIDTH, NUM, DEN, AUXILIARY, code(F)],
        [tok, words, none],
    );
}

/// The cos and sin rows of each position; a table row is `HALF` cos values, then `HALF` sin values,
/// each used `TIMES` times. A position outside the table sets a bit of the kernel's error word.
#[part]
pub fn rope_rows<
    F: Format,
    const TABLE_ROWS: usize,
    const HALF: usize,
    const TIMES: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    pos: In![i64; n],
    rope_table: In![F; TABLE_ROWS, HALF * TIMES],
    err: Flag![u32],
    cos: Out![F; n, HALF * TIMES],
    sin: Out![F; n, HALF * TIMES],
) {
    items![n];
    requires![at l: forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [pos, rope_table] = ports![pos, flat(rope_table, n)];
    let row: [_; HALF * TIMES] = op(
        "coral/lookup",
        [1, TABLE_ROWS, HALF * TIMES],
        [pos, rope_table],
    );
    cos = op("coral/repeat-slice", [HALF * TIMES, 0, HALF, TIMES], [row]);
    sin = op(
        "coral/repeat-slice",
        [HALF * TIMES, HALF, HALF, TIMES],
        [row],
    );
}

/// Row `pick_rows[p]` of `x` copied to row `p`: the same value in a second place.
#[part]
pub fn gather_rows<F: Format, const WIDTH: usize, n: Live<PICKS>, rows: Live<ROWS>>(
    l: Launch,
    pick_rows: In![i32; n],
    x: In![F; ROWS, WIDTH],
    out: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: picks::<n, rows>(pick_rows)];
    let row = port![x[size(F) * (WIDTH * pick_rows[p] + el)][p < n, _ < 1, el < WIDTH] where 0 <= pick_rows[p] && pick_rows[p] < rows members 1];
    out = gather(row);
}

/// Each row's token: the picks of an earlier step where `has[t]` is 1, else the host's.
#[part]
pub fn feed_token<const VOCAB: usize, n: Live<ROWS>, prev: Live<KEPT>>(
    l: Launch,
    leaf: In![i32; n],
    last_picks: In![i64; KEPT],
    has: In![i32; n],
    src: In![i32; n],
    tok: Out![i32; n],
) {
    items![n];
    requires![at l: forall |t < ROWS| 0 <= has[t] && has[t] <= 1,
        forall |t < ROWS| 1 <= has[t] ==> 0 <= src[t] && src[t] < KEPT && src[t] < prev,
        forall |t < n| has[t] <= 0 ==> 0 <= leaf[t] && leaf[t] < VOCAB,
        forall |t < ROWS| least(i32) <= src[t],
    ];
    // A row that the host feeds loads entry 0 and does not use it: its `src` may hold anything.
    reads![at l: last_picks[size(i64) * src[t]][t < ROWS] where 1 <= has[t], last_picks[size(i64) * e][t < ROWS, e < 1] where has[t] <= 0];
    let [leaf] = ports![leaf];
    let fed = port![
        last_picks[size(i64) * src[t]][t < n, _ < 1, _ < 1] when has[t] where 0 <= src[t] && src[t] < prev
        key(kept, src[t])
    ];
    tok = op("coral/feed-word", [VOCAB], [leaf, fed]);
    ensures![at l: tokens::<VOCAB, n>(tok)];
}
