//! What the drafter of DeepSeek-V4-Flash has of its own beside the model's layers: what it starts
//! from, the rows that it keeps of each of the model's rows, and the attention of a block of
//! guessed words, in which every word reads the whole block. **Its pages stay**: they lie in a
//! store that keeps every page of a request, so no table says which have left.
use coral_kernel_contract_forms::part;
use crate::facts::picks;
use crate::kept::PagedRows;
use crate::paged::slots_of;

/// The mean of the `COPIES` copies of a row behind each of three layers, one behind the other in
/// one row.
#[part]
pub fn means_of_copies<F: Format, const COPIES: usize, const WIDTH: usize, n: Live<ROWS>>(
    x0: In![F; n, COPIES * WIDTH],
    x1: In![F; n, COPIES * WIDTH],
    x2: In![F; n, COPIES * WIDTH],
    means: Out![F; n, WIDTH + WIDTH + WIDTH],
) {
    items![n];
    let [x0, x1, x2] = ports![x0, x1, x2];
    let first: [_; WIDTH] = op("coral/mean-rows", [1, COPIES, WIDTH, code(F)], [x0]);
    let second: [_; WIDTH] = op("coral/mean-rows", [1, COPIES, WIDTH, code(F)], [x1]);
    let third: [_; WIDTH] = op("coral/mean-rows", [1, COPIES, WIDTH, code(F)], [x2]);
    let two: [_; WIDTH + WIDTH] = op("coral/concat", [1, WIDTH, WIDTH], [first, second]);
    means = op("coral/concat", [1, WIDTH + WIDTH, WIDTH], [two, third]);
}

/// [`crate::row::rms_norm`] of `WIDTH` values that lie side by side with others in rows of `FUSED`,
/// as one product gives the kept rows of three layers. What lies beside them is not read.
#[part]
pub fn norm_beside<
    F: Format,
    const WIDTH: usize,
    const FUSED: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, WIDTH; stride FUSED],
    w: In![F; WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [x, w] = ports![x, flat(w, n)];
    y = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x, w],
    );
}

/// A row that is key and value, kept without a query: the drafter makes one of each row of the
/// model, words of a prompt too. Its last numbers are turned by the row's position and the first
/// rounded, as [`crate::kept::query_and_row`] has them, in the same three values.
#[part]
pub fn keep_row<
    F: Format,
    const S: PagedRows,
    const BITS: usize,
    const LEAST: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    only: Launch,
    row: In![F; n, S.STAYS + S.PAIRS + S.PAIRS],
    pos: In![i64; n],
    turns: In![f32; S.MAX_LEN, S.PAIRS + S.PAIRS],
    pool: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at only:
        forall |t < ROWS| 0 <= pos[t] && pos[t] < S.MAX_LEN,
        slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts
        ),
    ];
    let codes = view![
        pool[S.PAGE_BYTES * p + S.ROW * i + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales = view![
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats = view![
        pool[S.PAGE_BYTES * p + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, _ < 1, el < S.PAIRS + S.PAIRS, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    // The byte that fills a row's scales up is written too, and is no value. Each value is said in
    // the form that it is shown in.
    writes![at only: codes, scales, floats,
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.SCALES - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    items![n];
    let [row, pos, turns] = ports![row, pos, flat(turns, n)];
    let angles: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, S.MAX_LEN, S.PAIRS + S.PAIRS],
        [pos, turns],
    );
    let cos: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles]);
    let sin: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles],
    );

    let row_stays: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.PAIRS + S.PAIRS, 0, S.STAYS],
        [row],
    );
    let made_codes: [_; S.STAYS] = op(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        [row_stays],
    );
    let made_scales: [_; S.STAYS / S.SCALE] = op(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        [row_stays],
    );
    let owner_ends: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.STAYS + S.PAIRS + S.PAIRS, S.STAYS, S.PAIRS + S.PAIRS],
        [row],
    );
    let made_floats: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [owner_ends, cos, sin],
    );
    output![codes] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes,
    );
    output![scales] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales,
    );
    output![floats] = store(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        made_floats,
    );
}

/// [`crate::kept::query_and_row`] over a store that keeps every page.
#[part]
pub fn query_and_block_row<
    F: Format,
    const S: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const BITS: usize,
    const LEAST: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    only: Launch,
    q: In![F; n, HEADS * (S.STAYS + S.PAIRS + S.PAIRS)],
    row: In![F; n, S.STAYS + S.PAIRS + S.PAIRS],
    pos: In![i64; n],
    turns: In![f32; S.MAX_LEN, S.PAIRS + S.PAIRS],
    query: Out![F; n, HEADS * (S.STAYS + S.PAIRS + S.PAIRS) + EMPTY],
    pool: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at only:
        forall |t < ROWS| 0 <= pos[t] && pos[t] < S.MAX_LEN,
        slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts
        ),
    ];
    let codes = view![
        pool[S.PAGE_BYTES * p + S.ROW * i + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales = view![
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats = view![
        pool[S.PAGE_BYTES * p + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, _ < 1, el < S.PAIRS + S.PAIRS, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    // The numbers behind the queries and the byte that fills a row's scales up are written too, and
    // are no values. Each value of the row is said in the form that it is shown in: the engine
    // holds a write to the pool against the kept rows, and one run over two values is neither's.
    writes![at only: codes, scales, floats,
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.SCALES - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    items![n];
    let [q, row, pos, turns] = ports![q, row, pos, flat(turns, n)];
    let angles: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup",
        [1, S.MAX_LEN, S.PAIRS + S.PAIRS],
        [pos, turns],
    );
    let cos: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles]);
    let sin: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles],
    );

    let normed: [_; HEADS * (S.STAYS + S.PAIRS + S.PAIRS)] = op(
        "coral/rms-scale",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            EPS_NUM,
            EPS_DEN,
            code(F),
        ],
        [q],
    );
    let stays: [_; HEADS * S.STAYS] = op(
        "coral/slice",
        [HEADS, S.STAYS + S.PAIRS + S.PAIRS, 0, S.STAYS],
        [normed],
    );
    let ends: [_; HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.STAYS,
            S.PAIRS + S.PAIRS,
        ],
        [normed],
    );
    let turned: [_; HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends, cos, sin],
    );
    let [own, _] = pieces![query: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY];
    output![over(own, n)] = op(
        "coral/concat",
        [HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays, turned],
    );

    let row_stays: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.PAIRS + S.PAIRS, 0, S.STAYS],
        [row],
    );
    let made_codes: [_; S.STAYS] = op(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        [row_stays],
    );
    let made_scales: [_; S.STAYS / S.SCALE] = op(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        [row_stays],
    );
    let owner_ends: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.STAYS + S.PAIRS + S.PAIRS, S.STAYS, S.PAIRS + S.PAIRS],
        [row],
    );
    let made_floats: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [owner_ends, cos, sin],
    );
    output![codes] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes,
    );
    output![scales] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales,
    );
    output![floats] = store(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        made_floats,
    );
}

/// What the launch at the head of a block says of its list: `counts[t]` of the `COLUMNS` numbers of
/// row `t` name kept rows, the last ones of the request, whatever the row's own position; each by
/// its place in a copy that has a run of `COLUMNS` rows for every request; behind them stands -1.
/// Of a request with `EACH` rows they are the `WINDOW` in front of the block, or all from
/// `first_row` on where these are fewer, and the block's own.
#[part]
pub fn listed_block<
    const WINDOW: usize,
    const EACH: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; ROWS, COLUMNS],
    counts: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first_row: In![i32; REQS],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |t < ROWS - n| counts[t + n] <= 0,
        forall |t < n, r < s| own(t, r) ==> counts[t] <= lens[r] - first_row[r],
        forall |t < n| counts[t] <= WINDOW + EACH,
        forall |t < n, r < s| own(t, r) && lens[r] - first_row[r] <= WINDOW + EACH ==> lens[r] - first_row[r] <= counts[t],
        forall |t < n, r < s| own(t, r) && WINDOW + EACH <= lens[r] - first_row[r] ==> WINDOW + EACH <= counts[t],
        forall |x < ROWS * COLUMNS| -1 <= list[x] && list[x] < COLUMNS * REQS,
        forall |t < ROWS, k < COLUMNS| counts[t] <= k ==> list[t * COLUMNS + k] <= -1,
        forall |t < n, k < COLUMNS, r < s| own(t, r) && k < counts[t]
            ==> COLUMNS * r + k <= list[t * COLUMNS + k] && list[t * COLUMNS + k] <= COLUMNS * r + k,
    ];
}

/// The attention of a block of `EACH` draft tokens: a request has `EACH` rows, the last of its
/// positions, or none if it takes no draft tokens. Each row reads the same rows: the last `WINDOW`
/// in front of the block and the whole block, the rows behind its own too, and none in front of
/// position `first_row` of its request: the host says from which position on the kept rows are to
/// be read. The block's own rows are never left out. Else as [`crate::kept::attend_kept`]: one sink
/// a head, `EMPTY` heads that say nothing, reads by a list that a launch in front makes. The rows
/// are copied out of the store by a launch that is given the pages, the lengths and the first rows,
/// and it alone reads the store.
///
/// Member `j` of a row is the `j`-th of its request's positions counted from the last one back, so
/// that no table says where a row begins to read.
#[part]
pub fn attend_own_block<
    F: Format,
    const S: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const WINDOW: usize,
    const EACH: usize,
    const COLUMNS: usize,
    const COLS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    tables: Launches,
    copied: Launch,
    writers: Launches,
    q: In![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
    sink: In![f32; HEADS + EMPTY],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first_row: In![i32; REQS],
    list: Scratch![i32; ROWS, COLUMNS],
    out: Out![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    checks![WINDOW + EACH <= COLUMNS];
    requires![at tables:
        forall |r < REQS| 0 <= lens[r] && lens[r] <= S.MAX_LEN,
        starts[0] == 0,
        starts[s] == n,
        starts[REQS] == n,
        forall |r < REQS| 0 <= starts[r] && starts[r] <= starts[r + 1],
        forall |r < s| starts[r + 1] <= n,
        forall |r < s| starts[r + 1] <= starts[r] + EACH,
        // These speak of a request that has rows, not of a row and its request: the host checks
        // them for each block of a drafter before it is launched, at every value of the
        // coordinates.
        forall |r < s| starts[r] < starts[r + 1] ==> starts[r] + EACH <= starts[r + 1],
        forall |r < s| starts[r] < starts[r + 1] ==> EACH <= lens[r],
        forall |r < REQS| 0 <= first_row[r] && first_row[r] <= S.MAX_LEN,
        forall |r < s| first_row[r] <= lens[r] - starts[r + 1] + starts[r],
    ];
    // At most `WINDOW + EACH` of these of a request: its block's rows, copied out.
    reads![at copied:
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + size(F) * b]
            [_ < 1, p < S.TABLE_ROW, b < S.ROW / size(F), r < REQS, i < S.PAGE]
            where first_row[r] <= S.PAGE * p + i && S.PAGE * p + i <= lens[r] - 1,
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + size(F) * b]
            [_ < 1, p < S.TABLE_ROW, b < S.SCALES / size(F), r < REQS, i < S.PAGE]
            where first_row[r] <= S.PAGE * p + i && S.PAGE * p + i <= lens[r] - 1,
    ];
    requires![at copied: forall |x < held * S.TABLE_ROW| 0 <= table[x] && table[x] < pages];
    // The same bytes as a result, as the box that a kernel writes them through: row, head and
    // columns of `COLS` numbers.
    writes![at writers: out[size(F) * ((HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS) * t + (S.STAYS + S.PAIRS + S.PAIRS) * h + COLS * c + e)]
        [t < ROWS, h < HEADS + EMPTY, c < (S.STAYS + S.PAIRS + S.PAIRS) / COLS, e < COLS]];
    items![n];
    let [own_q, _] =
        pieces![q: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    let [own_sink, _] = pieces![sink: HEADS, EMPTY];
    let [own_q, own_sink] = ports![over(own_q, n), over(own_sink, n)];
    let codes = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW + EACH, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= lens[r] - 1 - first_row[r] && S.PAGE * p + i <= lens[r] - 1 - j && lens[r] - 1 - j <= S.PAGE * p + i
        key(position, lens[r] - 1 - j)
        members lens[r] - 1 - first_row[r] + 1
    ];
    let scales = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, j < WINDOW + EACH, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= lens[r] - 1 - first_row[r] && S.PAGE * p + i <= lens[r] - 1 - j && lens[r] - 1 - j <= S.PAGE * p + i
        key(position, lens[r] - 1 - j)
        members lens[r] - 1 - first_row[r] + 1
    ];
    let floats = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, j < WINDOW + EACH, el < S.PAIRS + S.PAIRS, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= lens[r] - 1 - first_row[r] && S.PAGE * p + i <= lens[r] - 1 - j && lens[r] - 1 - j <= S.PAGE * p + i
        key(position, lens[r] - 1 - j)
        members lens[r] - 1 - first_row[r] + 1
    ];
    let [own_out, _] =
        pieces![out: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    output![over(own_out, n)] = op(
        "coral/attend-block",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.PAIRS + S.PAIRS,
            S.SCALE,
            WINDOW,
            EACH,
            code(F),
        ],
        [own_q, own_sink, codes, scales, floats],
    );
}

/// Row `pick_rows[t]` of the block's logits `x` and row `t` of `more`, added: a step of the chain
/// in which each draft token moves the logits of the next.
#[part]
pub fn picked_sum<
    F: Format,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<PICKS>,
    rows: Live<ROWS>,
>(
    only: Launch,
    x: In![F; ROWS, WIDTH],
    pick_rows: In![i32; n],
    more: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    requires![at only: picks::<n, rows>(pick_rows)];
    items![n];
    let row = port![x[size(F) * (WIDTH * pick_rows[t] + el)][t < n, _ < 1, el < WIDTH] where 0 <= pick_rows[t] && pick_rows[t] < rows members 1];
    let [more] = ports![more];
    // The graph says by a node of its own which row of the block a step takes.
    let taken: [_; WIDTH] = op("coral/slice", [1, WIDTH, 0, WIDTH], [row]);
    y = op("coral/add", [WIDTH, TERMS, code(F)], [taken, more]);
}
