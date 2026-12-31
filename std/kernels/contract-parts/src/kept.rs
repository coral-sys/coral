//! Rows that every head reads as key and as value, kept in pages in three formats: most of their
//! numbers rounded to FP8, a byte for the scale of each group of them, and the others, which turn
//! by position, in 16 bits.
use coral_kernel_contract_forms::part;
use crate::paged::{kv_rows, lengths, rows_by_request};

/// The numbers of such a row and of its pages. A page has `PAGE` rows of `ROW` bytes, codes and
/// then floats, and behind all of them `SCALES` bytes a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct PagedRows {
    /// Numbers of a row that are rounded.
    pub STAYS: usize,
    /// Pairs of numbers behind them, which turn.
    pub PAIRS: usize,
    /// Rounded numbers that share a scale.
    pub SCALE: usize,
    /// Bytes of a row's scales: one for each group, and what fills them up.
    pub SCALES: usize,
    /// Bytes of a row without its scales.
    pub ROW: usize,
    /// Rows a page: one for each position, or one for a block of them.
    pub PAGE: usize,
    /// Bytes from a page to the next.
    pub PAGE_BYTES: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Table entries a request: `MAX_LEN` over the positions of a page.
    pub TABLE_ROW: usize,
    /// The most requests a table holds.
    pub MAX_SLOTS: usize,
}

/// [`crate::paged::slots_of`] where a request gives old pages back: entry `p` of request `r`'s row
/// of the table is its page `first[r] + p`, so a row that is not listed any more may be another
/// request's and nothing is said of it. Lengths and starts count all positions of the request.
#[part]
pub fn slid_slots<
    const PAGE: usize,
    const TABLE_ROW: usize,
    const MAX_LEN: usize,
    const MAX_SLOTS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    slots: In![i64; n],
    table: Table![i32; REQS of held <= MAX_SLOTS, TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        kv_rows::<PAGE, n, pages>(slots),
        forall |r < s| 0 <= first[r] && PAGE * first[r] <= lens[r] - starts[r + 1] + starts[r],
        apart(
            |t < n| 0 <= slots[t] ==> slots[t],
            |r < s, p < TABLE_ROW, i < PAGE| PAGE * (first[r] + p) + i < lens[r] - starts[r + 1] + starts[r]
                ==> PAGE * table[r * TABLE_ROW + p] + i,
        ),
        forall |t < n, r < s, p < TABLE_ROW, i < PAGE|
            starts[r] <= t && t < starts[r + 1] && last(t, r) <= PAGE * (first[r] + p) + i
                && PAGE * (first[r] + p) + i <= last(t, r)
            ==> PAGE * table[r * TABLE_ROW + p] + i <= slots[t] && slots[t] <= PAGE * table[r * TABLE_ROW + p] + i,
        forall |r < REQS| 0 <= lens[r] && lens[r] <= MAX_LEN,
        forall |r < s| starts[r + 1] <= n,
    ];
}

/// The queries of latent attention, and the row that all heads read, made and kept in one launch.
/// Each of `HEADS` queries over the root of the mean of its squares, its last numbers turned by the
/// row's position; behind them `EMPTY` numbers that say nothing, for a kernel that takes more
/// heads. Of the kept row the last numbers are turned too, and the first rounded to `BITS` bits
/// with a power of two, `2^-LEAST` or more, for `SCALE` of them. `turns` has a row a position: the
/// cosines, then the sines.
///
/// The kept row is three values, the codes, their scales and the floats, each stored where it is
/// made: what reads them multiplies a code by its scale. `slots[t]` is the pool row of row `t`'s
/// position, and one below 0 is stored nowhere. No launch is given `table`, `lens`, `starts` or
/// `first`: they say which row a position has, and that no row in use is written.
#[part]
pub fn query_and_row<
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
    first: Facts![i32; REQS],
) {
    requires![at only:
        forall |t < ROWS| 0 <= pos[t] && pos[t] < S.MAX_LEN,
        slid_slots::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts, first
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

/// Which kept rows a row reads, of requests that give old pages back: `first[r]` pages of request
/// `r` have left, `low[t]` is the first position that row `t` reads, `listed[r]` the positions on
/// the pages that are left. A row reads the last `WINDOW` positions of its request up to its own,
/// or all where there are fewer, and none on a page that has left.
///
/// The launch asks [`rows_by_request`] and [`lengths`] beside it.
#[part]
pub fn slid_rows<
    const PAGE: usize,
    const TABLE_ROW: usize,
    const MAX_LEN: usize,
    const MAX_SLOTS: usize,
    const WINDOW: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    table: Table![i32; REQS of held <= MAX_SLOTS, TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        forall |x < held * TABLE_ROW| 0 <= table[x] && table[x] < pages,
        forall |r < REQS| 0 <= listed[r] && listed[r] <= PAGE * TABLE_ROW,
        forall |r < s| 0 <= first[r] && first[r] < div_ceil(MAX_LEN - WINDOW + 1, PAGE) && listed[r] == lens[r] - PAGE * first[r],
        forall |r < s| lens[r] - PAGE * first[r] <= PAGE * TABLE_ROW,
        forall |t < n| 0 <= low[t] && low[t] <= MAX_LEN - WINDOW,
        forall |t < n, r < s| own(t, r) ==> PAGE * first[r] <= low[t] && last(t, r) - low[t] < WINDOW,
        forall |t < n, r < s| own(t, r) && 1 <= low[t] ==> low[t] + WINDOW <= last(t, r) + 1,
    ];
}

/// What the launch at the head of a step says of the window's list: `counts[t]` of the `COLUMNS`
/// numbers of row `t` name kept rows, the last ones up to the row's own position, each as page
/// times rows a page and place; behind them stands -1. A row past the live ones has a count of 0.
/// That a count is no less than 0 and no more than `COLUMNS` the contract says beside this, since
/// other launches of it ask for that alone.
#[part]
pub fn listed_rows<
    const S: PagedRows,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
>(
    list: In![i32; ROWS, COLUMNS],
    counts: In![i32; ROWS],
    table: In![i32; REQS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let seen = |t, r| lens[r] - starts[r + 1] + t + 1;
    facts![
        forall |t < ROWS - n| counts[t + n] <= 0,
        forall |t < n, r < s| own(t, r) ==> counts[t] <= seen(t, r),
        forall |t < n, r < s| own(t, r) && seen(t, r) <= COLUMNS ==> seen(t, r) <= counts[t],
        forall |t < n, r < s| own(t, r) && COLUMNS <= seen(t, r) ==> COLUMNS <= counts[t],
        forall |x < ROWS * COLUMNS| -1 <= list[x] && list[x] < S.PAGE * pages,
        forall |t < ROWS, k < COLUMNS| counts[t] <= k ==> list[t * COLUMNS + k] <= -1,
        forall |t < n, k < COLUMNS, r < s, p < S.TABLE_ROW, i < S.PAGE|
            own(t, r) && k < counts[t]
                && S.PAGE * (first[r] + p) + i <= seen(t, r) - counts[t] + k
                && seen(t, r) - counts[t] + k <= S.PAGE * (first[r] + p) + i
            ==> S.PAGE * table[r * S.TABLE_ROW + p] + i <= list[t * COLUMNS + k]
                && list[t * COLUMNS + k] <= S.PAGE * table[r * S.TABLE_ROW + p] + i,
    ];
}

/// What [`listed_rows`](fn@listed_rows) says, of a list of entries: one for a block of `BLOCK`
/// positions, where a row reads all that are closed at its position: `closed[t]` of them, and the
/// list has room for the most that a request can have. The entries' pool keeps every page.
#[part]
pub fn listed_entries<
    const S: PagedRows,
    const BLOCK: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<ENTRY_PAGES, 1>,
>(
    list: In![i32; ROWS, COLUMNS],
    closed: In![i32; ROWS],
    table: In![i32; REQS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |t < n| 0 <= closed[t],
        forall |t < n, r < s| own(t, r) ==> BLOCK * closed[t] <= lens[r] - starts[r + 1] + t + 1,
        // In the order in which the plan verifier compares it: the length, the start, the count.
        forall |t < n, r < s| own(t, r) ==> 1 < -lens[r] + starts[r + 1] - t + BLOCK * closed[t] + BLOCK,
        forall |t < ROWS - n| closed[t + n] <= 0,
        forall |x < ROWS * COLUMNS| -1 <= list[x] && list[x] < S.PAGE * pages,
        forall |t < ROWS, k < COLUMNS| closed[t] <= k ==> list[t * COLUMNS + k] <= -1,
        forall |t < n, r < s, p < S.TABLE_ROW, i < S.PAGE| own(t, r) && S.PAGE * p + i < closed[t]
            ==> S.PAGE * table[r * S.TABLE_ROW + p] + i <= list[t * COLUMNS + S.PAGE * p + i]
                && list[t * COLUMNS + S.PAGE * p + i] <= S.PAGE * table[r * S.TABLE_ROW + p] + i,
    ];
}

/// `HEADS` queries over the last `WINDOW` kept rows of their request, their own among them, and
/// over one sink a head. Behind the queries, the sinks and the results stand those of `EMPTY` heads
/// that fill up to what the kernel takes: they are read and written and say nothing.
///
/// **The call reads the kept rows that `list` names**, page times rows a page and place, which a
/// launch in front makes; each whole, with the byte that fills its scales up. **The last row of
/// page 0 is read for each place of a list that names no row**, and thrown away, whoever has that
/// page.
#[part]
pub fn attend_kept<
    F: Format,
    const S: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const WINDOW: usize,
    const COLS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    lists: Launch,
    attended: Launch,
    writers: Launches,
    q: In![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
    sink: In![f32; HEADS + EMPTY],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    list: Scratch![i32; ROWS, WINDOW],
    out: Out![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at lists: rows_by_request::<n, s>(starts)];
    requires![at lists: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at lists: slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
        table, lens, starts, first, low, listed
    )];
    reads![at attended:
        pool[S.PAGE_BYTES * p + S.ROW * i + size(F) * b]
            [t < ROWS, k < WINDOW, b < S.ROW / size(F), p < pages, i < S.PAGE]
            where list[t * WINDOW + k] <= S.PAGE * p + i && S.PAGE * p + i <= list[t * WINDOW + k],
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + size(F) * b]
            [t < ROWS, k < WINDOW, b < S.SCALES / size(F), p < pages, i < S.PAGE]
            where list[t * WINDOW + k] <= S.PAGE * p + i && S.PAGE * p + i <= list[t * WINDOW + k],
        pool[S.ROW * (S.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < S.ROW / size(F)],
        pool[S.PAGE * S.ROW + S.SCALES * (S.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < S.SCALES / size(F)],
    ];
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
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, j < WINDOW, el < S.PAIRS + S.PAIRS, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let [own_out, _] =
        pieces![out: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    output![over(own_out, n)] = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.PAIRS + S.PAIRS,
            S.SCALE,
            WINDOW,
            0,
            0,
            code(F),
        ],
        [own_q, own_sink, codes, scales, floats],
    );
}

/// [`attend_kept`], and over the entries of every block of `BLOCK` positions that is closed at the
/// row's position, its own block's among them where it ends one: `closed[t]` of them, which a
/// launch in front counts and lists in `list_2`, and says of both what
/// [`listed_entries`](fn@listed_entries) has. They are kept in a pool of their own, `E`, which has
/// a table of its own, `table_2`, and the step's lengths and starts, and whose page 0 is loaded in
/// the same way.
#[part]
pub fn attend_kept_and_entries<
    F: Format,
    const S: PagedRows,
    const E: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const WINDOW: usize,
    const COLS: usize,
    const BLOCK: usize,
    const BLOCKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    entry_pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    lists: Launch,
    entries: Launch,
    attended: Launch,
    writers: Launches,
    q: In![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
    sink: In![f32; HEADS + EMPTY],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    list: Scratch![i32; ROWS, WINDOW],
    pool_2: Pool![F; entry_pages],
    table_2: Table![i32; REQS of held <= E.MAX_SLOTS, E.TABLE_ROW],
    closed: Scratch![i32; ROWS],
    list_2: Scratch![i32; ROWS, BLOCKS],
    out: Out![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    let entry_at = |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.ROW * i;
    let entry_scale_at =
        |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.PAGE * E.ROW + E.SCALES * i;
    requires![at [lists, entries]: rows_by_request::<n, s>(starts)];
    requires![at [lists, entries]: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at lists: slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
        table, lens, starts, first, low, listed
    )];
    checks![BLOCKS == E.PAGE * E.TABLE_ROW, S.MAX_LEN <= E.MAX_LEN];
    requires![at entries: forall |x < held * E.TABLE_ROW| 0 <= table_2[x] && table_2[x] < entry_pages];
    reads![at attended:
        pool[S.PAGE_BYTES * p + S.ROW * i + size(F) * b]
            [t < ROWS, k < WINDOW, b < S.ROW / size(F), p < pages, i < S.PAGE]
            where list[t * WINDOW + k] <= S.PAGE * p + i && S.PAGE * p + i <= list[t * WINDOW + k],
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + size(F) * b]
            [t < ROWS, k < WINDOW, b < S.SCALES / size(F), p < pages, i < S.PAGE]
            where list[t * WINDOW + k] <= S.PAGE * p + i && S.PAGE * p + i <= list[t * WINDOW + k],
        pool[S.ROW * (S.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < S.ROW / size(F)],
        pool[S.PAGE * S.ROW + S.SCALES * (S.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < S.SCALES / size(F)],
        pool_2[E.PAGE_BYTES * p + E.ROW * i + size(F) * b]
            [t < ROWS, k < BLOCKS, b < E.ROW / size(F), p < entry_pages, i < E.PAGE]
            where list_2[t * BLOCKS + k] <= E.PAGE * p + i && E.PAGE * p + i <= list_2[t * BLOCKS + k],
        pool_2[E.PAGE_BYTES * p + E.PAGE * E.ROW + E.SCALES * i + size(F) * b]
            [t < ROWS, k < BLOCKS, b < E.SCALES / size(F), p < entry_pages, i < E.PAGE]
            where list_2[t * BLOCKS + k] <= E.PAGE * p + i && E.PAGE * p + i <= list_2[t * BLOCKS + k],
        pool_2[E.ROW * (E.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < E.ROW / size(F)],
        pool_2[E.PAGE * E.ROW + E.SCALES * (E.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < E.SCALES / size(F)],
    ];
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
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, j < WINDOW, el < S.PAIRS + S.PAIRS, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let entry_codes = port![
        pool_2[entry_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed[t] key(position, BLOCK * j + BLOCK - 1)
        members closed[t]
    ];
    let entry_scales = port![
        pool_2[entry_scale_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed[t] key(position, BLOCK * j + BLOCK - 1)
        members closed[t]
    ];
    let entry_floats = port![
        pool_2[entry_at(r, p, i) + E.STAYS + size(F) * el][t < n, j < BLOCKS, el < E.PAIRS + E.PAIRS, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed[t] key(position, BLOCK * j + BLOCK - 1)
        members closed[t]
    ];
    let [own_out, _] =
        pieces![out: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    output![over(own_out, n)] = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.PAIRS + S.PAIRS,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            own_q,
            own_sink,
            codes,
            scales,
            floats,
            entry_codes,
            entry_scales,
            entry_floats,
        ],
    );
}

/// [`attend_kept_and_entries`], but of the closed blocks' entries only those that `choice` names,
/// up to `CHOSEN` a row: all of them where no more are closed. `closed[t]` counts the closed
/// blocks, and the first `counts_2[t]` places of the choice are looked at
/// ([`counted_blocks`](fn@crate::index::counted_blocks)); launches in front make both once a step.
/// `list_2` has the rows of the pool that the numbers name
/// ([`chosen_rows`](fn@crate::index::chosen_rows)), made in each layer. **Of the numbers themselves
/// nothing is asked**: they may come from another GPU.
#[part]
pub fn attend_kept_and_chosen<
    F: Format,
    const S: PagedRows,
    const E: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const WINDOW: usize,
    const COLS: usize,
    const BLOCK: usize,
    const BLOCKS: usize,
    const CHOSEN: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    entry_pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    lists: Launch,
    counted: Launch,
    entries: Launch,
    attended: Launch,
    writers: Launches,
    q: In![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
    sink: In![f32; HEADS + EMPTY],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    list: Scratch![i32; ROWS, WINDOW],
    pool_2: Pool![F; entry_pages],
    table_2: Table![i32; REQS of held <= E.MAX_SLOTS, E.TABLE_ROW],
    closed: Scratch![i32; ROWS],
    counts_2: Scratch![i32; ROWS],
    choice: In![i32; n, CHOSEN],
    list_2: Scratch![i32; ROWS, CHOSEN],
    out: Out![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    let entry_at = |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.ROW * i;
    let entry_scale_at =
        |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.PAGE * E.ROW + E.SCALES * i;
    requires![at [lists, counted, entries]: rows_by_request::<n, s>(starts)];
    requires![at [lists, counted]: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at lists: slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
        table, lens, starts, first, low, listed
    )];
    checks![BLOCKS == E.PAGE * E.TABLE_ROW, S.MAX_LEN <= E.MAX_LEN];
    requires![at entries: forall |x < held * E.TABLE_ROW| 0 <= table_2[x] && table_2[x] < entry_pages];
    reads![at attended:
        pool[S.PAGE_BYTES * p + S.ROW * i + size(F) * b]
            [t < ROWS, k < WINDOW, b < S.ROW / size(F), p < pages, i < S.PAGE]
            where list[t * WINDOW + k] <= S.PAGE * p + i && S.PAGE * p + i <= list[t * WINDOW + k],
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + size(F) * b]
            [t < ROWS, k < WINDOW, b < S.SCALES / size(F), p < pages, i < S.PAGE]
            where list[t * WINDOW + k] <= S.PAGE * p + i && S.PAGE * p + i <= list[t * WINDOW + k],
        pool[S.ROW * (S.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < S.ROW / size(F)],
        pool[S.PAGE * S.ROW + S.SCALES * (S.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < S.SCALES / size(F)],
        pool_2[E.PAGE_BYTES * p + E.ROW * i + size(F) * b]
            [t < ROWS, k < CHOSEN, b < E.ROW / size(F), p < entry_pages, i < E.PAGE]
            where list_2[t * CHOSEN + k] <= E.PAGE * p + i && E.PAGE * p + i <= list_2[t * CHOSEN + k],
        pool_2[E.PAGE_BYTES * p + E.PAGE * E.ROW + E.SCALES * i + size(F) * b]
            [t < ROWS, k < CHOSEN, b < E.SCALES / size(F), p < entry_pages, i < E.PAGE]
            where list_2[t * CHOSEN + k] <= E.PAGE * p + i && E.PAGE * p + i <= list_2[t * CHOSEN + k],
        pool_2[E.ROW * (E.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < E.ROW / size(F)],
        pool_2[E.PAGE * E.ROW + E.SCALES * (E.PAGE - 1) + size(F) * b][_ < 1, _ < 1, b < E.SCALES / size(F)],
    ];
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
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, j < WINDOW, el < S.PAIRS + S.PAIRS, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let entry_codes = port![
        pool_2[entry_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed[t] key(position, BLOCK * j + BLOCK - 1)
        members closed[t]
    ];
    let entry_scales = port![
        pool_2[entry_scale_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed[t] key(position, BLOCK * j + BLOCK - 1)
        members closed[t]
    ];
    let entry_floats = port![
        pool_2[entry_at(r, p, i) + E.STAYS + size(F) * el][t < n, j < BLOCKS, el < E.PAIRS + E.PAIRS, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed[t] key(position, BLOCK * j + BLOCK - 1)
        members closed[t]
    ];
    let [choice] = ports![choice];
    let [own_out, _] =
        pieces![out: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    output![over(own_out, n)] = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.PAIRS + S.PAIRS,
            S.SCALE,
            WINDOW,
            BLOCK,
            CHOSEN,
            code(F),
        ],
        [
            own_q,
            own_sink,
            codes,
            scales,
            floats,
            entry_codes,
            entry_scales,
            entry_floats,
            choice,
        ],
    );
}

/// **How the blocks of a step hold its rows**, `TOGETHER` rows of one request each, in a step of
/// `PIECES` pieces with `EACH` rows and `PER` blocks. The word behind the places of a block is
/// `APART` times its first row and how many rows it has, `t` and `d + 1` below, or 0 for none.
///
/// The first block of a piece begins with the piece's first row and each other one where the one
/// before it ends, so every live row is in one block and no other row is in any. A block has fewer
/// than `TOGETHER` rows only where its request ends or the piece does.
#[part]
pub fn blocks_of_rows<
    const PIECES: usize,
    const EACH: usize,
    const PER: usize,
    const TOGETHER: usize,
    const APART: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; PIECES * PER, COLUMNS + 1],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let word = |h, g| list[(COLUMNS + 1) * (PER * h + g) + COLUMNS];
    let holds = |h, g, t, d| APART * t + d + 1 <= word(h, g) && word(h, g) <= APART * t + d + 1;
    // The word of the next block, of a piece's first and of its last.
    let next = |h, g| list[(COLUMNS + 1) * (PER * h + g + 1) + COLUMNS];
    let first = |h| list[(COLUMNS + 1) * (PER * h) + COLUMNS];
    let last = |h| list[(COLUMNS + 1) * (PER * h + PER - 1) + COLUMNS];
    facts![
        forall |h < PIECES, g < PER| 0 <= word(h, g) && word(h, g) < APART * ROWS,
        // A word is 0, or it says a row and one to `TOGETHER` of them.
        forall |h < PIECES, g < PER, t < ROWS| APART * t <= word(h, g) && word(h, g) <= APART * t ==> t <= 0,
        forall |h < PIECES, g < PER, t < ROWS, d < APART - 1| holds(h, g, t, d) ==> d + 1 <= TOGETHER,
        forall |h < PIECES, t < n| EACH * h <= t && t <= EACH * h ==> APART * t + 1 <= first(h) && first(h) <= APART * t + TOGETHER,
        forall |h < PIECES| n <= EACH * h ==> first(h) <= 0,
        forall |h < PIECES, g < PER - 1| word(h, g) <= 0 ==> next(h, g) <= 0,
        forall |h < PIECES, g < PER - 1, t < ROWS, d < TOGETHER, u < ROWS, e < TOGETHER|
            holds(h, g, t, d) && APART * u + e + 1 <= next(h, g) && next(h, g) <= APART * u + e + 1 ==> t + d + 1 <= u && u <= t + d + 1,
        forall |h < PIECES, g < PER - 1, t < ROWS, d < TOGETHER, u < n|
            holds(h, g, t, d) && t + d + 1 <= u && u < EACH * h + EACH ==> 1 <= next(h, g),
        forall |h < PIECES, t < n, d < TOGETHER, u < n| APART * t + d + 1 <= last(h) && last(h) <= APART * t + d + 1 && u < EACH * h + EACH ==> u <= t + d,
        forall |h < PIECES, g < PER, t < ROWS, d < TOGETHER| holds(h, g, t, d) ==> t + d + 1 <= n && t + d + 1 <= EACH * h + EACH,
        forall |h < PIECES, g < PER, t < n, d < TOGETHER, r < s| holds(h, g, t, d) && own(t, r) ==> t + d + 1 <= starts[r + 1],
        forall |h < PIECES, g < PER, t < n, d < TOGETHER - 1, r < s|
            holds(h, g, t, d) && own(t, r) && t + d + 1 < EACH * h + EACH ==> starts[r + 1] <= t + d + 1,
    ];
}

/// **Where a store's pages went that a step unpacks**: the page of the request's table that a row
/// of it reads is the `from[r] + first[r] + p`-th of `taken`. A list that is made by `from` is so a
/// list of this table's pages.
#[part]
pub fn pages_by_from<const S: PagedRows, const TAKEN: usize, n: Live<ROWS>, s: Live<REQS>>(
    taken: In![i32; TAKEN],
    from: In![i32; REQS],
    table: In![i32; REQS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        forall |t < n, r < s, p < S.TABLE_ROW, e < S.PAGE|
            own(t, r) && low[t] <= S.PAGE * (first[r] + p) + e && S.PAGE * (first[r] + p) + e <= last(t, r)
            ==> 0 <= from[r] + first[r] + p && from[r] + first[r] + p < TAKEN,
        forall |t < n, r < s, p < S.TABLE_ROW, e < S.PAGE, k < TAKEN|
            own(t, r) && low[t] <= S.PAGE * (first[r] + p) + e && S.PAGE * (first[r] + p) + e <= last(t, r)
                && from[r] + first[r] + p <= k && k <= from[r] + first[r] + p
            ==> table[r * S.TABLE_ROW + p] <= taken[k] && taken[k] <= table[r * S.TABLE_ROW + p],
    ];
}

/// [`pages_by_from`] for a store that keeps one entry for each `EVERY` positions and gives no page
/// back: page `p` of the request's table, where a row of it has closed an entry, is the
/// `from[r] + p`-th of `taken`.
#[part]
pub fn entry_pages_by_from<
    const E: PagedRows,
    const TAKEN: usize,
    const EVERY: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    taken: In![i32; TAKEN],
    from: In![i32; REQS],
    table: In![i32; REQS, E.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let kept = |t, r| lens[r] - starts[r + 1] + t + 1;
    facts![
        forall |t < n, r < s, p < E.TABLE_ROW, e < E.PAGE|
            own(t, r) && EVERY * (E.PAGE * p + e) + EVERY <= kept(t, r) ==> 0 <= from[r] + p && from[r] + p < TAKEN,
        forall |t < n, r < s, p < E.TABLE_ROW, e < E.PAGE, k < TAKEN|
            own(t, r) && EVERY * (E.PAGE * p + e) + EVERY <= kept(t, r) && from[r] + p <= k && k <= from[r] + p
            ==> table[r * E.TABLE_ROW + p] <= taken[k] && taken[k] <= table[r * E.TABLE_ROW + p],
    ];
}

/// **What a block's first places name: the window**, in the order of the text. Place `j` is the
/// `j`-th position that the block's rows read together, each once, from `low` of its first row up
/// to its last row itself. `list` names it by its row among the unpacked ones, which lie page
/// behind page as `taken` says; the table of the request has that very page there.
///
/// A place shares its word with who reads it: the word and `APART * SPAN` are `SPAN` times a number
/// `z` of four digits and the row ([`window_readers`] says the digits).
#[part]
pub fn window_places<
    const S: PagedRows,
    const TAKEN: usize,
    const BLOCKS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; BLOCKS, COLUMNS + 1],
    counts: In![i32; BLOCKS],
    taken: In![i32; TAKEN],
    table: In![i32; REQS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let word = |g| list[(COLUMNS + 1) * g + COLUMNS];
    let holds = |g, t, d| APART * t + d + 1 <= word(g) && word(g) <= APART * t + d + 1;
    // How many positions the rows of a block read of the window: up to row `t + d` itself.
    let listed_len = |t, d, r| lens[r] - starts[r + 1] + t + d + 1 - low[t];
    let named = |g, j| list[(COLUMNS + 1) * g + j] + APART * SPAN;
    facts![
        forall |g < BLOCKS| 0 <= counts[g] && counts[g] <= COLUMNS,
        forall |g < BLOCKS| word(g) <= 0 ==> counts[g] <= 0,
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s| holds(g, t, d) && own(t, r) ==> listed_len(t, d, r) <= counts[g],
        forall |g < BLOCKS, j < COLUMNS| counts[g] <= j ==> 0 <= list[(COLUMNS + 1) * g + j] && list[(COLUMNS + 1) * g + j] <= 0,
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, j < COLUMNS, z < APART + APART|
            holds(g, t, d) && own(t, r) && j < listed_len(t, d, r) && SPAN * z <= named(g, j) && named(g, j) < SPAN * z + SPAN
            ==> named(g, j) < SPAN * z + TAKEN * S.PAGE,
        // Position `S.PAGE * (first[r] + p) + e` is row `i` of page `k` of the unpacked ones: the
        // same row of the page, and the page that the request has there.
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, j < COLUMNS, z < APART + APART, k < TAKEN, i < S.PAGE, p < S.TABLE_ROW, e < S.PAGE|
            holds(g, t, d) && own(t, r) && j < listed_len(t, d, r)
                && SPAN * z + S.PAGE * k + i <= named(g, j) && named(g, j) <= SPAN * z + S.PAGE * k + i
                && S.PAGE * (first[r] + p) + e <= low[t] + j && low[t] + j <= S.PAGE * (first[r] + p) + e
            ==> i <= e && e <= i && table[r * S.TABLE_ROW + p] <= taken[k] && taken[k] <= table[r * S.TABLE_ROW + p],
    ];
}

/// **What the places behind the window's name where a block's rows read every closed entry**: entry
/// 0 up to the last that the block's last row has closed, in this order. The pages of the second
/// store lie behind the first's, page behind page as `taken_2` says; the table of the request has
/// that very page there.
#[part]
pub fn entry_places<
    const S: PagedRows,
    const E: PagedRows,
    const TAKEN: usize,
    const TAKEN_2: usize,
    const BLOCKS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; BLOCKS, COLUMNS + 1],
    counts: In![i32; BLOCKS],
    taken_2: In![i32; TAKEN_2],
    closed: In![i32; ROWS],
    table_2: In![i32; REQS, E.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    low: In![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let word = |g| list[(COLUMNS + 1) * g + COLUMNS];
    let holds = |g, t, d| APART * t + d + 1 <= word(g) && word(g) <= APART * t + d + 1;
    let listed_len = |t, d, r| lens[r] - starts[r + 1] + t + d + 1 - low[t];
    let named = |g, j| list[(COLUMNS + 1) * g + j] + APART * SPAN;
    facts![
        // Row `u` is the block's last.
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, u < n| holds(g, t, d) && own(t, r) && t + d <= u && u <= t + d
            ==> listed_len(t, d, r) + closed[u] <= counts[g] && counts[g] <= listed_len(t, d, r) + closed[u],
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, j < COLUMNS, z < APART + APART|
            holds(g, t, d) && own(t, r) && listed_len(t, d, r) <= j && j < counts[g] && SPAN * z <= named(g, j) && named(g, j) < SPAN * z + SPAN
            ==> SPAN * z + TAKEN * S.PAGE <= named(g, j) && named(g, j) < SPAN * z + TAKEN * S.PAGE + TAKEN_2 * E.PAGE,
        // Entry `E.PAGE * p + e` is row `i` of page `k`.
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, j < COLUMNS, z < APART + APART, k < TAKEN_2, i < E.PAGE, p < E.TABLE_ROW, e < E.PAGE|
            holds(g, t, d) && own(t, r) && j < counts[g]
                && SPAN * z + TAKEN * S.PAGE + E.PAGE * k + i <= named(g, j) && named(g, j) <= SPAN * z + TAKEN * S.PAGE + E.PAGE * k + i
                && E.PAGE * p + e <= j - listed_len(t, d, r) && j - listed_len(t, d, r) <= E.PAGE * p + e
            ==> i <= e && e <= i && table_2[r * E.TABLE_ROW + p] <= taken_2[k] && taken_2[k] <= table_2[r * E.TABLE_ROW + p],
    ];
}

/// **Who reads a place of the window**: row `B` of a block, its row `t + B` of the step, has one
/// digit of the place's `z`, `z` being `BIT` times twice `hi` and the digit, and `lo`. The digit is
/// `READS` for a row that reads the position and `1 - READS` for one that does not or is not there.
/// (The last row's digit is the sign of the word, so for it 0 is the one that reads.)
///
/// A fact that reads a word of row `t + B` goes over the `t` that leave room for it, `t < n - B`: a
/// block with that row ends before `n`, and a plan holds every word that a fact reads to its table
/// by the bounds alone.
#[part]
pub fn window_readers<
    const B: usize,
    const BIT: usize,
    const ABOVE: usize,
    const READS: usize,
    const BLOCKS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; BLOCKS, COLUMNS + 1],
    counts: In![i32; BLOCKS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    low: In![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let word = |g| list[(COLUMNS + 1) * g + COLUMNS];
    let holds = |g, t, d| APART * t + d + 1 <= word(g) && word(g) <= APART * t + d + 1;
    let listed_len = |t, d, r| lens[r] - starts[r + 1] + t + d + 1 - low[t];
    // The same up to row `t + B`.
    let own_len = |t, r| lens[r] - starts[r + 1] + t + B + 1 - low[t];
    let named = |g, j| list[(COLUMNS + 1) * g + j] + APART * SPAN;
    // The place's `z` where the row reads it, and where it does not.
    let z = |hi, lo| BIT * (hi + hi + READS) + lo;
    let z_not = |hi, lo| BIT * (hi + hi + 1 - READS) + lo;
    let reads =
        |g, j, hi, lo| SPAN * z(hi, lo) <= named(g, j) && named(g, j) < SPAN * z(hi, lo) + SPAN;
    let leaves = |g, j, hi, lo| {
        SPAN * z_not(hi, lo) <= named(g, j) && named(g, j) < SPAN * z_not(hi, lo) + SPAN
    };
    facts![
        // Of any place, of the window or not: a row that the block has not reads none.
        forall |g < BLOCKS, t < n, d < TOGETHER, j < COLUMNS, hi < ABOVE, lo < BIT| holds(g, t, d) && j < counts[g] && reads(g, j, hi, lo) ==> B <= d,
        // The position is `low[t] + j`: against the row's own first and last.
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, j < COLUMNS, hi < ABOVE, lo < BIT|
            holds(g, t, d) && own(t, r) && B <= d && j < listed_len(t, d, r) && reads(g, j, hi, lo) ==> j < own_len(t, r) && low[t + B] <= low[t] + j,
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, j < COLUMNS, hi < ABOVE, lo < BIT|
            holds(g, t, d) && own(t, r) && B <= d && j < own_len(t, r) && leaves(g, j, hi, lo) ==> low[t] + j < low[t + B],
    ];
}

/// **Who reads an entry where a row reads every closed one**, by the digits of [`window_readers`]:
/// row `t + B` the first `closed[t + B]` of them.
#[part]
pub fn entry_readers<
    const B: usize,
    const BIT: usize,
    const ABOVE: usize,
    const READS: usize,
    const BLOCKS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; BLOCKS, COLUMNS + 1],
    counts: In![i32; BLOCKS],
    closed: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    low: In![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let word = |g| list[(COLUMNS + 1) * g + COLUMNS];
    let holds = |g, t, d| APART * t + d + 1 <= word(g) && word(g) <= APART * t + d + 1;
    let listed_len = |t, d, r| lens[r] - starts[r + 1] + t + d + 1 - low[t];
    let named = |g, j| list[(COLUMNS + 1) * g + j] + APART * SPAN;
    // The place's `z` where the row reads it, and where it does not.
    let z = |hi, lo| BIT * (hi + hi + READS) + lo;
    let z_not = |hi, lo| BIT * (hi + hi + 1 - READS) + lo;
    let reads =
        |g, j, hi, lo| SPAN * z(hi, lo) <= named(g, j) && named(g, j) < SPAN * z(hi, lo) + SPAN;
    let leaves = |g, j, hi, lo| {
        SPAN * z_not(hi, lo) <= named(g, j) && named(g, j) < SPAN * z_not(hi, lo) + SPAN
    };
    facts![
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, j < COLUMNS, hi < ABOVE, lo < BIT|
            holds(g, t, d) && own(t, r) && B <= d && listed_len(t, d, r) <= j && j < counts[g] && reads(g, j, hi, lo) ==> j - listed_len(t, d, r) < closed[t + B],
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, j < COLUMNS, hi < ABOVE, lo < BIT|
            holds(g, t, d) && own(t, r) && B <= d && listed_len(t, d, r) <= j && j < counts[g] && leaves(g, j, hi, lo) ==> closed[t + B] <= j - listed_len(t, d, r),
    ];
}
/// **Where a step's chosen entries are unpacked**, piece by piece: `from_2` says it of each
/// request, by its sign in one of two ways. All closed entries of a request, in their order, from
/// place `from_2` on; or, where it is below 0, `CHOSEN` places for each of the request's rows in
/// the piece, from place `-1 - from_2` on. What a row reads lies before `PLACES` and before the
/// places of any later request of the piece. The word behind a piece's requests is how many places
/// it unpacks. Where it is 0 for a piece with rows, the first piece unpacked them, at the very
/// places that this piece names.
///
/// `from_2` has `PIECES` times `REQS + 1` words, as `LISTS` rows of `LISTED`: a contract of one
/// piece may have it as a plain list.
#[part]
pub fn entries_by_from<
    const PIECES: usize,
    const EACH: usize,
    const CHOSEN: usize,
    const PLACES: usize,
    const LISTS: usize,
    const LISTED: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    from_2: In![i32; LISTS, LISTED],
    closed: In![i32; ROWS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let inside = |h, t| EACH * h <= t && t < EACH * h + EACH;
    // The first place of row `t`, where its request has all its entries unpacked, and where each
    // row has `CHOSEN` places of its own: then behind those of the request's rows in the piece,
    // which begin with the request or with the piece.
    let all = |h, r| from_2[(REQS + 1) * h + r];
    let by_start = |h, r, t| CHOSEN * t - CHOSEN * starts[r] - 1 - from_2[(REQS + 1) * h + r];
    let by_piece = |h, r, t| CHOSEN * t - CHOSEN * EACH * h - 1 - from_2[(REQS + 1) * h + r];
    let begun = |h, r| EACH * h <= starts[r];
    let before = |h, r| starts[r] + 1 <= EACH * h;
    let room = |h| from_2[(REQS + 1) * h + REQS];
    // The same of the first piece.
    let all_0 = |r| from_2[r];
    let by_start_0 = |r, t| CHOSEN * t - CHOSEN * starts[r] - 1 - from_2[r];
    facts![
        forall |h < PIECES| 0 <= room(h) && room(h) <= PLACES,
        // All of a request's entries are unpacked only where they are no more than its rows may
        // choose: so many places are enough for the step.
        forall |h < PIECES, t < n, r < s| own(t, r) && inside(h, t) && 0 <= all(h, r) && 1 <= room(h) ==> all(h, r) + closed[t] <= room(h),
        forall |h < PIECES, t < n, r < s| own(t, r) && inside(h, t) && all(h, r) <= -1 && 1 <= room(h) && begun(h, r) ==> 0 <= by_start(h, r, t) && by_start(h, r, t) + CHOSEN <= room(h),
        forall |h < PIECES, t < n, r < s| own(t, r) && inside(h, t) && all(h, r) <= -1 && 1 <= room(h) && before(h, r) ==> 0 <= by_piece(h, r, t) && by_piece(h, r, t) + CHOSEN <= room(h),
        // Row `t` of one request and row `u` of a later one.
        forall |h < PIECES, t < n, r < s, u < n, v < s| own(t, r) && inside(h, t) && own(u, v) && inside(h, u) && r < v && 0 <= all(h, r) && 0 <= all(h, v) ==> all(h, r) + closed[t] <= all(h, v),
        forall |h < PIECES, t < n, r < s, u < n, v < s| own(t, r) && inside(h, t) && own(u, v) && inside(h, u) && r < v && 0 <= all(h, r) && all(h, v) <= -1 ==> all(h, r) + closed[t] <= -1 - all(h, v),
        forall |h < PIECES, t < n, r < s, u < n, v < s| own(t, r) && inside(h, t) && own(u, v) && inside(h, u) && r < v && all(h, r) <= -1 && begun(h, r) && 0 <= all(h, v) ==> by_start(h, r, t) + CHOSEN <= all(h, v),
        forall |h < PIECES, t < n, r < s, u < n, v < s| own(t, r) && inside(h, t) && own(u, v) && inside(h, u) && r < v && all(h, r) <= -1 && before(h, r) && 0 <= all(h, v) ==> by_piece(h, r, t) + CHOSEN <= all(h, v),
        forall |h < PIECES, t < n, r < s, u < n, v < s| own(t, r) && inside(h, t) && own(u, v) && inside(h, u) && r < v && all(h, r) <= -1 && begun(h, r) && all(h, v) <= -1 ==> by_start(h, r, t) + CHOSEN <= -1 - all(h, v),
        forall |h < PIECES, t < n, r < s, u < n, v < s| own(t, r) && inside(h, t) && own(u, v) && inside(h, u) && r < v && all(h, r) <= -1 && before(h, r) && all(h, v) <= -1 ==> by_piece(h, r, t) + CHOSEN <= -1 - all(h, v),
        // What the first piece unpacked for all.
        forall |h < PIECES, t < n, r < s| own(t, r) && inside(h, t) && room(h) <= 0 && 1 <= closed[t] && 0 <= all(h, r) ==> all_0(r) <= all(h, r) && all(h, r) <= all_0(r) && all_0(r) + closed[t] <= from_2[REQS],
        forall |h < PIECES, t < n, r < s| own(t, r) && inside(h, t) && room(h) <= 0 && 1 <= closed[t] && all(h, r) <= -1 && begun(h, r)
            ==> by_start_0(r, t) <= by_start(h, r, t) && by_start(h, r, t) <= by_start_0(r, t) && by_start_0(r, t) + CHOSEN <= from_2[REQS],
        forall |h < PIECES, t < n, r < s| own(t, r) && inside(h, t) && room(h) <= 0 && 1 <= closed[t] && all(h, r) <= -1 && before(h, r)
            ==> by_start_0(r, t) <= by_piece(h, r, t) && by_piece(h, r, t) <= by_start_0(r, t) && by_start_0(r, t) + CHOSEN <= from_2[REQS],
    ];
}

/// **Each place that a block's list names is one of the `ROOM` unpacked rows**, whoever reads it:
/// `list` and `counts` as [`window_places`] has them. It is the range alone, for a launch that
/// finds rows by a list which another launch made. A place that names nothing is 0, so it is held
/// too.
#[part]
pub fn unpacked_places<
    const BLOCKS: usize,
    const ROOM: usize,
    const APART: usize,
    const SPAN: usize,
    const COLUMNS: usize,
    n: Live<ROWS>,
>(
    list: In![i32; BLOCKS, COLUMNS + 1],
    counts: In![i32; BLOCKS],
) {
    let word = |g| list[(COLUMNS + 1) * g + COLUMNS];
    let named = |g, j| list[(COLUMNS + 1) * g + j] + APART * SPAN;
    facts![
        forall |g < BLOCKS| 0 <= counts[g] && counts[g] <= COLUMNS,
        forall |g < BLOCKS| 0 <= word(g) && word(g) < APART * ROWS,
        forall |g < BLOCKS, j < COLUMNS, z < APART + APART| SPAN * z <= named(g, j) && named(g, j) < SPAN * z + SPAN ==> named(g, j) < SPAN * z + ROOM,
    ];
}

/// **What the places behind the window's name where an index chose the entries**, and what row `B`
/// of a block has of them, by the digits of [`window_readers`]. The places rise, so each is named
/// once. A row reads places of its own request alone, by `from_2` as [`entries_by_from`] has it:
/// entries that the row has closed, or its own `counts_2` numbers. And every closed number that the
/// row chose is there and is read by it.
///
/// **What it does not say**: that a row chose an entry which it reads, where all of the request's
/// are unpacked. "One of its numbers is this one" is no sum of words; the kernel's text says it,
/// and a program on an H100 held it to lists made by the host.
#[part]
pub fn chosen_readers<
    const B: usize,
    const BIT: usize,
    const ABOVE: usize,
    const READS: usize,
    const PIECES: usize,
    const EACH: usize,
    const BLOCKS: usize,
    const BEHIND: usize,
    const CHOSEN: usize,
    const PLACES: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const COLUMNS: usize,
    const LISTS: usize,
    const LISTED: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    list: In![i32; BLOCKS, COLUMNS + 1],
    counts: In![i32; BLOCKS],
    choice: In![i32; n, CHOSEN],
    closed: In![i32; ROWS],
    counts_2: In![i32; ROWS],
    from_2: In![i32; LISTS, LISTED],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    low: In![i32; n],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let inside = |h, t| EACH * h <= t && t < EACH * h + EACH;
    // The first place of row `t`, where its request has all its entries unpacked, and where each
    // row has `CHOSEN` places of its own: then behind those of the request's rows in the piece,
    // which begin with the request or with the piece.
    let all = |h, r| from_2[(REQS + 1) * h + r];
    let by_start = |h, r, t| CHOSEN * t - CHOSEN * starts[r] - 1 - from_2[(REQS + 1) * h + r];
    let by_piece = |h, r, t| CHOSEN * t - CHOSEN * EACH * h - 1 - from_2[(REQS + 1) * h + r];
    let begun = |h, r| EACH * h <= starts[r];
    let before = |h, r| starts[r] + 1 <= EACH * h;
    let word = |g| list[(COLUMNS + 1) * g + COLUMNS];
    let holds = |g, t, d| APART * t + d + 1 <= word(g) && word(g) <= APART * t + d + 1;
    let listed_len = |t, d, r| lens[r] - starts[r + 1] + t + d + 1 - low[t];
    let named = |g, j| list[(COLUMNS + 1) * g + j] + APART * SPAN;
    // The place's `z` where the row reads it, and where it does not.
    let z = |hi, lo| BIT * (hi + hi + READS) + lo;
    let z_not = |hi, lo| BIT * (hi + hi + 1 - READS) + lo;
    let reads =
        |g, j, hi, lo| SPAN * z(hi, lo) <= named(g, j) && named(g, j) < SPAN * z(hi, lo) + SPAN;
    let leaves = |g, j, hi, lo| {
        SPAN * z_not(hi, lo) <= named(g, j) && named(g, j) < SPAN * z_not(hi, lo) + SPAN
    };
    // Its place among the entries', where its digits are `z`.
    let at = |g, j, y| named(g, j) - SPAN * y - BEHIND;
    let read_at = |g, j, hi, lo| named(g, j) - SPAN * z(hi, lo) - BEHIND;
    let left_at = |g, j, hi, lo| named(g, j) - SPAN * z_not(hi, lo) - BEHIND;
    // The next place of the list.
    let next = |g, j| list[(COLUMNS + 1) * g + j + 1] + APART * SPAN;
    let next_at = |g, j, x| next(g, j) - SPAN * x - BEHIND;
    let of = |g, t, d, r, h| holds(g, t, d) && own(t, r) && inside(h, t) && B <= d;
    // Number `k` that row `t + B` chose, and that it is one of its closed ones.
    let number = |t, k| choice[CHOSEN * (t + B) + k];
    let good = |t, k| k < counts_2[t + B] && 0 <= number(t, k) && number(t, k) < closed[t + B];
    facts![
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, j < COLUMNS, y < APART + APART| holds(g, t, d) && own(t, r) && listed_len(t, d, r) <= j && j < counts[g] && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> 0 <= at(g, j, y) && at(g, j, y) < PLACES,
        forall |g < BLOCKS, t < n, d < TOGETHER, r < s, j < COLUMNS - 1, y < APART + APART, x < APART + APART|
            holds(g, t, d) && own(t, r) && listed_len(t, d, r) <= j && j + 1 < counts[g]
                && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN && SPAN * x <= next(g, j) && next(g, j) < SPAN * x + SPAN
            ==> at(g, j, y) < next_at(g, j, x),
        // What the row reads is its own.
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, j < COLUMNS, hi < ABOVE, lo < BIT|
            of(g, t, d, r, h) && listed_len(t, d, r) <= j && j < counts[g] && reads(g, j, hi, lo) && 0 <= all(h, r)
            ==> all(h, r) <= read_at(g, j, hi, lo) && read_at(g, j, hi, lo) < all(h, r) + closed[t + B],
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, j < COLUMNS, hi < ABOVE, lo < BIT|
            of(g, t, d, r, h) && listed_len(t, d, r) <= j && j < counts[g] && reads(g, j, hi, lo) && all(h, r) <= -1 && begun(h, r)
            ==> by_start(h, r, t + B) <= read_at(g, j, hi, lo) && read_at(g, j, hi, lo) < by_start(h, r, t + B) + counts_2[t + B],
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, j < COLUMNS, hi < ABOVE, lo < BIT|
            of(g, t, d, r, h) && listed_len(t, d, r) <= j && j < counts[g] && reads(g, j, hi, lo) && all(h, r) <= -1 && before(h, r)
            ==> by_piece(h, r, t + B) <= read_at(g, j, hi, lo) && read_at(g, j, hi, lo) < by_piece(h, r, t + B) + counts_2[t + B],
        // A number that it chose: there is a place at all, none of two neighbours leaves it out,
        // nor the first, nor the last.
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN| of(g, t, d, r, h) && good(t, k) ==> listed_len(t, d, r) < counts[g],
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, y < APART + APART| of(g, t, d, r, h) && good(t, k) && 0 <= all(h, r) && listed_len(t, d, r) <= j && j <= listed_len(t, d, r) && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> at(g, j, y) <= all(h, r) + number(t, k),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, y < APART + APART| of(g, t, d, r, h) && good(t, k) && 0 <= all(h, r) && counts[g] - 1 <= j && j <= counts[g] - 1 && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> all(h, r) + number(t, k) <= at(g, j, y),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS - 1, y < APART + APART, x < APART + APART| of(g, t, d, r, h) && good(t, k) && 0 <= all(h, r) && listed_len(t, d, r) <= j && j + 1 < counts[g]
                && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN && SPAN * x <= next(g, j) && next(g, j) < SPAN * x + SPAN && at(g, j, y) < all(h, r) + number(t, k)
            ==> next_at(g, j, x) <= all(h, r) + number(t, k),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, hi < ABOVE, lo < BIT| of(g, t, d, r, h) && good(t, k) && 0 <= all(h, r) && listed_len(t, d, r) <= j && j < counts[g] && leaves(g, j, hi, lo)
                && all(h, r) + number(t, k) <= left_at(g, j, hi, lo)
            ==> all(h, r) + number(t, k) < left_at(g, j, hi, lo),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, y < APART + APART| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && begun(h, r) && listed_len(t, d, r) <= j && j <= listed_len(t, d, r) && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> at(g, j, y) <= by_start(h, r, t + B) + k,
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, y < APART + APART| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && begun(h, r) && counts[g] - 1 <= j && j <= counts[g] - 1 && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> by_start(h, r, t + B) + k <= at(g, j, y),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS - 1, y < APART + APART, x < APART + APART| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && begun(h, r) && listed_len(t, d, r) <= j && j + 1 < counts[g]
                && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN && SPAN * x <= next(g, j) && next(g, j) < SPAN * x + SPAN && at(g, j, y) < by_start(h, r, t + B) + k
            ==> next_at(g, j, x) <= by_start(h, r, t + B) + k,
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, hi < ABOVE, lo < BIT| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && begun(h, r) && listed_len(t, d, r) <= j && j < counts[g] && leaves(g, j, hi, lo)
                && by_start(h, r, t + B) + k <= left_at(g, j, hi, lo)
            ==> by_start(h, r, t + B) + k < left_at(g, j, hi, lo),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, y < APART + APART| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && before(h, r) && listed_len(t, d, r) <= j && j <= listed_len(t, d, r) && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> at(g, j, y) <= by_piece(h, r, t + B) + k,
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, y < APART + APART| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && before(h, r) && counts[g] - 1 <= j && j <= counts[g] - 1 && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN
            ==> by_piece(h, r, t + B) + k <= at(g, j, y),
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS - 1, y < APART + APART, x < APART + APART| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && before(h, r) && listed_len(t, d, r) <= j && j + 1 < counts[g]
                && SPAN * y <= named(g, j) && named(g, j) < SPAN * y + SPAN && SPAN * x <= next(g, j) && next(g, j) < SPAN * x + SPAN && at(g, j, y) < by_piece(h, r, t + B) + k
            ==> next_at(g, j, x) <= by_piece(h, r, t + B) + k,
        forall |g < BLOCKS, t < n - B, d < TOGETHER, r < s, h < PIECES, k < CHOSEN, j < COLUMNS, hi < ABOVE, lo < BIT| of(g, t, d, r, h) && good(t, k) && all(h, r) <= -1 && before(h, r) && listed_len(t, d, r) <= j && j < counts[g] && leaves(g, j, hi, lo)
                && by_piece(h, r, t + B) + k <= left_at(g, j, hi, lo)
            ==> by_piece(h, r, t + B) + k < left_at(g, j, hi, lo),
    ];
}

/// [`attend_kept_and_entries`] by a kernel that takes the kept rows as numbers of `F`: launches in
/// front unpack whole pages, those that `taken` names of the first store, `TAKEN` of them, and
/// `taken_2` of the second. **So the call reads each row of each such page**, whether a row of the
/// step attends to it or not, and page 0 where fewer are needed. What the result is does not
/// change: each row still attends to the last `WINDOW` of its request and to its `closed` entries.
/// The `EMPTY` heads are neither read nor written.
#[part]
pub fn attend_unpacked_and_entries<
    F: Format,
    const S: PagedRows,
    const E: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const WINDOW: usize,
    const TAKEN: usize,
    const TAKEN_2: usize,
    const BLOCK: usize,
    const BLOCKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    entry_pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    by_rows: Launches,
    by_lengths: Launches,
    tables: Launches,
    entries: Launches,
    unpacked_2: Launch,
    unpacked: Launch,
    writers: Launch,
    q: In![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
    sink: In![f32; HEADS + EMPTY],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    taken: Scratch![i32; TAKEN],
    pool_2: Pool![F; entry_pages],
    table_2: Table![i32; REQS of held <= E.MAX_SLOTS, E.TABLE_ROW],
    closed: Scratch![i32; ROWS],
    taken_2: Scratch![i32; TAKEN_2],
    out: Out![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    let entry_at = |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.ROW * i;
    let entry_scale_at =
        |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.PAGE * E.ROW + E.SCALES * i;
    checks![BLOCKS == E.PAGE * E.TABLE_ROW, S.MAX_LEN <= E.MAX_LEN];
    requires![at by_rows: rows_by_request::<n, s>(starts)];
    requires![at by_lengths: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at tables:
        REQS <= held,
        held <= S.MAX_SLOTS,
    ];
    requires![at tables: slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
        table, lens, starts, first, low, listed
    )];
    requires![at entries:
        REQS <= held,
        held <= E.MAX_SLOTS,
        forall |x < held * E.TABLE_ROW| 0 <= table_2[x] && table_2[x] < entry_pages,
    ];
    reads![at unpacked_2:
        pool_2[E.PAGE_BYTES * p + E.ROW * i + size(F) * b][k < TAKEN_2, i < E.PAGE, b < E.ROW / size(F), p < entry_pages]
            where taken_2[k] <= p && p <= taken_2[k],
        pool_2[E.PAGE_BYTES * p + E.PAGE * E.ROW + E.SCALES * i + size(F) * b][k < TAKEN_2, i < E.PAGE, b < E.SCALES / size(F), p < entry_pages]
            where taken_2[k] <= p && p <= taken_2[k],
    ];
    reads![at unpacked:
        pool[S.PAGE_BYTES * p + S.ROW * i + size(F) * b][k < TAKEN, i < S.PAGE, b < S.ROW / size(F), p < pages]
            where taken[k] <= p && p <= taken[k],
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + size(F) * b][k < TAKEN, i < S.PAGE, b < S.SCALES / size(F), p < pages]
            where taken[k] <= p && p <= taken[k],
    ];
    items![n];
    let [own_q, _] =
        pieces![q: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    let [own_sink, _] = pieces![sink: HEADS, EMPTY];
    let [own_out, _] =
        pieces![out: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    // Of the `HEADS + EMPTY` heads that a launch is given it loads the first `HEADS`.
    reads![at writers: over(own_q, ROWS), over(own_sink, 1)];
    // A result, and the box that the kernel's map of the results is: all heads of a row. The
    // `EMPTY` ones may be written, and nothing is said of their value: they are no output. The
    // kernel stores the first `HEADS` alone.
    writes![at writers: over(own_out, ROWS), out[size(F) * ((HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS) * t + (S.STAYS + S.PAIRS + S.PAIRS) * h + e)][t < ROWS, h < HEADS + EMPTY, e < S.STAYS + S.PAIRS + S.PAIRS]];
    let [own_q, own_sink] = ports![over(own_q, n), over(own_sink, n)];
    let codes = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, j < WINDOW, el < S.PAIRS + S.PAIRS, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let entry_codes = port![
        pool_2[entry_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed[t]
        key(position, BLOCK * j + BLOCK - 1) members closed[t]
    ];
    let entry_scales = port![
        pool_2[entry_scale_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed[t]
        key(position, BLOCK * j + BLOCK - 1) members closed[t]
    ];
    let entry_floats = port![
        pool_2[entry_at(r, p, i) + E.STAYS + size(F) * el][t < n, j < BLOCKS, el < E.PAIRS + E.PAIRS, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed[t]
        key(position, BLOCK * j + BLOCK - 1) members closed[t]
    ];
    output![over(own_out, n)] = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.PAIRS + S.PAIRS,
            S.SCALE,
            WINDOW,
            BLOCK,
            0,
            code(F),
        ],
        [
            own_q,
            own_sink,
            codes,
            scales,
            floats,
            entry_codes,
            entry_scales,
            entry_floats,
        ],
    );
}

/// The window as [`attend_unpacked_and_entries`] has it, and of the closed blocks' entries those
/// that `choice` names, as [`attend_kept_and_chosen`] has them. They are unpacked by a launch in
/// front: of each request all its entries, or the chosen ones of each of its rows, whichever are
/// fewer. **So no step unpacks more than `CHOSEN` entries a row, however long its texts are**, and
/// which rows of a page are read is not said: any of a page that the request's own table names.
#[part]
pub fn attend_unpacked_and_chosen<
    F: Format,
    const S: PagedRows,
    const E: PagedRows,
    const HEADS: usize,
    const EMPTY: usize,
    const WINDOW: usize,
    const TAKEN: usize,
    const BLOCK: usize,
    const BLOCKS: usize,
    const CHOSEN: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    entry_pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    by_rows: Launches,
    by_lengths: Launches,
    tables: Launches,
    gathered: Launches,
    unpacked: Launch,
    writers: Launches,
    q: In![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
    sink: In![f32; HEADS + EMPTY],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    taken: Scratch![i32; TAKEN],
    pool_2: Pool![F; entry_pages],
    table_2: Table![i32; REQS of held <= E.MAX_SLOTS, E.TABLE_ROW],
    closed: Scratch![i32; ROWS],
    counts_2: Scratch![i32; ROWS],
    choice: In![i32; n, CHOSEN],
    out: Out![F; n, (HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS)],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    let entry_at = |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.ROW * i;
    let entry_scale_at =
        |r, p, i| E.PAGE_BYTES * table_2[r * E.TABLE_ROW + p] + E.PAGE * E.ROW + E.SCALES * i;
    checks![BLOCKS == E.PAGE * E.TABLE_ROW, S.MAX_LEN <= E.MAX_LEN];
    requires![at by_rows: rows_by_request::<n, s>(starts)];
    requires![at by_lengths: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at tables:
        REQS <= held,
        held <= S.MAX_SLOTS,
    ];
    requires![at tables: slid_rows::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, WINDOW, n, s, pages, held>(
        table, lens, starts, first, low, listed
    )];
    requires![at gathered:
        REQS <= held,
        held <= E.MAX_SLOTS,
        forall |x < held * E.TABLE_ROW| 0 <= table_2[x] && table_2[x] < entry_pages,
    ];
    // Any row of a page that a request's table names: which ones, the choice says, or all where
    // that is less.
    reads![at gathered: pool_2[E.PAGE_BYTES * table_2[r * E.TABLE_ROW + k] + size(F) * b][r < REQS, k < E.TABLE_ROW, b < E.PAGE_BYTES / size(F)]];
    reads![at unpacked:
        pool[S.PAGE_BYTES * p + S.ROW * i + size(F) * b][k < TAKEN, i < S.PAGE, b < S.ROW / size(F), p < pages]
            where taken[k] <= p && p <= taken[k],
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + size(F) * b][k < TAKEN, i < S.PAGE, b < S.SCALES / size(F), p < pages]
            where taken[k] <= p && p <= taken[k],
    ];
    items![n];
    let [own_q, _] =
        pieces![q: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    let [own_sink, _] = pieces![sink: HEADS, EMPTY];
    let [own_out, _] =
        pieces![out: HEADS * (S.STAYS + S.PAIRS + S.PAIRS), EMPTY * (S.STAYS + S.PAIRS + S.PAIRS)];
    // Of the `HEADS + EMPTY` heads that a launch is given it loads the first `HEADS`.
    reads![at writers: over(own_q, ROWS), over(own_sink, 1)];
    // A result, and the box that the kernel's map of the results is: all heads of a row. The
    // `EMPTY` ones may be written, and nothing is said of their value: they are no output. The
    // kernel stores the first `HEADS` alone.
    writes![at writers: over(own_out, ROWS), out[size(F) * ((HEADS + EMPTY) * (S.STAYS + S.PAIRS + S.PAIRS) * t + (S.STAYS + S.PAIRS + S.PAIRS) * h + e)][t < ROWS, h < HEADS + EMPTY, e < S.STAYS + S.PAIRS + S.PAIRS]];
    let [own_q, own_sink] = ports![over(own_q, n), over(own_sink, n)];
    let codes = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + el]
            [t < n, j < WINDOW, el < S.STAYS, r < s, p < S.TABLE_ROW, i < S.PAGE] holds fp8_e4m3
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let scales = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, j < WINDOW, el < S.STAYS / S.SCALE, r < s, p < S.TABLE_ROW, i < S.PAGE] holds ue8m0
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let floats = port![
        pool[S.PAGE_BYTES * table[r * S.TABLE_ROW + p] + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, j < WINDOW, el < S.PAIRS + S.PAIRS, r < s, p < S.TABLE_ROW, i < S.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && S.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - S.PAGE * (first[r] + p) - i <= 0
            && S.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let entry_codes = port![
        pool_2[entry_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS, r < s, (p, i) = split(j, E.PAGE)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed[t]
        key(position, BLOCK * j + BLOCK - 1) members closed[t]
    ];
    let entry_scales = port![
        pool_2[entry_scale_at(r, p, i) + el][t < n, j < BLOCKS, el < E.STAYS / E.SCALE, r < s, (p, i) = split(j, E.PAGE)] holds ue8m0
        pin r (own(t, r)) where j < closed[t]
        key(position, BLOCK * j + BLOCK - 1) members closed[t]
    ];
    let entry_floats = port![
        pool_2[entry_at(r, p, i) + E.STAYS + size(F) * el][t < n, j < BLOCKS, el < E.PAIRS + E.PAIRS, r < s, (p, i) = split(j, E.PAGE)]
        pin r (own(t, r)) where j < closed[t]
        key(position, BLOCK * j + BLOCK - 1) members closed[t]
    ];
    let [choice] = ports![choice];
    output![over(own_out, n)] = op(
        "coral/attend-blocks",
        [
            HEADS,
            S.STAYS + S.PAIRS + S.PAIRS,
            S.PAIRS + S.PAIRS,
            S.SCALE,
            WINDOW,
            BLOCK,
            CHOSEN,
            code(F),
        ],
        [
            own_q,
            own_sink,
            codes,
            scales,
            floats,
            entry_codes,
            entry_scales,
            entry_floats,
            choice,
        ],
    );
}
