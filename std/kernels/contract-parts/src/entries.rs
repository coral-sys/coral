//! What an entry is made of, a row of values and a row of gates for each position, kept until the
//! block that it stands for closes.
use crate::kept::{slid_rows, slid_slots, PagedRows};
use crate::paged::{kv_rows, lengths, rows_by_request, slots_of};
use coral_kernel_contract_forms::part;

/// The numbers of such rows and of their pages. A page has `PAGE` rows of f32 numbers, `WIDTH`
/// values and then `WIDTH` gates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct RawRows {
    /// Values of a row, and as many gates.
    pub WIDTH: usize,
    /// Positions a page.
    pub PAGE: usize,
    /// Bytes from a page to the next.
    pub PAGE_BYTES: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Table entries a request.
    pub TABLE_ROW: usize,
    /// The most requests a table holds.
    pub MAX_SLOTS: usize,
}

/// Row `t`'s values and gates stored at pool row `slots[t]`; one below 0 is stored nowhere. A gate
/// is kept with the weight of its place in the block added, `weights`, a row for each of the
/// `BLOCK` places: so an entry is made of kept rows alone. Both come from one product, the values
/// of a row before its gates, and its rows are `ROW` numbers apart.
///
/// No launch is given `table`, `lens`, `starts` or `first`: they say which row a position has, and
/// that no row in use is written.
#[part]
pub fn keep_raw<
    const S: RawRows,
    const BLOCK: usize,
    const HIDDEN: usize,
    const TERMS: usize,
    const ROW: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    only: Launch,
    made: In![f32; n, S.WIDTH + S.WIDTH; stride ROW],
    weights: In![f32; BLOCK, S.WIDTH],
    pos: In![i64; n],
    pool: Pool![f32; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    let [first_half, second_half] = pieces![made: S.WIDTH, S.WIDTH];
    reads![at only: over(first_half, ROWS), over(second_half, ROWS)];
    requires![at only:
        forall |t < ROWS| 0 <= pos[t],
        slid_slots::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts, first
        ),
    ];
    let kept_values = view![
        pool[S.PAGE_BYTES * p + size(f32) * ((S.WIDTH + S.WIDTH) * i + el)]
            [t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates = view![
        pool[S.PAGE_BYTES * p + size(f32) * ((S.WIDTH + S.WIDTH) * i + S.WIDTH + el)]
            [t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at only: kept_values, kept_gates];
    items![n];
    let [values, gates, weights, pos] = ports![
        over(first_half, n),
        over(second_half, n),
        flat(weights, n),
        pos
    ];
    let place: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, weights]);
    let gated: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates, place]);
    output![kept_values] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values);
    output![kept_gates] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated);
}

/// What the launch in front of an entry's leaves, for rows of requests whose kept rows lie in the
/// table with `raw_row` pages a request: `ends[t]` is the pool row of the entry that row `t` makes,
/// `slots[t] / BLOCK` where the slot ends a block, and -1 where it does not or where the row is
/// stored nowhere; `cells[t]` is the place in that table at which the pages of its request would
/// begin, had none left. It may be below 0. By it the launch says too where the pages that are left
/// begin and how many positions they have, for a page of `RAW_PAGE` positions: a launch that is
/// given `cells` and neither `low` nor `listed` knows by which the kept rows are named.
#[part]
pub fn ends_and_cells<
    const PAGE: usize,
    const RAW_PAGE: usize,
    const RAW_ROW: usize,
    const BLOCK: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<ENTRY_PAGES, 1>,
>(
    ends: In![i64; ROWS],
    cells: In![i32; ROWS],
    slots: In![i64; n],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    lens: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
) {
    facts![
        forall |t < n, q < PAGE * pages| BLOCK * q + BLOCK - 1 <= slots[t] && slots[t] <= BLOCK * q + BLOCK - 1
            ==> q <= ends[t] && ends[t] <= q,
        forall |t < n, q < PAGE * pages, i < BLOCK - 1| BLOCK * q + i <= slots[t] && slots[t] <= BLOCK * q + i
            ==> ends[t] <= -1,
        forall |t < n| slots[t] <= -1 ==> ends[t] <= -1,
        forall |t < ROWS - n| ends[t + n] <= -1,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1]
            ==> RAW_ROW * r <= cells[t] + first[r] && cells[t] + first[r] <= RAW_ROW * r,
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1]
            ==> RAW_PAGE * RAW_ROW * r <= low[t] + RAW_PAGE * cells[t],
        forall |t < n, r < s| starts[r] <= t && t < starts[r + 1]
            ==> lens[r] + RAW_PAGE * cells[t] <= listed[r] + RAW_PAGE * RAW_ROW * r
                && listed[r] + RAW_PAGE * RAW_ROW * r <= lens[r] + RAW_PAGE * cells[t],
    ];
}

/// The entry of a block of `BLOCK` positions, made and kept in the row that ends it: the mean of
/// the values that are kept for the last `WINDOW` positions, `BLOCK` times one more than `BEFORE`,
/// or of all where there are fewer, weighted by the softmax of the kept gates; its norm; its last
/// numbers turned by the block's first position, and the first rounded to `BITS` bits, with a power
/// of two, `2^-LEAST` or more, for `S.SCALE` of them. `turns` has a row a position: the cosines,
/// then the sines. Any other row makes nothing and keeps nothing.
///
/// **Two pools.** The kept rows, `raw`, give old pages back: `first[r]` pages of request `r` have
/// left, `low[t]` is the first position that row `t` reads and `listed[r]` the positions on the
/// pages that are left. The entries' pool keeps every page; a page of it holds `S.PAGE` entries,
/// and `slots_2[t]` is row `t`'s place among positions, `BLOCK` for each entry.
///
/// Both pools count the same positions of the same requests, so a step has one table of lengths and
/// one of starts for both.
///
/// **A row's position is its place by the length of its request**, by the step's tables: a kernel
/// finds the block's rows by `pos`, and goes on only where that ends a block, while the kept rows
/// are named by lengths and the entry's place by its slot. The contract says it at the launch that
/// is given the positions. Where no law gives it of a session's, the engine checks it before that
/// launch.
#[part]
pub fn entry_of_rows<
    F: Format,
    const R: RawRows,
    const S: PagedRows,
    const BLOCK: usize,
    const BEFORE: usize,
    const WINDOW: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const BITS: usize,
    const LEAST: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    raw_pages: Live<PAGES, 1>,
    pages: Live<ENTRY_PAGES, 1>,
    held: Param,
>(
    placed: Launch,
    sums: Launch,
    stores: Launch,
    given: Launches,
    takes: Launches,
    posed: Launches,
    raw: Pool![f32; raw_pages],
    table: Table![i32; REQS of held <= R.MAX_SLOTS, R.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    weight: In![F; S.STAYS + S.PAIRS + S.PAIRS],
    pos: In![i64; n],
    turns: In![f32; S.MAX_LEN, S.PAIRS + S.PAIRS],
    pool: Pool![F; pages],
    slots_2: In![i64; n],
    table_2: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    checks![WINDOW == (1 + BEFORE) * BLOCK];
    requires![at posed: forall |t < ROWS| 0 <= pos[t] && pos[t] < S.MAX_LEN];
    requires![at placed:
        rows_by_request::<n, s>(starts),
        lengths::<{ R.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ R.PAGE }, { R.TABLE_ROW }, { R.MAX_LEN }, { R.MAX_SLOTS }, WINDOW, n, s, raw_pages, held>(
            table, lens, starts, first, low, listed
        ),
        slots_of::<{ S.PAGE * BLOCK }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots_2, table_2, lens, starts
        ),
    ];
    requires![at sums:
        REQS <= held,
        held <= R.MAX_SLOTS,
        forall |x < held * R.TABLE_ROW| 0 <= table[x] && table[x] < raw_pages,
    ];
    requires![at given: forall |t < n| -1 <= slots_2[t]];
    requires![at takes: kv_rows::<{ S.PAGE * BLOCK }, n, pages>(slots_2)];
    reads![at sums:
        raw[R.PAGE_BYTES * table[r * R.TABLE_ROW + p] + size(f32) * ((R.WIDTH + R.WIDTH) * j + b)]
            [r < REQS, i < R.PAGE * R.TABLE_ROW, b < R.WIDTH + R.WIDTH, (p, j) = split(i, R.PAGE)],
    ];
    // What the entry's place loads are the slots of the rows in use, and the plan verifier asks for
    // them by name.
    reads![at given: live_rows(slots_2)];
    items![n];
    let values = port![
        raw[R.PAGE_BYTES * table[r * R.TABLE_ROW + p] + size(f32) * ((R.WIDTH + R.WIDTH) * i + el)]
            [t < n, j < WINDOW, el < R.WIDTH, r < s, p < R.TABLE_ROW, i < R.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && R.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - R.PAGE * (first[r] + p) - i <= 0
            && R.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    let gates = port![
        raw[R.PAGE_BYTES * table[r * R.TABLE_ROW + p] + size(f32) * ((R.WIDTH + R.WIDTH) * i + R.WIDTH + el)]
            [t < n, j < WINDOW, el < R.WIDTH, r < s, p < R.TABLE_ROW, i < R.PAGE]
        pin r (own(t, r)) where j <= last(t, r) - low[t]
            && R.PAGE * (first[r] + p) + i <= low[t] + j && low[t] + j - R.PAGE * (first[r] + p) - i <= 0
            && R.PAGE * p + i < listed[r]
        key(position, low[t] + j)
        members last(t, r) - low[t] + 1
    ];
    // Where slot `slots_2[t]` ends a block, `z` is one more than the number of the entry, which
    // lies in row `i` of page `p`.
    let codes = view![
        pool[S.PAGE_BYTES * p + S.ROW * i + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let scales = view![
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    let floats = view![
        pool[S.PAGE_BYTES * p + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, _ < 1, el < S.PAIRS + S.PAIRS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        pin z (BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z)
        where z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z
    ];
    // The byte that fills an entry's scales up is written too, and is no value. Each value is said
    // as it is shown, as in `query_and_row`. A written view has no pin; its conditions stand first
    // behind `where`, which is where an output's guards have them, so the two views are the same.
    writes![at stores:
        pool[S.PAGE_BYTES * p + S.ROW * i + el]
            [t < n, _ < 1, el < S.STAYS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + el]
            [t < n, _ < 1, el < S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        pool[S.PAGE_BYTES * p + S.ROW * i + S.STAYS + size(F) * el]
            [t < n, _ < 1, el < S.PAIRS + S.PAIRS, z < S.PAGE * pages + 1, p < pages, i < S.PAGE]
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
        pool[S.PAGE_BYTES * p + S.PAGE * S.ROW + S.SCALES * i + S.STAYS / S.SCALE + el]
            [t < n, _ < 1, el < S.SCALES - S.STAYS / S.SCALE, z < S.PAGE * pages + 1, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots_2[t] && BLOCK * z <= slots_2[t] + 1)
        where BLOCK * z <= slots_2[t] + BLOCK && slots_2[t] + 1 <= BLOCK * z
            && z <= S.PAGE * p + i + 1 && S.PAGE * p + i + 1 <= z,
    ];
    let [weight, pos, turns] = ports![flat(weight, n), pos, flat(turns, n)];
    let made: [_; S.STAYS + S.PAIRS + S.PAIRS] = op(
        "coral/block-entry",
        [BLOCK, BEFORE, S.STAYS + S.PAIRS + S.PAIRS, code(F)],
        [values, gates],
    );
    let normed: [_; S.STAYS + S.PAIRS + S.PAIRS] = op(
        "coral/rms-norm",
        [1, S.STAYS + S.PAIRS + S.PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [made, weight],
    );
    let angles: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [S.MAX_LEN, S.PAIRS + S.PAIRS, BLOCK - 1],
        [pos, turns],
    );
    let cos: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles]);
    let sin: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles],
    );
    let stays: [_; S.STAYS] = op(
        "coral/slice",
        [1, S.STAYS + S.PAIRS + S.PAIRS, 0, S.STAYS],
        [normed],
    );
    let made_codes: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays]);
    let made_scales: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays]);
    let ends: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.STAYS + S.PAIRS + S.PAIRS, S.STAYS, S.PAIRS + S.PAIRS],
        [normed],
    );
    let made_floats: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends, cos, sin],
    );
    output![codes] = store[BLOCK](
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes,
    );
    output![scales] = store[BLOCK](
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales,
    );
    output![floats] = store[BLOCK](
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        made_floats,
    );
}

/// What [`listed_rows`](fn@crate::kept::listed_rows) says, of a list of entries: one for a block of
/// `BLOCK` positions, where a row reads all that are closed at its position: `closed[t]` of them,
/// and the list has room for the most that a request can have. The entries' pool keeps every page.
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
