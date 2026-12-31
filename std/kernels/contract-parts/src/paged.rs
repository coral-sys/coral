//! Attention over a paged pool of keys and values, and the store into it.
use coral_plan_contract_builders::{add, mul, num::IntoNum, Buf, Coord, Num, NumFormat};
use coral_kernel_contract_forms::part;

/// The shape of the pool and its heads. `HEADS`, `KV_HEADS`, `HEAD` and `PAGE` are what the binary
/// is built for. The rest follows from them or is the deployment's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct PagedKv {
    /// Query heads.
    pub HEADS: usize,
    /// Key and value heads.
    pub KV_HEADS: usize,
    /// Elements a head.
    pub HEAD: usize,
    /// Positions a page.
    pub PAGE: usize,
    /// Elements of a query row, `HEADS * HEAD`.
    pub Q: usize,
    /// Elements of a key or value row, `KV_HEADS * HEAD`.
    pub KV: usize,
    /// Bytes of a page.
    pub PAGE_BYTES: usize,
    /// The first byte of the keys in a page.
    pub K_AT: usize,
    /// The first byte of the values in a page.
    pub V_AT: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Table entries a request, `MAX_LEN / PAGE`.
    pub TABLE_ROW: usize,
    /// The most requests a table holds.
    pub MAX_SLOTS: usize,
    /// The most pages of the pool: the number of a position fits a signed 32-bit word.
    pub MAX_PAGES: usize,
}

/// The byte of element `el` of page `p` of request `r`, whose elements lie from byte `at` of the
/// page on. Position `i` of a page has the elements from `S.KV * i` on.
#[must_use]
pub fn paged<N: IntoNum>(
    format: NumFormat,
    s: PagedKv,
    table: Buf,
    at: usize,
    r: Coord,
    p: Coord,
    el: N,
) -> Num {
    let page = table.at(add(mul(r, s.TABLE_ROW), p));
    add(
        add(mul(s.PAGE_BYTES, page), at),
        mul(coral_plan_contract_builders::size(format), el),
    )
}

#[part]
/// How a step's rows belong to its requests: the rows of request `r` are
/// `starts[r] .. starts[r + 1]`. Requests past the live ones have none.
pub fn rows_by_request<n: Live<ROWS>, s: Live<REQS>>(starts: In![i32; REQS + 1]) {
    facts![
        starts[0] == 0,
        starts[s] == n,
        starts[REQS] == n,
        forall |r < REQS| 0 <= starts[r] && starts[r] <= starts[r + 1],
        forall |r < s| starts[r + 1] <= n,
    ];
}

#[part]
/// How long the requests are: `lens[r]` positions, `MAX_LEN` at the most, the step's own rows among
/// them.
pub fn lengths<const MAX_LEN: usize, s: Live<REQS>>(
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    facts![
        forall |r < REQS| 0 <= lens[r] && lens[r] <= MAX_LEN,
        forall |r < s| 0 <= lens[r] - starts[r + 1] + starts[r],
    ];
}

#[part]
/// Row `t` of request `r` attends to the positions of its request up to its own.
pub fn attend<
    F: Format,
    const S: PagedKv,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    begun: Launches,
    measured: Launches,
    reader: Launch,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at begun: rows_by_request::<n, s>(starts)];
    requires![at measured: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at reader:
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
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
    // It sees every position up to its own, so its window is 0. Why the mask is `any` says
    // `attention::attend_layer`.
    out = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
        [query, k, v],
    );
}

#[part]
/// [`attend`] **from a request's first row on**: row `t` of request `r` attends to the positions
/// `first_row[r]` up to its own, and what stands in front of them is not read. For a network whose
/// kept rows are not all of its request's own text. So this is no attention over a whole request,
/// and a plan whose values are named cannot take it: its ports leave positions out. A request's new
/// rows are never left out.
///
/// `WINDOWED`: the network looks back over `WINDOW` positions at most, its own among them, as its
/// operator's words name it. Then no first row lies further back than that from the request's
/// length, which the launch asks: the kernel reads from the first row on and knows no window. The
/// other networks look back over all, and their `WINDOW` is 0.
pub fn attend_from<
    F: Format,
    const S: PagedKv,
    const WINDOWED: bool,
    const WINDOW: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    begun: Launches,
    measured: Launches,
    reader: Launch,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first_row: In![i32; REQS],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at begun: rows_by_request::<n, s>(starts)];
    requires![at measured.clone():
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
        forall |r < REQS| 0 <= first_row[r] && first_row[r] <= S.MAX_LEN,
        forall |r < s| first_row[r] <= lens[r] - starts[r + 1] + starts[r],
    ];
    requires![at reader:
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at reader:
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where first_row[r] <= j && j < lens[r],
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where first_row[r] <= j && j < lens[r],
    ];
    items![n];
    let [query] = ports![q];
    if WINDOWED {
        requires![at measured: forall |r < s| lens[r] <= first_row[r] + WINDOW];
        let k = port![
            kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where first_row[r] <= j && j <= last(t, r) && last(t, r) < j + WINDOW members last(t, r) + 1
        ];
        let v = port![
            kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where first_row[r] <= j && j <= last(t, r) && last(t, r) < j + WINDOW members last(t, r) + 1
        ];
        out = op(
            "coral/attention",
            [1, S.HEADS, S.KV_HEADS, S.HEAD, any, WINDOW, 0, code(F)],
            [query, k, v],
        );
    } else {
        let k = port![
            kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where first_row[r] <= j && j <= last(t, r) members last(t, r) + 1
        ];
        let v = port![
            kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where first_row[r] <= j && j <= last(t, r) members last(t, r) + 1
        ];
        out = op(
            "coral/attention",
            [1, S.HEADS, S.KV_HEADS, S.HEAD, any, 0, 0, code(F)],
            [query, k, v],
        );
    }
}

/// [`attend_from`] **by whole pages and over the last `LAST` positions**: a row reads the pages of
/// its request that begin at `first_row[r]` or behind it and from which at most `LAST` positions
/// are left. A first row inside a page leaves out the rest of that page, one too far back the pages
/// in front of the last `LAST` positions, and one at the length leaves nothing: any number up to
/// the length is right, and nothing more is asked of it.
#[part]
pub fn attend_last<
    F: Format,
    const S: PagedKv,
    const LAST: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    begun: Launches,
    measured: Launches,
    listed: Launches,
    reader: Launch,
    out: Out![F; n, S.Q],
    q: In![F; n, S.Q],
    kv: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first_row: In![i32; REQS],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at begun: rows_by_request::<n, s>(starts)];
    requires![at measured: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at listed:
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        forall |r < REQS| 0 <= first_row[r] && first_row[r] <= S.MAX_LEN,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    // `S.PAGE * p` is where the position's page begins. The bound by the row itself follows from
    // that by its page: the plan verifier looks for the one, the kernel reads by the other.
    reads![at reader:
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where first_row[r] <= j && first_row[r] <= S.PAGE * p
                && lens[r] <= S.PAGE * p + LAST && j < lens[r],
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < ROWS, j < S.MAX_LEN, el < S.KV, r < REQS, (p, i) = split(j, S.PAGE)]
            where first_row[r] <= j && first_row[r] <= S.PAGE * p
                && lens[r] <= S.PAGE * p + LAST && j < lens[r],
    ];
    items![n];
    let [query] = ports![q];
    let k = port![
        kv[paged(F, S, table, S.K_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where first_row[r] <= j && first_row[r] <= S.PAGE * p
                && lens[r] <= S.PAGE * p + LAST && j <= last(t, r)
            members last(t, r) + 1
    ];
    let v = port![
        kv[paged(F, S, table, S.V_AT, r, p, S.KV * i + el)][t < n, j < S.MAX_LEN, el < S.KV, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where first_row[r] <= j && first_row[r] <= S.PAGE * p
                && lens[r] <= S.PAGE * p + LAST && j <= last(t, r)
            members last(t, r) + 1
    ];
    // The window that the graph names. A row is given that many members at the most, so it masks
    // none.
    out = op(
        "coral/attention",
        [1, S.HEADS, S.KV_HEADS, S.HEAD, any, LAST, 0, code(F)],
        [query, k, v],
    );
}

#[part]
/// The table and the lengths that a launch makes of a step's own for [`attend_last`], `V.TABLE_ROW`
/// pages a request: `seen[r]` positions are left, and entry `p` lists the page that begins
/// `V.PAGE * p` positions behind the first of them, and that first one begins a page. The ranges of
/// both the contract says itself, where the launches that read them ask for them.
pub fn last_pages<const S: PagedKv, const V: PagedKv, s: Live<REQS>>(
    view: In![i32; REQS, V.TABLE_ROW],
    seen: In![i32; REQS],
    table: In![i32; REQS, S.TABLE_ROW],
    lens: In![i32; REQS],
    first_row: In![i32; REQS],
) {
    facts![
        // Of every request, those past the live ones too: so whoever reads by the lengths and the
        // first rows finds them written, and is not given them.
        forall |r < REQS| seen[r] <= lens[r],
        forall |r < REQS| 0 <= first_row[r] + seen[r],
        forall |r < REQS| 1 <= seen[r] ==> first_row[r] <= lens[r] - seen[r],
        forall |r < REQS| seen[r] + S.PAGE <= V.MAX_LEN ==> lens[r] - first_row[r] < seen[r] + S.PAGE,
        forall |r < REQS, p < V.TABLE_ROW, q < S.TABLE_ROW|
            S.PAGE * p < seen[r]
                && S.PAGE * q <= lens[r] - seen[r] + S.PAGE * p
                && lens[r] - seen[r] + S.PAGE * p < S.PAGE * q + S.PAGE
            ==> lens[r] - seen[r] + S.PAGE * p <= S.PAGE * q
                && table[r * S.TABLE_ROW + q] <= view[r * V.TABLE_ROW + p]
                && view[r * V.TABLE_ROW + p] <= table[r * S.TABLE_ROW + q],
    ];
}

/// What every store of a step's rows asks of their pool rows, whatever the table lists: each is a
/// row of the pool, no two are one, and those past the live ones store nothing.
#[part]
pub fn kv_rows<const PAGE: usize, n: Live<ROWS>, pages: Live<PAGES, 1>>(slots: In![i64; n]) {
    facts![
        forall |t < n| 0 <= slots[t] ==> slots[t] < PAGE * pages,
        distinct |t < n| 0 <= slots[t] ==> slots[t],
        forall |t < ROWS - n| slots[t + n] < 0,
    ];
}

/// What a launch that stores a step's rows asks of their pool rows `slots`, by the tables of the
/// step, of which it is given none: none is a row in use, and `slots[t]` is the row of the pool
/// that row `t`'s position has: two facts of [`slots_of`]. The plan verifier lets a unit store
/// beside rows that a later one reads only by the first of these, asked of the launch that writes.
#[part]
pub fn slots_apart<const PAGE: usize, const TABLE_ROW: usize, n: Live<ROWS>, s: Live<REQS>>(
    slots: In![i64; n],
    table: Facts![i32; REQS, TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        apart(
            |t < n| 0 <= slots[t] ==> slots[t],
            |r < s, p < TABLE_ROW, i < PAGE| PAGE * p + i < lens[r] - starts[r + 1] + starts[r]
                ==> PAGE * table[r * TABLE_ROW + p] + i,
        ),
        forall |t < n, r < s, p < TABLE_ROW, i < PAGE|
            starts[r] <= t && t < starts[r + 1] && last(t, r) <= PAGE * p + i && PAGE * p + i <= last(t, r)
            ==> PAGE * table[r * TABLE_ROW + p] + i <= slots[t] && slots[t] <= PAGE * table[r * TABLE_ROW + p] + i,
    ];
}

/// [`kv_rows`](fn@kv_rows) where the table lists every page of a request: `slots[t]` is the pool
/// row of row `t`'s position, and no row in use is written. `held` are the table's rows. The sizes
/// are the pool's: positions a page, pages a request, the longest request and the most requests.
#[part]
pub fn slots_of<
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
) {
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        kv_rows::<PAGE, n, pages>(slots),
        apart(
            |t < n| 0 <= slots[t] ==> slots[t],
            |r < s, p < TABLE_ROW, i < PAGE| PAGE * p + i < lens[r] - starts[r + 1] + starts[r]
                ==> PAGE * table[r * TABLE_ROW + p] + i,
        ),
        forall |t < n, r < s, p < TABLE_ROW, i < PAGE|
            starts[r] <= t && t < starts[r + 1] && last(t, r) <= PAGE * p + i && PAGE * p + i <= last(t, r)
            ==> PAGE * table[r * TABLE_ROW + p] + i <= slots[t] && slots[t] <= PAGE * table[r * TABLE_ROW + p] + i,
        forall |r < REQS| 0 <= lens[r] && lens[r] <= MAX_LEN,
        forall |r < s| starts[r + 1] <= n,
    ];
}

/// Row `t`'s key and value stored at pool row `slots[t]`; a negative one stores nothing. `held` are
/// the table's rows. No launch is given `table`, `lens` or `starts`: they say which pool row a
/// position has, and that no row in use is written. Of a key that is `JOINED`, the first `TURNED`
/// values of each head were turned and the rest left alone: two nodes, joined head by head.
#[part]
pub fn kv_store<
    F: Format,
    const S: PagedKv,
    const HIDDEN: usize,
    const FUSED: usize,
    const TURNED: usize,
    const JOINED: bool,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    k: In![F; n, S.KV],
    v: In![F; n, S.KV; stride FUSED],
    kv: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at l: slots_of::<
        { S.PAGE },
        { S.TABLE_ROW },
        { S.MAX_LEN },
        { S.MAX_SLOTS },
        n,
        s,
        pages,
        held,
    >(slots, table, lens, starts)];
    let k_cell = view![
        kv[S.PAGE_BYTES * p + S.K_AT + size(F) * (S.KV * i + el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell = view![
        kv[S.PAGE_BYTES * p + S.V_AT + size(F) * (S.KV * i + el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: k_cell, v_cell];
    items![n];
    let [key, value] = ports![k, v];
    if JOINED {
        output![k_cell] = store("coral/concat", [S.KV_HEADS, TURNED, S.HEAD - TURNED], key);
    } else {
        output![k_cell] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key);
    }
    output![v_cell] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value);
}

/// [`kv_store`] where old pages have left the front of the table. Entry `p` of request `r`'s row is
/// its page `first[r] + p`, so a row that is not listed any more may be another request's and is
/// not looked at. `first` is given to no launch: the kernel writes where `slots` says. Lengths and
/// starts count all positions of the request.
#[part]
pub fn kv_store_slid<
    F: Format,
    const S: PagedKv,
    const HIDDEN: usize,
    const FUSED: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    k: In![F; n, S.KV],
    v: In![F; n, S.KV; stride FUSED],
    kv: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        kv_rows::<{ S.PAGE }, n, pages>(slots),
        forall |r < s| 0 <= first[r] && S.PAGE * first[r] <= lens[r] - starts[r + 1] + starts[r],
        apart(
            |t < n| 0 <= slots[t] ==> slots[t],
            |r < s, p < S.TABLE_ROW, i < S.PAGE| S.PAGE * (first[r] + p) + i < lens[r] - starts[r + 1] + starts[r]
                ==> S.PAGE * table[r * S.TABLE_ROW + p] + i,
        ),
        forall |t < n, r < s, p < S.TABLE_ROW, i < S.PAGE|
            starts[r] <= t && t < starts[r + 1] && last(t, r) <= S.PAGE * (first[r] + p) + i
                && S.PAGE * (first[r] + p) + i <= last(t, r)
            ==> S.PAGE * table[r * S.TABLE_ROW + p] + i <= slots[t] && slots[t] <= S.PAGE * table[r * S.TABLE_ROW + p] + i,
        forall |r < REQS| 0 <= lens[r] && lens[r] <= S.MAX_LEN,
        forall |r < s| starts[r + 1] <= n,
    ];
    let k_cell = view![
        kv[S.PAGE_BYTES * p + S.K_AT + size(F) * (S.KV * i + el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell = view![
        kv[S.PAGE_BYTES * p + S.V_AT + size(F) * (S.KV * i + el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: k_cell, v_cell];
    items![n];
    let [key, value] = ports![k, v];
    output![k_cell] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key);
    output![v_cell] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value);
}

/// The strides that vLLM's KV write takes, in elements, for rows of values that stand `FUSED`
/// apart.
#[part]
pub fn write_strides<F: Format, const S: PagedKv, const FUSED: usize>() -> SlotSet {
    SlotSet {
        key_stride: S.KV,
        value_stride: FUSED,
        block_stride: S.PAGE_BYTES / size(F),
        head_stride: S.HEAD,
        dim_stride_k: 0,
        dim_stride_v: 0,
        page_stride: S.KV,
    }
}

/// What a build of vLLM's KV write was compiled for: what must agree with the pool, a block that
/// takes the whole row, and the features that none has.
#[part]
pub fn write_build<const S: PagedKv>() -> BuildSet {
    BuildSet {
        num_heads: S.KV_HEADS,
        head_size: S.HEAD,
        block_size: S.PAGE,
        INTERLEAVED_V_PACK_FACTOR: 0,
        FP8_KV_CACHE: 0,
        TILE_SIZE: S.KV,
        USE_HEAD_MAJOR_LAYOUT: 0,
    }
}

#[part]
/// The strides every build of vLLM's unified attention takes, in elements. `UNUSED` is one the
/// build never uses.
pub fn unified_strides<F: Format, const S: PagedKv, const UNUSED: usize>() -> SlotSet {
    SlotSet {
        block_table_stride: S.TABLE_ROW,
        query_stride_0: S.Q,
        query_stride_1: S.HEAD,
        output_stride_0: S.Q,
        output_stride_1: S.HEAD,
        qq_bias_stride_0: UNUSED,
        rswa_prefix_lens_ptr: NULL,
        stride_k_cache_0: S.PAGE_BYTES / size(F),
        stride_k_cache_1: S.KV,
        stride_k_cache_2: S.HEAD,
        stride_v_cache_0: S.PAGE_BYTES / size(F),
        stride_v_cache_1: S.KV,
        stride_v_cache_2: S.HEAD,
    }
}

#[part]
/// What every build of vLLM's unified attention was compiled for: what must agree with the pool,
/// and the features that none has. What differs from build to build (`IS_3D`, `USE_QQ_BIAS`,
/// `WINDOW_SEGMENTS`, the window) each contract says itself.
pub fn unified_build<
    const S: PagedKv,
    const PICTURES: usize,
    const RANGES: usize,
    const BEHIND: usize,
>() -> BuildSet {
    BuildSet {
        BLOCK_SIZE: S.PAGE,
        HEAD_SIZE: S.HEAD,
        num_query_heads: S.HEADS,
        num_queries_per_kv: S.HEADS / S.KV_HEADS,
        stride_k_cache_3: 1,
        stride_v_cache_3: 1,
        KV_QUANT_MODE: 0,
        MAX_MM_RANGES: RANGES,
        R_SWA_WINDOW: 0,
        USE_CAUSAL: 1,
        MM_PREFIX_CLAMP_SW: BEHIND,
        Q_IS_FP8: 0,
        USE_ALIBI_SLOPES: 0,
        USE_ALIBI_SQRT: 0,
        USE_FP8: 0,
        USE_MM_PREFIX: PICTURES,
        USE_PER_SEQ_CAUSAL: 0,
        USE_R_SWA: 0,
        USE_SINKS: 0,
        USE_SOFTCAP: 0,
        USE_TD: 0,
        USE_TD_QO: 0,
        CHUNK_SIZE: "-1",
        CHUNK_LOOKBACK: "-1",
        FP8_MAX: "448.0",
        FP8_MIN: "-448.0",
    }
}
