//! Latent attention: the cache holds one short vector a token, the latent, and one weight makes
//! every head's key and value of it.
use crate::paged::{lengths, rows_by_request, slots_of};
use coral_plan_contract_builders::{add, mul, num::IntoNum, Buf, Coord, Num, NumFormat};
use coral_kernel_contract_forms::part;

/// The numbers of the heads and of the cache. A cell of the cache is one position: its latent, then
/// the part of its key that depends on the position, which all heads share.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct PagedLatent {
    /// Heads.
    pub HEADS: usize,
    /// Values of a head's query that do not depend on the position.
    pub NOPE: usize,
    /// Those that do, after them.
    pub ROPE: usize,
    /// Values of a latent.
    pub LATENT: usize,
    /// Values of a head's result.
    pub VALUE: usize,
    /// Values from one cell to the next: `LATENT + ROPE`, or more where room is left free behind
    /// them.
    pub CELL: usize,
    /// The scores are multiplied by the square of `GAIN_NUM / GAIN_DEN`.
    pub GAIN_NUM: usize,
    /// The gain's denominator.
    pub GAIN_DEN: usize,
    /// Positions a page.
    pub PAGE: usize,
    /// Bytes of a page.
    pub PAGE_BYTES: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Table entries a request, `MAX_LEN / PAGE`.
    pub TABLE_ROW: usize,
    /// The most requests a table holds.
    pub MAX_SLOTS: usize,
    /// The most pages: the size `PAGES` is captured at.
    pub MAX_PAGES: usize,
}

/// Row `t`'s latent normed, its queries and its key turned by its position, and the latent and the
/// key stored in cell `slots[t]` of one pool. A query head has `NOPE` values that stay and then
/// `ROPE` that turn; values `2 i` and `2 i + 1` of these are a pair, which turns by the row's
/// position times `freq[i]`. `held` are the table's rows. No launch is given `table`, `lens` or
/// `starts`: they say which cell a position has, and that no cell in use is written. The queries
/// are turned in place. The latent and the turned key are in the cache alone, and `kv` is only
/// read, so a plan in which another unit reads either of them out of `kv` does not take this one. A
/// row whose slot is below 0 stores nothing and its queries are turned all the same.
#[part]
pub fn latent_in<
    F: Format,
    const S: PagedLatent,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    q: InOut![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    kv: In![F; n, S.LATENT + S.ROPE],
    w: In![F; S.LATENT],
    freq: In![f32; S.ROPE / PAIR],
    pos: In![i64; n],
    pool: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at l:
        forall |t < n| 0 <= pos[t] && pos[t] < S.MAX_LEN,
        slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts
        ),
    ];
    let c_cell = view![
        pool[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell = view![
        pool[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)]
            [t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: c_cell, k_cell];
    items![n];
    let [query, both, weight, angles, place] = ports![q, kv, flat(w, n), flat(freq, n), pos];
    let first: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both]);
    let normed: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first, weight],
    );
    let cos: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [place, angles],
    );
    let sin: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [place, angles],
    );
    let stays: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query],
    );
    let last: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query],
    );
    let turned: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last, cos, sin],
    );
    q = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays, turned]);
    let behind: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both],
    );
    let key: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind, cos, sin],
    );
    output![c_cell] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed,
    );
    output![k_cell] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key);
}

/// [`latent_in`] with the queries out of another place: they and `kv` are parts of rows that are
/// `ROW` numbers apart, as one product gives them, and are only read; the turned queries go to rows
/// of their own.
#[part]
pub fn latent_in_apart<
    F: Format,
    const S: PagedLatent,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    came: In![F; n, S.HEADS * (S.NOPE + S.ROPE); stride ROW],
    kv: In![F; n, S.LATENT + S.ROPE; stride ROW],
    q: Out![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    w: In![F; S.LATENT],
    freq: In![f32; S.ROPE / PAIR],
    pos: In![i64; n],
    pool: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    requires![at l:
        forall |t < n| 0 <= pos[t] && pos[t] < S.MAX_LEN,
        slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts
        ),
    ];
    let c_cell = view![
        pool[S.PAGE_BYTES * p + size(F) * (S.CELL * i + el)][t < n, _ < 1, el < S.LATENT, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let k_cell = view![
        pool[S.PAGE_BYTES * p + size(F) * (S.CELL * i + S.LATENT + el)]
            [t < n, _ < 1, el < S.ROPE, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: c_cell, k_cell];
    items![n];
    let [query, both, weight, angles, place] = ports![came, kv, flat(w, n), flat(freq, n), pos];
    let first: [_; S.LATENT] = op("coral/slice", [1, S.LATENT + S.ROPE, 0, S.LATENT], [both]);
    let normed: [_; S.LATENT] = op(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        [first, weight],
    );
    let cos: [_; S.ROPE / PAIR] = op(
        "coral/turn-cos",
        [1, S.ROPE / PAIR, code(f32)],
        [place, angles],
    );
    let sin: [_; S.ROPE / PAIR] = op(
        "coral/turn-sin",
        [1, S.ROPE / PAIR, code(f32)],
        [place, angles],
    );
    let stays: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query],
    );
    let last: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query],
    );
    let turned: [_; S.HEADS * S.ROPE] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.ROPE, code(F)],
        [last, cos, sin],
    );
    q = op("coral/concat", [S.HEADS, S.NOPE, S.ROPE], [stays, turned]);
    let behind: [_; S.ROPE] = op(
        "coral/slice",
        [1, S.LATENT + S.ROPE, S.LATENT, S.ROPE],
        [both],
    );
    let key: [_; S.ROPE] = op(
        "coral/rotate-pairs",
        [1, 1, S.ROPE, code(F)],
        [behind, cos, sin],
    );
    output![c_cell] = store(
        "coral/rms-norm",
        [1, S.LATENT, EPS_NUM, EPS_DEN, code(F)],
        normed,
    );
    output![k_cell] = store("coral/rotate-pairs", [1, 1, S.ROPE, code(F)], key);
}

/// The byte of number `el` of a position's cell: the position is row `i` of page `p` of request
/// `r`.
#[must_use]
pub fn cell_byte<N: IntoNum>(
    format: NumFormat,
    s: PagedLatent,
    table: Buf,
    r: Coord,
    p: Coord,
    i: Coord,
    el: N,
) -> Num {
    let page = table.at(add(mul(r, s.TABLE_ROW), p));
    add(
        mul(s.PAGE_BYTES, page),
        mul(
            coral_plan_contract_builders::size(format),
            add(mul(s.CELL, i), el),
        ),
    )
}

/// Latent attention: each row's query over the cached positions of its request, the row's own the
/// last. The rows of request `r` are `starts[r] .. starts[r + 1]`, as in
/// [`crate::paged::rows_by_request`]. `w` is the weight as checkpoints store it: each head's `NOPE`
/// key rows, then its `VALUE` value rows, of `LATENT` each. A query head is its `NOPE` values, then
/// its `ROPE` turned ones. A kernel loads whole pages, so the cells of the last page past the
/// request's length are read too, and must not matter. A captured request that is not live has no
/// row and may have a length of 0. The tester's rule for it is wider than the one of
/// `coral/attention`: a right kernel that stores its steps in 16 bits can miss that one.
#[part]
pub fn attend_latent<
    F: Format,
    const S: PagedLatent,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    begun: Launches,
    measured: Launches,
    readers: Launches,
    q: In![F; n, S.HEADS * (S.NOPE + S.ROPE)],
    w: In![F; S.HEADS * (S.NOPE + S.VALUE) * S.LATENT],
    pool: Pool![F; pages],
    table: Table![i32; REQS of slots <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    out: Out![F; n, S.HEADS * S.VALUE],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    requires![at begun: rows_by_request::<n, s>(starts)];
    requires![at measured: lengths::<{ S.MAX_LEN }, s>(lens, starts)];
    requires![at readers.clone():
        forall |x < slots * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        REQS <= slots,
        slots <= S.MAX_SLOTS,
    ];
    reads![at readers:
        pool[cell_byte(F, S, table, r, p, i, el)][r < REQS, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)] where S.PAGE * p < lens[r],
    ];
    items![n];
    let [query, weight] = ports![q, flat(w, n)];
    let c = port![
        pool[cell_byte(F, S, table, r, p, i, el)][t < n, j < S.MAX_LEN, el < S.LATENT, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let k = port![
        pool[cell_byte(F, S, table, r, p, i, S.LATENT + el)][t < n, j < S.MAX_LEN, el < S.ROPE, r < s, (p, i) = split(j, S.PAGE)]
            pin r (own(t, r)) where j <= last(t, r) members last(t, r) + 1
    ];
    let stays: [_; S.HEADS * S.NOPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, 0, S.NOPE],
        [query],
    );
    let turned: [_; S.HEADS * S.ROPE] = op(
        "coral/slice",
        [S.HEADS, S.NOPE + S.ROPE, S.NOPE, S.ROPE],
        [query],
    );
    out = op(
        "coral/mla-attend-latent",
        [
            1,
            S.HEADS,
            S.NOPE,
            S.ROPE,
            S.LATENT,
            S.VALUE,
            S.GAIN_NUM,
            S.GAIN_DEN,
            code(F),
        ],
        [stays, turned, weight, c, k],
    );
}
