//! The index of a long text: which of the entries, one for each block of positions, a row's
//! attention reads. An entry of the index is a short row of its own, kept in FP8 with one scale.
use crate::paged::{lengths, rows_by_request};
use coral_kernel_contract_forms::part;

/// The numbers of the index's entries and of their pages. A page has `EACH` entries of `WIDTH`
/// codes, a byte each, and behind all of them a scale in f32 for each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct IndexRows {
    /// Heads of a query.
    pub HEADS: usize,
    /// Numbers of an entry, and of a head's query.
    pub WIDTH: usize,
    /// Those of them that do not turn, at its front.
    pub STAYS: usize,
    /// Pairs of the others, which turn: `WIDTH` is `STAYS` and twice this.
    pub PAIRS: usize,
    /// Positions that an entry stands for.
    pub BLOCK: usize,
    /// Entries a page.
    pub EACH: usize,
    /// Bytes from a page to the next.
    pub PAGE_BYTES: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Table entries a request, `MAX_LEN / (EACH * BLOCK)`.
    pub TABLE_ROW: usize,
    /// The most requests a table holds.
    pub MAX_SLOTS: usize,
}

/// What the small launch at the head of a step says for each row, by [`closed_blocks`].
#[part]
pub fn closed_rows<const S: IndexRows, n: Live<ROWS>, s: Live<REQS>>(
    closed: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    facts![closed_blocks::<{ S.BLOCK }, { S.EACH * S.TABLE_ROW }, n, s>(closed, lens, starts)];
}

/// `closed[t]` blocks of `BLOCK` positions, `MOST` at the most, are closed at the position of row
/// `t`, its own block among them where it ends one. A row past the live ones has 0.
#[part]
pub fn closed_blocks<const BLOCK: usize, const MOST: usize, n: Live<ROWS>, s: Live<REQS>>(
    closed: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |t < ROWS| 0 <= closed[t] && closed[t] <= MOST,
        forall |t < n| 0 <= closed[t],
        forall |t < n, r < s| own(t, r) ==> BLOCK * closed[t] <= lens[r] - starts[r + 1] + t + 1,
        // In the order in which the plan verifier compares it: the length, the start, the count.
        forall |t < n, r < s| own(t, r) ==> 1 < -lens[r] + starts[r + 1] - t + BLOCK * closed[t] + BLOCK,
        forall |t < ROWS - n| closed[t + n] <= 0,
    ];
}

/// What the second small launch says of one part of `PARTS` of a row's entries, those on the pages
/// `PARTS * p + NTH` of the row: `held[t]` of the row's entries lie there ([`part_counted`]), and
/// row `t` of `pages_of` has these pages, `SHARE` of them, in their order. A row past the live ones
/// has 0 entries, and page 0 throughout.
#[part]
pub fn part_rows<
    const S: IndexRows,
    const PARTS: usize,
    const NTH: usize,
    const SHARE: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
>(
    held: In![i32; ROWS],
    pages_of: In![i32; ROWS, SHARE],
    table: In![i32; REQS, S.TABLE_ROW],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |t < ROWS| 0 <= held[t] && held[t] <= S.EACH * SHARE,
        forall |t < ROWS - n| held[t + n] <= 0,
        forall |x < ROWS * SHARE| 0 <= pages_of[x] && pages_of[x] < pages,
        // `q` is the page's place in the row, `PARTS * p + NTH`. It is a coordinate of its own,
        // since the engine compares each word that a plan loads from the block table with its own:
        // the row times the width, and one place.
        forall |t < n, r < s, p < SHARE, q < S.TABLE_ROW| own(t, r) && PARTS * p + NTH <= q && q <= PARTS * p + NTH
            ==> table[r * S.TABLE_ROW + q] <= pages_of[t * SHARE + p]
                && pages_of[t * SHARE + p] <= table[r * S.TABLE_ROW + q],
    ];
}

/// What `held` of [`part_rows`] is, by the row's position: entry `i` of page `p` of the part is
/// entry `S.EACH * (PARTS * p + NTH) + i` of the row, and it is held where the row's position has
/// seen its block's end, and nowhere else.
#[part]
pub fn part_counted<
    const S: IndexRows,
    const PARTS: usize,
    const NTH: usize,
    const SHARE: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    held: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let seen = |t, r| lens[r] - starts[r + 1] + t + 1;
    let end = |p, i| S.BLOCK * (S.EACH * (PARTS * p + NTH) + i) + S.BLOCK;
    facts![
        forall |t < n, r < s, p < SHARE, i < S.EACH| own(t, r) && end(p, i) <= seen(t, r) ==> S.EACH * p + i < held[t],
        forall |t < n, r < s, p < SHARE, i < S.EACH| own(t, r) && seen(t, r) < end(p, i) ==> held[t] <= S.EACH * p + i,
    ];
}

/// The count that a scorer is told, which has to be 1 at the least: `held` by the same positions as
/// [`part_counted`] says it, but where the row has none of the part's entries it is 1. That it is 1
/// or more, the contract says beside it.
#[part]
pub fn part_asked<
    const S: IndexRows,
    const PARTS: usize,
    const NTH: usize,
    const SHARE: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    asked: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let seen = |t, r| lens[r] - starts[r + 1] + t + 1;
    let end = |p, i| S.BLOCK * (S.EACH * (PARTS * p + NTH) + i) + S.BLOCK;
    facts![
        forall |t < n, r < s, p < SHARE, i < S.EACH| own(t, r) && end(p, i) <= seen(t, r) ==> S.EACH * p + i < asked[t],
        forall |t < n, r < s, p < SHARE, i < S.EACH| own(t, r) && seen(t, r) < end(p, i) && 1 <= S.EACH * p + i
            ==> asked[t] <= S.EACH * p + i,
    ];
}

/// The `CHOSEN` best entries of one part of each row's: of those whose block is closed at its
/// position, its own block's among them where it ends one, the ones on every `PARTS`th page from
/// page `NTH` of the row on. The scores are the row's queries, their last numbers turned by its
/// position and each head rounded to `BITS` bits with one power of two, against codes times scale.
/// The heads' weights are in f32, and their rows `ROW` numbers apart.
///
/// `told` has a row of `CHOSEN` numbers of entries IN THE WHOLE ROW, as f32, and behind them the
/// score of each, **the very one that it was chosen by**. Where the part has fewer entries, all of
/// them, and then -1 with the score 0. A number is exact in f32, since a row has `EXACT` entries at
/// the most, 2^24.
///
/// `closed[t]` counts the entries of the whole row, `held[t]` those of the part, and row `t` of
/// `pages_of` has the part's pages, by two launches in front that say what [`closed_rows`] and
/// [`part_rows`] have. The scorer loads whole pages by `pages_of`, and page 0 behind the last page
/// of a row: the entries past the closed ones are read and must not matter, whoever has the page. A
/// cell of `table` that names no page yet holds 0. A row's position is its place by the length of
/// its request: the contract says it at the launch that is given the positions.
///
/// **The numbers come in any order, and of two entries with one score either may be taken.** No
/// range of them is said here: who forms an address from a number bounds it.
#[part]
pub fn choose_of_part<
    F: Format,
    const S: IndexRows,
    const PARTS: usize,
    const NTH: usize,
    const SHARE: usize,
    const CHOSEN: usize,
    const EXACT: usize,
    const BITS: usize,
    const LEAST: usize,
    const ROW: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held_rows: Param,
>(
    counts: Launches,
    turned: Launch,
    scored: Launch,
    q: In![F; n, S.HEADS * S.WIDTH],
    weight: In![f32; n, S.HEADS; stride ROW],
    pos: In![i64; n],
    turns: In![f32; S.MAX_LEN, S.PAIRS + S.PAIRS],
    pool: Pool![F; pages],
    table: Table![i32; REQS of held_rows <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    closed: Scratch![i32; ROWS],
    held: Scratch![i32; ROWS],
    pages_of: Scratch![i32; ROWS, SHARE],
    told: Out![f32; n, CHOSEN + CHOSEN],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let page_at = |r, p| S.PAGE_BYTES * table[r * S.TABLE_ROW + p];
    // An entry's number is told in f32: `EXACT` is the last that it holds.
    checks![
        S.WIDTH == S.STAYS + S.PAIRS + S.PAIRS,
        S.MAX_LEN == S.BLOCK * S.EACH * S.TABLE_ROW,
        S.TABLE_ROW == PARTS * SHARE,
        NTH < PARTS,
        S.EACH * S.TABLE_ROW <= EXACT
    ];
    requires![at counts:
        REQS <= held_rows,
        held_rows <= S.MAX_SLOTS,
        forall |x < held_rows * S.TABLE_ROW| 0 <= table[x] && table[x] < pages,
        rows_by_request::<n, s>(starts),
        lengths::<{ S.MAX_LEN }, s>(lens, starts),
    ];
    requires![at turned: forall |t < ROWS| 0 <= pos[t] && pos[t] < S.MAX_LEN];
    // Whole pages, by the numbers that the scorer is given, and page 0.
    reads![at scored:
        pool[S.PAGE_BYTES * pages_of[t * SHARE + p] + size(F) * b]
            [t < ROWS, p < SHARE, b < S.EACH * (S.WIDTH + size(f32)) / size(F)],
        pool[size(F) * b][_ < 1, _ < 1, b < S.EACH * (S.WIDTH + size(f32)) / size(F)],
    ];
    items![n];
    let [q, weight, pos] = ports![q, weight, pos];
    let [turns] = ports![flat(turns, n)];
    let codes = port![
        pool[page_at(r, p) + S.WIDTH * i + el][t < n, j < S.EACH * S.TABLE_ROW, el < S.WIDTH, r < s, (p, i) = split(j, S.EACH)] holds fp8_e4m3
        pin r (own(t, r)) where j < closed[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed[t]
    ];
    let scales = port![
        pool[page_at(r, p) + S.EACH * S.WIDTH + size(f32) * i + size(f32) * el]
            [t < n, j < S.EACH * S.TABLE_ROW, el < 1, r < s, (p, i) = split(j, S.EACH)] holds f32
        pin r (own(t, r)) where j < closed[t]
        key(position, S.BLOCK * j + S.BLOCK - 1) members closed[t]
    ];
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
    let stays: [_; S.HEADS * S.STAYS] = op("coral/slice", [S.HEADS, S.WIDTH, 0, S.STAYS], [q]);
    let ends: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/slice",
        [S.HEADS, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [q],
    );
    let turned: [_; S.HEADS * (S.PAIRS + S.PAIRS)] = op(
        "coral/rotate-pairs",
        [1, S.HEADS, S.PAIRS + S.PAIRS, code(F)],
        [ends, cos, sin],
    );
    let whole: [_; S.HEADS * S.WIDTH] = op(
        "coral/concat",
        [S.HEADS, S.STAYS, S.PAIRS + S.PAIRS],
        [stays, turned],
    );
    let query: [_; S.HEADS * S.WIDTH] = op(
        "coral/quant-mx",
        [S.HEADS * S.WIDTH, S.WIDTH, BITS, LEAST],
        [whole],
    );
    told = op(
        "coral/block-choice-part",
        [
            S.HEADS, S.WIDTH, S.BLOCK, CHOSEN, S.WIDTH, S.EACH, PARTS, NTH,
        ],
        [query, weight, codes, scales],
    );
}

/// What the small launch at the head of a step says for attention over chosen entries: `closed[t]`
/// blocks of `BLOCK` positions are closed at row `t`'s position, all of which the read shows, and
/// `counts[t]` places of the `CHOSEN` of a choice name one: as many as are closed, and no more than
/// there are places. Attention and its plan take `counts`, for the plan is made once a step and no
/// choice is.
///
/// **A place from `counts[t]` on is not looked at**, whatever number stands there: the operator has
/// to say the same.
///
/// That no count is below 0 or above what it can be the contract says beside this, since other
/// launches of it ask for that alone.
#[part]
pub fn counted_blocks<const BLOCK: usize, const CHOSEN: usize, n: Live<ROWS>, s: Live<REQS>>(
    closed: In![i32; ROWS],
    counts: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let seen = |t, r| lens[r] - starts[r + 1] + t + 1;
    facts![
        forall |t < n| 0 <= closed[t],
        forall |t < n, r < s| own(t, r) ==> BLOCK * closed[t] <= lens[r] - starts[r + 1] + t + 1,
        // In the order in which the plan verifier compares it: the length, the start, the count.
        forall |t < n, r < s| own(t, r) ==> 1 < -lens[r] + starts[r + 1] - t + BLOCK * closed[t] + BLOCK,
        forall |t < ROWS - n| closed[t + n] <= 0,
        // By the length and not by `closed`: no launch behind these is given both counts.
        forall |t < ROWS - n| counts[t + n] <= 0,
        forall |t < n, r < s| own(t, r) ==> BLOCK * counts[t] <= seen(t, r),
        forall |t < n, r < s| own(t, r) && seen(t, r) < BLOCK * CHOSEN ==> seen(t, r) < BLOCK * counts[t] + BLOCK,
        forall |t < n, r < s| own(t, r) && BLOCK * CHOSEN <= seen(t, r) ==> CHOSEN <= counts[t],
    ];
}

/// What the launch behind the choice says of its list, **whatever the numbers in `choice` are**:
/// each place names a row of the pool or none, and number `EACH * p + i` of row `t`, where that is
/// one of its `closed[t]` blocks, is entry `i` of page `p` of the row's own request. A number of
/// any other block names none. `EACH` entries lie on a page.
#[part]
pub fn chosen_rows<
    const EACH: usize,
    const TABLE_ROW: usize,
    const CHOSEN: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<ENTRY_PAGES, 1>,
>(
    list: In![i32; ROWS, CHOSEN],
    choice: In![i32; n, CHOSEN],
    closed: In![i32; ROWS],
    table: In![i32; REQS, TABLE_ROW],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |x < ROWS * CHOSEN| -1 <= list[x] && list[x] < EACH * pages,
        forall |t < n, c < CHOSEN| choice[t * CHOSEN + c] <= -1 ==> list[t * CHOSEN + c] <= -1,
        forall |t < n, c < CHOSEN| closed[t] <= choice[t * CHOSEN + c] ==> list[t * CHOSEN + c] <= -1,
        forall |t < n, c < CHOSEN, r < s, p < TABLE_ROW, i < EACH|
            own(t, r) && EACH * p + i <= choice[t * CHOSEN + c] && choice[t * CHOSEN + c] <= EACH * p + i
                && EACH * p + i < closed[t]
            ==> EACH * table[r * TABLE_ROW + p] + i <= list[t * CHOSEN + c]
                && list[t * CHOSEN + c] <= EACH * table[r * TABLE_ROW + p] + i,
        forall |t < ROWS - n, c < CHOSEN| list[(t + n) * CHOSEN + c] <= -1,
    ];
}
