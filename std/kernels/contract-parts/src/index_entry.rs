//! The entry of the index: a short row for each block of positions, by which a long text's entries
//! are chosen.
use crate::entries::RawRows;
use crate::index::IndexRows;
use crate::kept::slid_rows;
use crate::paged::{kv_rows, lengths, rows_by_request, slots_of};
use coral_kernel_contract_forms::part;

/// The index's entry of a block, made and kept in the row that ends it, as
/// [`entry_of_rows`](crate::entries::entry_of_rows) makes an entry of attention: the mean of the
/// values that are kept for the last `WINDOW` positions, weighted by the softmax of the kept gates;
/// its norm; its last numbers turned by the block's first position. **All of it is then rounded**,
/// to `BITS` bits with one power of two, `2^-LEAST` or more, so an entry is two values: the codes
/// and the scale, which is kept in f32. Any other row makes nothing and keeps nothing.
///
/// The two pools, `raw` and `pool`, are two stores, each with a table of its own, that of the
/// entries `table_2`; lengths and starts are the step's, one of each for both. `first`, `low`,
/// `listed` and `slots_2` are as that part has them, and so is the rule that a row's position is
/// its place by the length of its request, by the step's tables: the kernel finds the block's rows
/// by `pos`, the kept rows are named by lengths and the entry's place by its slot. The contract
/// says it at the launch that is given the positions.
#[part]
pub fn index_entry<
    F: Format,
    const R: RawRows,
    const S: IndexRows,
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
    raw: Pool![f32; raw_pages],
    table: Table![i32; REQS of held <= R.MAX_SLOTS, R.TABLE_ROW],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
    first: In![i32; REQS],
    low: In![i32; n],
    listed: In![i32; REQS],
    weight: In![F; S.WIDTH],
    pos: In![i64; n],
    turns: In![f32; S.MAX_LEN, S.PAIRS + S.PAIRS],
    pool: Pool![F; pages],
    slots_2: In![i64; n],
    table_2: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let last = |t, r| lens[r] - starts[r + 1] + t;
    checks![
        S.WIDTH == S.STAYS + S.PAIRS + S.PAIRS,
        R.WIDTH == (1 + BEFORE) * S.WIDTH,
        WINDOW == (1 + BEFORE) * S.BLOCK
    ];
    requires![at sums: forall |t < ROWS| 0 <= pos[t] && pos[t] < S.MAX_LEN];
    requires![at placed:
        rows_by_request::<n, s>(starts),
        lengths::<{ R.MAX_LEN }, s>(lens, starts),
        slid_rows::<{ R.PAGE }, { R.TABLE_ROW }, { R.MAX_LEN }, { R.MAX_SLOTS }, WINDOW, n, s, raw_pages, held>(
            table, lens, starts, first, low, listed
        ),
        slots_of::<{ S.EACH * S.BLOCK }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots_2, table_2, lens, starts
        ),
    ];
    requires![at sums:
        REQS <= held,
        held <= R.MAX_SLOTS,
        forall |x < held * R.TABLE_ROW| 0 <= table[x] && table[x] < raw_pages,
    ];
    requires![at given: forall |t < n| -1 <= slots_2[t]];
    requires![at takes: kv_rows::<{ S.EACH * S.BLOCK }, n, pages>(slots_2)];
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
    // Where slot `slots_2[t]` ends a block, `z` is one more than the number of the entry, which is
    // entry `i` of page `p`.
    let codes = view![
        pool[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    let scales = view![
        pool[S.PAGE_BYTES * p + S.EACH * S.WIDTH + size(f32) * i + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        pin z (S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z)
        where z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z
    ];
    // A written view has no pin; its conditions stand first behind `where`, which is where an
    // output's guards have them, so the two views are the same.
    writes![at stores:
        pool[S.PAGE_BYTES * p + S.WIDTH * i + el]
            [t < n, _ < 1, el < S.WIDTH, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds fp8_e4m3
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
        pool[S.PAGE_BYTES * p + S.EACH * S.WIDTH + size(f32) * i + size(f32) * el]
            [t < n, _ < 1, el < 1, z < S.EACH * pages + 1, p < pages, i < S.EACH] holds f32
        live (0 <= slots_2[t] && S.BLOCK * z <= slots_2[t] + 1)
        where S.BLOCK * z <= slots_2[t] + S.BLOCK && slots_2[t] + 1 <= S.BLOCK * z
            && z <= S.EACH * p + i + 1 && S.EACH * p + i + 1 <= z,
    ];
    let [weight, pos, turns] = ports![flat(weight, n), pos, flat(turns, n)];
    let made: [_; S.WIDTH] = op(
        "coral/block-entry",
        [S.BLOCK, BEFORE, S.WIDTH, code(F)],
        [values, gates],
    );
    let normed: [_; S.WIDTH] = op(
        "coral/rms-norm",
        [1, S.WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [made, weight],
    );
    let angles: [_; S.PAIRS + S.PAIRS] = op(
        "coral/lookup-back",
        [S.MAX_LEN, S.PAIRS + S.PAIRS, S.BLOCK - 1],
        [pos, turns],
    );
    let cos: [_; S.PAIRS] = op("coral/slice", [1, S.PAIRS + S.PAIRS, 0, S.PAIRS], [angles]);
    let sin: [_; S.PAIRS] = op(
        "coral/slice",
        [1, S.PAIRS + S.PAIRS, S.PAIRS, S.PAIRS],
        [angles],
    );
    let stays: [_; S.STAYS] = op("coral/slice", [1, S.WIDTH, 0, S.STAYS], [normed]);
    let ends: [_; S.PAIRS + S.PAIRS] = op(
        "coral/slice",
        [1, S.WIDTH, S.STAYS, S.PAIRS + S.PAIRS],
        [normed],
    );
    let turned: [_; S.PAIRS + S.PAIRS] = op(
        "coral/rotate-pairs",
        [1, 1, S.PAIRS + S.PAIRS, code(F)],
        [ends, cos, sin],
    );
    let whole: [_; S.WIDTH] = op(
        "coral/concat",
        [1, S.STAYS, S.PAIRS + S.PAIRS],
        [stays, turned],
    );
    let made_codes: [_; S.WIDTH] = op("coral/mx-codes", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole]);
    let made_scales: [_; 1] = op("coral/mx-scales", [S.WIDTH, S.WIDTH, BITS, LEAST], [whole]);
    output![codes] = store[S.BLOCK](
        "coral/mx-codes",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_codes,
    );
    output![scales] = store[S.BLOCK](
        "coral/mx-scales",
        [S.WIDTH, S.WIDTH, BITS, LEAST],
        made_scales,
    );
}
