//! What stands before and behind an attention whose heads turn by position: the norms of its two
//! short rows, and its result turned back and rounded for the next product.
use coral_kernel_contract_forms::part;

/// Two norms of one row's two halves, each times its weight. The results stand in buffers of their
/// own.
#[part]
pub fn two_norms<
    F: Format,
    const LEFT: usize,
    const RIGHT: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, LEFT + RIGHT],
    left_w: In![F; LEFT],
    right_w: In![F; RIGHT],
    left_y: Out![F; n, LEFT],
    right_y: Out![F; n, RIGHT],
) {
    items![n];
    let [left, right] = pieces![x: LEFT, RIGHT];
    reads![at l: over(left, ROWS), over(right, ROWS)];
    let [left, right, left_w, right_w] = ports![
        over(left, n),
        over(right, n),
        flat(left_w, n),
        flat(right_w, n)
    ];
    left_y = op(
        "coral/rms-norm",
        [1, LEFT, EPS_NUM, EPS_DEN, code(F)],
        [left, left_w],
    );
    right_y = op(
        "coral/rms-norm",
        [1, RIGHT, EPS_NUM, EPS_DEN, code(F)],
        [right, right_w],
    );
}

/// Attention's result, `GROUPS` times `HEADS` heads of `STAYS + PAIRS + PAIRS` numbers, with
/// `EMPTY` numbers behind them that nobody reads: the last `PAIRS + PAIRS` of each head turned back
/// by the row's position, and all of it rounded to codes of `C` with a power of two for each
/// `SCALE` numbers, as [`block_quantize_mx`](crate::quant_mx::block_quantize_mx) says it. `turns`
/// has a row a position: the cosines, then the sines. Every captured row's position is looked up,
/// so one past the live rows has to lie in the table too.
///
/// The codes lie group after group, `ROWS` rows in each; the scales with the rows innermost,
/// `PADDED` of them, of which those past the captured rows are 0.
#[part]
pub fn unturned_rounded<
    F: Format,
    C: Format,
    const GROUPS: usize,
    const HEADS: usize,
    const STAYS: usize,
    const PAIRS: usize,
    const LINE: usize,
    const EMPTY: usize,
    const POSITIONS: usize,
    const SCALE: usize,
    const BITS: usize,
    const LEAST: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, GROUPS * HEADS * (STAYS + PAIRS + PAIRS) + EMPTY],
    pos: In![i64; n],
    turns: In![f32; POSITIONS, PAIRS + PAIRS],
    codes: Out![C; n, GROUPS * LINE],
    scales: Out![f32; GROUPS * (HEADS * (STAYS + PAIRS + PAIRS)) / SCALE, PADDED],
) {
    items![n];
    // The numbers of a row in one group: the groups lie one behind the other, each with all rows.
    checks![LINE == HEADS * (STAYS + PAIRS + PAIRS)];
    writes![at l: codes[g * (ROWS * LINE) + t * LINE + r][t < ROWS, _ < 1, e < GROUPS * LINE, (g, r) = split(e, LINE), (p, _) = split(e, SCALE)]
        scaled scales[size(f32) * (PADDED * p + t)]];
    requires![at l: forall |t < ROWS| 0 <= pos[t] && pos[t] < POSITIONS];
    let [heads, _rest] = pieces![x: GROUPS * HEADS * (STAYS + PAIRS + PAIRS), EMPTY];
    reads![at l: over(heads, ROWS)];
    let [heads, pos, turns] = ports![over(heads, n), pos, flat(turns, n)];
    let angles: [_; PAIRS + PAIRS] =
        op("coral/lookup", [1, POSITIONS, PAIRS + PAIRS], [pos, turns]);
    let cos: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles]);
    let sin: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles]);
    let stays: [_; GROUPS * HEADS * STAYS] = op(
        "coral/slice",
        [GROUPS * HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads],
    );
    let turned: [_; GROUPS * HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [GROUPS * HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads],
    );
    let back: [_; GROUPS * HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [GROUPS * HEADS, PAIRS + PAIRS, code(F)],
        [turned, cos, sin],
    );
    let whole: [_; GROUPS * HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [GROUPS * HEADS, STAYS, PAIRS + PAIRS],
        [stays, back],
    );
    output![codes[g * (ROWS * LINE) + t * LINE + r][t < n, _ < 1, e < GROUPS * LINE, (g, r) = split(e, LINE), (p, _) = split(e, SCALE)]
        scaled scales[size(f32) * (PADDED * p + t)]] = op(
        "coral/quant-mx",
        [GROUPS * HEADS * (STAYS + PAIRS + PAIRS), SCALE, BITS, LEAST],
        [whole],
    );
}
