//! **What a count of 0 says of two lists, in the core's words** (`zero_means_same`), and how two
//! facts of an event, one each way, come to say it. A contract states its facts of signed 32-bit
//! words, and a list is read as cells: so the words of a fact are those of the cells, and equal
//! words are equal bytes.
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_signed;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The meaning, in the core's words
/// The linear term that is 0.
// verus-lint: allow(no-new-open-spec): a constant, named
pub open spec fn zero_linear() -> Linear {
    Linear { constant: 0, terms: seq![], stride_terms: seq![] }
}

/// Four times `l`, term by term: the byte offset of the 4-byte word with index `l`.
// verus-lint: allow(no-new-open-spec): a product, named
pub open spec fn four_times(l: Linear) -> Linear {
    Linear {
        constant: 4 * l.constant,
        terms: l.terms.map_values(|t: (int, Var)| (4 * t.0, t.1)),
        stride_terms: seq![],
    }
}

/// The word `w` is the number that cell `c` holds, as a signed 32-bit one.
// verus-lint: allow(no-new-open-spec): five field comparisons, which the lemma on addresses reads
pub open spec fn word_is_cell(w: Word, c: Cell) -> bool {
    &&& w.kind is I32 && w.buffer == c.buffer && w.index.stride_terms.len() == 0
    &&& c.dtype.width == 4 && c.offset.words.len() == 0 && c.offset.linear == four_times(w.index)
}

/// The two views are equal but for their write units, so they read the same numbers.
// verus-lint: allow(no-new-open-spec): six field comparisons
pub open spec fn same_read(v: View, w: View) -> bool {
    v.rank == w.rank && v.bounds == w.bounds && v.guards == w.guards && v.cells == w.cells
        && v.codec == w.codec && v.lane == w.lane
}

/// The two views have the same places, and equal bytes at one of them are one number in both: the
/// same box, guards and format.
// verus-lint: allow(no-new-open-spec): five field comparisons
pub open spec fn same_places(v: View, w: View) -> bool {
    v.rank == w.rank && v.bounds == w.bounds && v.guards == w.guards && v.codec == w.codec && v.lane
        == w.lane
}

/// Each number of view `v` is one signed 32-bit word, `x`.
// verus-lint: allow(no-new-open-spec): one cell and its word
pub open spec fn one_word(v: View, x: Word) -> bool {
    v.cells.len() == 1 && word_is_cell(x, v.cells[0])
}

/// `a` says: at each place of `v`, where `z` is not above 0, `x` is at least `y`.
// verus-lint: allow(no-new-open-spec): the one form of the fact, compared field by field
pub open spec fn says_at_least(a: MemAssert, v: View, x: Word, y: Word, z: Word) -> bool {
    a matches MemAssert::AllHold { rank, bounds, guards, conclusion } && {
        &&& rank == v.rank && bounds == v.bounds && guards == v.guards.push(
            Affine { linear: zero_linear(), words: seq![(-1int, z)] },
        )
        &&& conclusion.linear == zero_linear()
        &&& conclusion.words == seq![(1int, x), (-1int, y)] || conclusion.words == seq![
            (-1int, y),
            (1int, x),
        ]
    }
}

/// **Where the facts `fs` hold and the word `z` is 0, the two views hold the same bytes at each of
/// their places.**
#[verifier::opaque]
pub open spec fn zero_means_same(
    args: Args,
    fs: Seq<MemAssert>,
    z: Word,
    v: View,
    w: View,
) -> bool {
    forall|m: Mem, p: Point|
        #![trigger point_ok(m, args, v, p), point_ok(m, args, w, p)]
        ints_hold(fs, m, args) && word_value(m, args, seq![], z) == Some(0int) && point_ok(
            m,
            args,
            v,
            p,
        ) && point_ok(m, args, w, p) ==> cell_value(m, args, p, v.cells[0]) is Some && cell_value(
            m,
            args,
            p,
            v.cells[0],
        ) == cell_value(m, args, p, w.cells[0])
}

// ---------------------------------------------------------------- From the form of the facts to
// what a 0 says
/// Four times the sum is the sum of the terms four times.
proof fn lemma_four_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
    ensures
        match sum_terms(args, pt, ts, n) {
            Some(x) => sum_terms(args, pt, ts.map_values(|t: (int, Var)| (4 * t.0, t.1)), n)
                == Some(4 * x),
            None => sum_terms(args, pt, ts.map_values(|t: (int, Var)| (4 * t.0, t.1)), n) is None,
        },
    decreases n,
{
    let f = ts.map_values(|t: (int, Var)| (4 * t.0, t.1));
    if n > 0 {
        lemma_four_terms(args, pt, ts, (n - 1) as nat);
        let (a, b) = (ts[n - 1], f[n - 1]);
        assert(b == (4 * a.0, a.1));
        if let Some(x) = var_val(args, pt, a.1) {
            vstd::arithmetic::mul::lemma_mul_is_associative(4, a.0, x);
        }
    }
}

/// A word lies where its cell lies.
pub(crate) proof fn lemma_word_at_cell(m: Mem, args: Args, pt: Point, w: Word, c: Cell)
    requires
        word_is_cell(w, c),
    ensures
        word_addr(args, pt, w) == cell_addr(m, args, pt, c),
{
    lemma_four_terms(args, pt, w.index.terms, w.index.terms.len());
    assert(four_times(w.index).terms.len() == w.index.terms.len());
    assert(sum_words(m, args, pt, c.offset.words, 0) == Some(0int));
    assert(sum_strides(args, pt, w.index.stride_terms, 0) == Some(0int));
    assert(sum_strides(args, pt, c.offset.linear.stride_terms, 0) == Some(0int));
}

/// Four bytes that decode to one signed number are the same four bytes.
proof fn lemma_four_bytes(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == 4,
        b.len() == 4,
        decode_word(WordKind::I32, a) == decode_word(WordKind::I32, b),
    ensures
        a == b,
{
    assert(0 <= le_u32(a) < 4294967296 && 0 <= le_u32(b) < 4294967296);
    assert(le_u32(a) == le_u32(b));
    // Digit by digit: what the lowest two differ by is a multiple of 256, and less than it.
    let first = (b[1] - a[1]) + 256 * (b[2] - a[2]) + 65536 * (b[3] - a[3]);
    assert(a[0] - b[0] == 256 * first);
    assert(first == 0);
    let second = (b[2] - a[2]) + 256 * (b[3] - a[3]);
    assert(a[1] - b[1] == 256 * second);
    assert(second == 0);
    assert(a[2] - b[2] == 256 * (b[3] - a[3]));
    assert(a =~= b);
}

/// A difference of two words, in either order of the two, is the difference of their values.
pub(crate) proof fn lemma_difference(m: Mem, args: Args, pt: Point, a: Affine, x: Word, y: Word)
    requires
        a.linear == zero_linear(),
        a.words == seq![(1int, x), (-1int, y)] || a.words == seq![(-1int, y), (1int, x)],
    ensures
        eval_affine(m, args, pt, a) == match (
            word_value(m, args, pt, x),
            word_value(m, args, pt, y),
        ) {
            (Some(i), Some(j)) => Some(i - j),
            _ => None,
        },
{
    assert(sum_terms(args, pt, zero_linear().terms, 0) == Some(0int));
    assert(sum_strides(args, pt, zero_linear().stride_terms, 0) == Some(0int));
    assert(eval_linear(args, pt, a.linear) == Some(0int));
    let ws = a.words;
    lemma_two_words(m, args, pt, ws);
    if ws == seq![(1int, x), (-1int, y)] {
        assert(ws[0] == (1int, x) && ws[1] == (-1int, y));
    } else {
        assert(ws[0] == (-1int, y) && ws[1] == (1int, x));
    }
    if let (Some(i), Some(j)) = (
        word_value(m, args, pt, ws[0].1),
        word_value(m, args, pt, ws[1].1),
    ) {
        lemma_signed(i);
        lemma_signed(j);
    }
}

/// The sum over two words.
proof fn lemma_two_words(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>)
    requires
        ws.len() == 2,
    ensures
        sum_words(m, args, pt, ws, 2) == match (
            word_value(m, args, pt, ws[0].1),
            word_value(m, args, pt, ws[1].1),
        ) {
            (Some(i), Some(j)) => Some(ws[0].0 * i + ws[1].0 * j),
            _ => None,
        },
{
    assert(sum_words(m, args, pt, ws, 0) == Some(0int));
    assert(sum_words(m, args, pt, ws, 1) == match word_value(m, args, pt, ws[0].1) {
        Some(i) => Some(ws[0].0 * i),
        None => None,
    });
}

/// The cell of a word that is there holds the word's four bytes.
proof fn lemma_cell_of_word(m: Mem, args: Args, p: Point, x: Word, c: Cell)
    requires
        word_is_cell(x, c),
        word_value(m, args, p, x) is Some,
    ensures
        cell_value(m, args, p, c) matches Some(bs) && bs.len() == 4 && word_value(m, args, p, x)
            == Some(decode_word(WordKind::I32, bs)),
{
    lemma_word_at_cell(m, args, p, x, c);
}

/// Two words that are one number lie in cells with the same bytes.
proof fn lemma_equal_cells(m: Mem, args: Args, p: Point, xy: (Word, Word), cs: (Cell, Cell))
    requires
        word_is_cell(xy.0, cs.0),
        word_is_cell(xy.1, cs.1),
        word_value(m, args, p, xy.0) is Some,
        word_value(m, args, p, xy.0) == word_value(m, args, p, xy.1),
    ensures
        cell_value(m, args, p, cs.0) is Some,
        cell_value(m, args, p, cs.0) == cell_value(m, args, p, cs.1),
{
    lemma_cell_of_word(m, args, p, xy.0, cs.0);
    lemma_cell_of_word(m, args, p, xy.1, cs.1);
    lemma_four_bytes(cell_value(m, args, p, cs.0).unwrap(), cell_value(m, args, p, cs.1).unwrap());
}

/// A fact over a box, at a point of the box where its guards hold.
pub(crate) proof fn lemma_fact_at(m: Mem, args: Args, a: MemAssert, p: Point)
    requires
        a is AllHold,
        int_holds(m, args, a),
        in_box(args, p, a->AllHold_rank, a->AllHold_bounds),
        guards_hold(m, args, p, a->AllHold_guards),
    ensures
        eval_affine(m, args, p, a->AllHold_conclusion) matches Some(c) && c >= 0,
{
    reveal(int_holds);
}

/// One fact at one place, where the count is 0: both words are there, and the first is at least the
/// second.
proof fn lemma_at_a_place(
    m: Mem,
    args: Args,
    a: MemAssert,
    v: View,
    xy: (Word, Word),
    z: Word,
    p: Point,
)
    requires
        says_at_least(a, v, xy.0, xy.1, z),
        int_holds(m, args, a),
        z.index.terms.len() == 0,
        z.index.stride_terms.len() == 0,
        word_value(m, args, seq![], z) == Some(0int),
        point_ok(m, args, v, p),
    ensures
        word_value(m, args, p, xy.0) matches Some(i) && word_value(m, args, p, xy.1) matches Some(j)
            && i >= j,
{
    let g = Affine { linear: zero_linear(), words: seq![(-1int, z)] };
    reveal_with_fuel(sum_words, 2);
    assert(sum_terms(args, p, z.index.terms, 0) == sum_terms(args, seq![], z.index.terms, 0));
    assert(word_value(m, args, p, z) == Some(0int));
    assert(sum_terms(args, p, zero_linear().terms, 0) == Some(0int));
    assert(sum_strides(args, p, zero_linear().stride_terms, 0) == Some(0int));
    assert(eval_affine(m, args, p, g) == Some(0int));
    assert(guards_hold(m, args, p, v.guards.push(g)));
    lemma_fact_at(m, args, a, p);
    lemma_difference(m, args, p, a->AllHold_conclusion, xy.0, xy.1);
}

/// **Two facts, one each way, make a 0 say that the views are the same.**
pub proof fn lemma_zero_means_same(
    args: Args,
    fs: Seq<MemAssert>,
    at: (int, int),
    z: Word,
    v: View,
    w: View,
    xy: (Word, Word),
)
    requires
        0 <= at.0 < fs.len(),
        0 <= at.1 < fs.len(),
        same_places(v, w),
        one_word(v, xy.0),
        one_word(w, xy.1),
        z.index.terms.len() == 0,
        z.index.stride_terms.len() == 0,
        says_at_least(fs[at.0], v, xy.0, xy.1, z),
        says_at_least(fs[at.1], v, xy.1, xy.0, z),
    ensures
        zero_means_same(args, fs, z, v, w),
{
    // The lemmas below read these; here they are handed on.
    hide(ints_hold);
    hide(holds);
    hide(point_ok);
    hide(word_value);
    hide(cell_value);
    hide(says_at_least);
    hide(word_is_cell);
    reveal(zero_means_same);
    let (x, y) = xy;
    assert forall|m: Mem, p: Point|
        #![trigger point_ok(m, args, v, p), point_ok(m, args, w, p)]
        ints_hold(fs, m, args) && word_value(m, args, seq![], z) == Some(0int) && point_ok(
            m,
            args,
            v,
            p,
        ) && point_ok(m, args, w, p) implies cell_value(m, args, p, v.cells[0]) is Some
        && cell_value(m, args, p, v.cells[0]) == cell_value(m, args, p, w.cells[0]) by {
        lemma_int_holds(m, args, fs, at.0);
        lemma_int_holds(m, args, fs, at.1);
        lemma_at_a_place(m, args, fs[at.0], v, (x, y), z, p);
        lemma_at_a_place(m, args, fs[at.1], v, (y, x), z, p);
        lemma_equal_cells(m, args, p, xy, (v.cells[0], w.cells[0]));
    }
}

/// Fact `a` as `ints_hold` reads it.
#[verifier::opaque]
pub(crate) open spec fn int_holds(m: Mem, args: Args, a: MemAssert) -> bool {
    holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty())
}

/// Of the facts that hold, each holds.
pub(crate) proof fn lemma_int_holds(m: Mem, args: Args, fs: Seq<MemAssert>, k: int)
    requires
        ints_hold(fs, m, args),
        0 <= k < fs.len(),
    ensures
        int_holds(m, args, fs[k]),
{
    reveal(int_holds);
}

/// Copies that are each the first one's are each other's.
pub proof fn lemma_same_by_first(
    args: Args,
    fs: Seq<MemAssert>,
    z: Word,
    first: View,
    v: View,
    w: View,
)
    requires
        same_places(first, v),
        same_places(first, w),
        zero_means_same(args, fs, z, first, v),
        zero_means_same(args, fs, z, first, w),
    ensures
        zero_means_same(args, fs, z, v, w),
{
    reveal(zero_means_same);
    assert forall|m: Mem, p: Point|
        #![trigger point_ok(m, args, v, p), point_ok(m, args, w, p)]
        ints_hold(fs, m, args) && word_value(m, args, seq![], z) == Some(0int) && point_ok(
            m,
            args,
            v,
            p,
        ) && point_ok(m, args, w, p) implies cell_value(m, args, p, v.cells[0]) is Some
        && cell_value(m, args, p, v.cells[0]) == cell_value(m, args, p, w.cells[0]) by {
        assert(point_ok(m, args, first, p));
    }
}

} // verus!
