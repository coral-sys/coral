//! **A fact of a contract as data** (`Said`): over which points, under which guards, and which
//! sum is then not negative. `asks` looks for one among the facts that a contract asks of its
//! launch. A sum has up to five words. Two may stand in either order, more are asked in
//! the one in which the kernels' contracts write them; what stands beside them may come in any
//! order (`Flat`).
use super::super::bytes::named::Lies;
use super::super::pool::flat::{flat, Flat};
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::word_number;
use crate::compose::formats::{bytes, has_words};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::ArrayIn,
    stored::integer_in,
    words::{lemma_word_is_element, word_in},
};
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire, WordWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One word, and a sum
/// Whole number `n` of an array in memory; none where a byte of it, or the array, is missing.
pub(crate) open spec fn word(a: ArrayIn, m: Mem, args: Args, n: int) -> Option<int> {
    if args.base.contains_key(a.buffer) && integer_in(m, a.begins(args), a.element, n) is Int {
        Some(integer_in(m, a.begins(args), a.element, n)->Int_0)
    } else {
        None
    }
}

/// So many times one number of a table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Times {
    /// How often.
    pub times: i64,
    /// The table.
    pub at: Lies,
    /// Which of its numbers.
    pub index: Flat,
}

impl Times {
    /// What it adds at a point.
    pub(crate) open spec fn at(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        match self.index.at(args, pt) {
            Some(n) => match word(self.at.array(), m, args, n) {
                Some(x) => Some(self.times * x),
                None => None,
            },
            None => None,
        }
    }
}

/// A sum without words, and up to five words.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sum {
    /// All but the words.
    pub flat: Flat,
    /// The first word.
    pub a: Option<Times>,
    /// The second.
    pub b: Option<Times>,
    /// The third.
    pub c: Option<Times>,
    /// The fourth.
    pub d: Option<Times>,
    /// The fifth.
    pub e: Option<Times>,
}

/// Two numbers together, where both are there.
pub(crate) open spec fn both(x: Option<int>, y: Option<int>) -> Option<int> {
    match (x, y) {
        (Some(x), Some(y)) => Some(x + y),
        _ => None,
    }
}

/// What a word adds; one that is not asked for adds nothing.
pub(crate) open spec fn adds(t: Option<Times>, m: Mem, args: Args, pt: Point) -> Option<int> {
    match t {
        Some(t) => t.at(m, args, pt),
        None => Some(0),
    }
}

impl Sum {
    /// The sum at a point.
    pub(crate) open spec fn at(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        both(
            both(
                both(
                    both(
                        both(self.flat.at(args, pt), adds(self.a, m, args, pt)),
                        adds(self.b, m, args, pt),
                    ),
                    adds(self.c, m, args, pt),
                ),
                adds(self.d, m, args, pt),
            ),
            adds(self.e, m, args, pt),
        )
    }
}

/// The sum of the numbers that its parts are, where each is one and it has no
/// fifth word.
pub(crate) proof fn lemma_sum_of(s: Sum, m: Mem, args: Args, pt: Point)
    requires
        s.flat.at(args, pt) is Some && s.e is None,
        adds(s.a, m, args, pt) is Some && adds(s.b, m, args, pt) is Some,
        adds(s.c, m, args, pt) is Some && adds(s.d, m, args, pt) is Some,
    ensures
        s.at(m, args, pt) == Some(
            s.flat.at(args, pt)->0 + adds(s.a, m, args, pt)->0 + adds(s.b, m, args, pt)->0 + adds(
                s.c,
                m,
                args,
                pt,
            )->0 + adds(s.d, m, args, pt)->0,
        ),
{
}

/// The two are one.
fn same_flat(x: &Flat, y: &Flat) -> (r: bool)
    ensures
        r ==> *x == *y,
{
    let param = match (x.param, y.param) {
        (Some(p), Some(q)) => p == q,
        (None, None) => true,
        _ => false,
    };
    x.constant == y.constant && x.d0 == y.d0 && x.d1 == y.d1 && x.d2 == y.d2 && x.d3 == y.d3 && x.d4
        == y.d4 && x.times == y.times && param
}

/// The contract's word is the number of the array: the same bytes, the same integer.
proof fn lemma_word(
    at: Lies,
    kind: coral_plan_schema::data::WordKindWire,
    c: int,
    n: int,
    m: Mem,
    args: Args,
)
    requires
        word_in(at.element) == Some(read_word_kind(kind)),
        c * width(at.element) == at.first,
    ensures
        word_number(m, args, at.buffer, kind, c + n) == word(at.array(), m, args, n),
{
    let (e, a, k) = (at.element, at.array(), read_word_kind(kind));
    let (base, wide) = (args.base[a.buffer], width(e) as int);
    assert(word_width(k) == wide) by {
        if e is I64 {
            assert(k == WordKind::I64);
        } else if e is U32 {
            assert(k == WordKind::U32);
        } else if e is U8 {
            assert(k == WordKind::U8);
        } else {
            assert(k == WordKind::I32);
        }
    }
    lemma_mul_is_distributive_add(wide, c, n);
    lemma_mul_is_commutative(wide, c);
    lemma_mul_is_commutative(wide, n);
    assert(word_width(k) * (c + n) == a.start + n * width(e));
    assert(addr_plus(base, word_width(k) * (c + n)) == addr_plus(a.begins(args), n * width(e)));
    if let Some(bs) = read_bytes(m, addr_plus(a.begins(args), n * width(e)), width(e)) {
        lemma_word_is_element(
            crate::meaning::border::ByteReading {
                codecs: arbitrary(),
                codec: arbitrary(),
                kernels: arbitrary(),
            },
            e,
            k,
            bs,
        );
    }
}

/// A word of a contract is so many times that number of the table, at points of `rank`
/// coordinates.
#[verifier::opaque]
spec fn says_word(x: (i64, WordWire), rank: u64, t: Times) -> bool {
    x.0 == t.times && forall|m: Mem, args: Args, pt: Point|
        pt.len() == rank ==> (#[trigger] word_value(m, args, pt, read_word(x.1))) == match (
        t.index.at(args, pt)) {
            Some(n) => word(t.at.array(), m, args, n),
            None => None,
        }
}

/// The sum of a contract is this one, at points of `rank` coordinates.
#[verifier::opaque]
pub(crate) open spec fn says_sum(x: AffineWire, rank: u64, s: Sum) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == rank ==> #[trigger] eval_affine(m, args, pt, read_affine(x)) == s.at(
            m,
            args,
            pt,
        )
}

/// The words of a sum are the ones asked for; two of them in either order.
spec fn says_words(ws: Seq<(i64, WordWire)>, rank: u64, s: Sum) -> bool {
    if let Some(e) = s.e {
        ws.len() == 5 && (s.a matches Some(a) && says_word(ws[0], rank, a)) && (s.b matches Some(b)
            && says_word(ws[1], rank, b)) && (s.c matches Some(c) && says_word(ws[2], rank, c)) && (
        s.d matches Some(d) && says_word(ws[3], rank, d)) && says_word(ws[4], rank, e)
    } else {
        match (s.a, s.b, s.c, s.d) {
            (None, None, None, None) => ws.len() == 0,
            (Some(a), None, None, None) => ws.len() == 1 && says_word(ws[0], rank, a),
            (Some(a), Some(b), None, None) => ws.len() == 2 && (says_word(ws[0], rank, a)
                && says_word(ws[1], rank, b) || says_word(ws[0], rank, b) && says_word(
                ws[1],
                rank,
                a,
            )),
            (Some(a), Some(b), Some(c), None) => ws.len() == 3 && says_word(ws[0], rank, a)
                && says_word(ws[1], rank, b) && says_word(ws[2], rank, c),
            (Some(a), Some(b), Some(c), Some(d)) => ws.len() == 4 && says_word(ws[0], rank, a)
                && says_word(ws[1], rank, b) && says_word(ws[2], rank, c) && says_word(
                ws[3],
                rank,
                d,
            ),
            _ => false,
        }
    }
}

/// What word `k` of a sum of the core adds.
#[verifier::opaque]
spec fn word_adds(m: Mem, args: Args, pt: Point, a: Affine, k: int) -> Option<int> {
    if k < a.words.len() {
        match word_value(m, args, pt, a.words[k].1) {
            Some(x) => Some(a.words[k].0 * x),
            None => None,
        }
    } else {
        Some(0)
    }
}

/// The sum of the first `n` words, or of all where there are fewer.
#[verifier::opaque]
spec fn summed(m: Mem, args: Args, pt: Point, a: Affine, n: nat) -> Option<int> {
    sum_words(
        m,
        args,
        pt,
        a.words,
        if n < a.words.len() {
            n
        } else {
            a.words.len()
        },
    )
}

/// One word more.
proof fn lemma_one_more(m: Mem, args: Args, pt: Point, a: Affine, n: nat)
    ensures
        summed(m, args, pt, a, n + 1) == both(
            summed(m, args, pt, a, n),
            word_adds(m, args, pt, a, n as int),
        ),
{
    reveal(summed);
    reveal(word_adds);
    if n < a.words.len() {
        reveal_with_fuel(sum_words, 2);
    }
}

/// A sum of the core with up to five words, word by word.
proof fn lemma_five_words(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() <= 5,
    ensures
        eval_affine(m, args, pt, a) == both(
            both(
                both(
                    both(
                        both(eval_linear(args, pt, a.linear), word_adds(m, args, pt, a, 0)),
                        word_adds(m, args, pt, a, 1),
                    ),
                    word_adds(m, args, pt, a, 2),
                ),
                word_adds(m, args, pt, a, 3),
            ),
            word_adds(m, args, pt, a, 4),
        ),
{
    lemma_one_more(m, args, pt, a, 0);
    lemma_one_more(m, args, pt, a, 1);
    lemma_one_more(m, args, pt, a, 2);
    lemma_one_more(m, args, pt, a, 3);
    lemma_one_more(m, args, pt, a, 4);
    assert(summed(m, args, pt, a, 0) == Some(0int) && summed(m, args, pt, a, 5) == sum_words(
        m,
        args,
        pt,
        a.words,
        a.words.len(),
    )) by {
        reveal(summed);
    }
}

/// A word that is the one asked for adds the same.
proof fn lemma_same_word(x: AffineWire, k: int, rank: u64, t: Times, m: Mem, args: Args, pt: Point)
    requires
        0 <= k < x.words@.len() && says_word(x.words@[k], rank, t) && pt.len() == rank,
    ensures
        word_adds(m, args, pt, read_affine(x), k) == t.at(m, args, pt),
{
    reveal(says_word);
    reveal(word_adds);
    let a = read_affine(x);
    assert(a.words[k] == (x.words@[k].0 as int, read_word(x.words@[k].1)));
}

/// The sum at one point.
proof fn lemma_sum_at(x: AffineWire, rank: u64, s: Sum, m: Mem, args: Args, pt: Point)
    requires
        says_words(x.words@, rank, s) && pt.len() == rank,
        eval_linear(args, pt, read_linear(x.linear)) == s.flat.at(args, pt),
    ensures
        eval_affine(m, args, pt, read_affine(x)) == s.at(m, args, pt),
{
    let all = read_affine(x);
    assert(all.words.len() == x.words@.len() && all.linear == read_linear(x.linear));
    lemma_five_words(m, args, pt, all);
    assert(forall|k: int|
        all.words.len() <= k ==> #[trigger] word_adds(m, args, pt, all, k) == Some(0int)) by {
        reveal(word_adds);
    }
    if let Some(e) = s.e {
        lemma_same_word(x, 0, rank, s.a->0, m, args, pt);
        lemma_same_word(x, 1, rank, s.b->0, m, args, pt);
        lemma_same_word(x, 2, rank, s.c->0, m, args, pt);
        lemma_same_word(x, 3, rank, s.d->0, m, args, pt);
        lemma_same_word(x, 4, rank, e, m, args, pt);
        return;
    }
    match (s.a, s.b, s.c, s.d) {
        (Some(a), None, None, None) => {
            lemma_same_word(x, 0, rank, a, m, args, pt);
        },
        (Some(a), Some(b), None, None) => {
            if says_word(x.words@[0], rank, a) && says_word(x.words@[1], rank, b) {
                lemma_same_word(x, 0, rank, a, m, args, pt);
                lemma_same_word(x, 1, rank, b, m, args, pt);
            } else {
                lemma_same_word(x, 0, rank, b, m, args, pt);
                lemma_same_word(x, 1, rank, a, m, args, pt);
            }
        },
        (Some(a), Some(b), Some(c), None) => {
            lemma_same_word(x, 0, rank, a, m, args, pt);
            lemma_same_word(x, 1, rank, b, m, args, pt);
            lemma_same_word(x, 2, rank, c, m, args, pt);
        },
        (Some(a), Some(b), Some(c), Some(d)) => {
            lemma_same_word(x, 0, rank, a, m, args, pt);
            lemma_same_word(x, 1, rank, b, m, args, pt);
            lemma_same_word(x, 2, rank, c, m, args, pt);
            lemma_same_word(x, 3, rank, d, m, args, pt);
        },
        _ => {},
    }
}

proof fn lemma_says_sum(x: AffineWire, rank: u64, s: Sum)
    requires
        says_words(x.words@, rank, s),
        forall|args: Args, pt: Point|
            pt.len() == rank ==> #[trigger] eval_linear(args, pt, read_linear(x.linear))
                == s.flat.at(args, pt),
    ensures
        says_sum(x, rank, s),
{
    assert forall|m: Mem, args: Args, pt: Point| pt.len() == rank implies #[trigger] eval_affine(
        m,
        args,
        pt,
        read_affine(x),
    ) == s.at(m, args, pt) by {
        assert(eval_linear(args, pt, read_linear(x.linear)) == s.flat.at(args, pt));
        lemma_sum_at(x, rank, s, m, args, pt);
    }
    reveal(says_sum);
}

/// Whether a word of a contract is the one asked for, so many times.
fn is_word(x: &(i64, WordWire), rank: u64, t: &Times) -> (r: bool)
    requires
        rank <= 5,
    ensures
        r ==> says_word(*x, rank, *t),
{
    let w = &x.1;
    let Some(f) = flat(&w.index, rank) else {
        return false;
    };
    if x.0 != t.times || w.buffer.0 != t.at.buffer.0 || !has_words(t.at.element, w.kind) {
        return false;
    }
    // The array may begin behind the buffer's first byte.

    let Some(first) = f.constant.checked_sub(t.index.constant) else {
        return false;
    };
    let Some(byte) = first.checked_mul(bytes(t.at.element) as i64) else {
        return false;
    };
    let own = Flat { constant: t.index.constant, ..f };
    if byte != t.at.first || !same_flat(&own, &t.index) {
        return false;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point| pt.len() == rank implies (
        #[trigger] word_value(m, args, pt, read_word(x.1))) == match (t.index.at(args, pt)) {
            Some(n) => word(t.at.array(), m, args, n),
            None => None,
        } by {
            assert(eval_linear(args, pt, read_linear(w.index)) == f.at(args, pt));
            assert(f.terms(args, pt) == t.index.terms(args, pt));
            if let Some(n) = t.index.at(args, pt) {
                assert(f.at(args, pt) == Some(first + n));
                lemma_word(t.at, w.kind, first as int, n, m, args);
                assert(word_value(m, args, pt, read_word(x.1)) == word_number(
                    m,
                    args,
                    w.buffer,
                    w.kind,
                    first + n,
                ));
            }
        }
        reveal(says_word);
    }
    true
}

/// Whether a sum of a contract is the one asked for, over points of `rank` coordinates.
pub(crate) fn is_sum(x: &AffineWire, rank: u64, s: &Sum) -> (r: bool)
    requires
        rank <= 5,
    ensures
        r ==> says_sum(*x, rank, *s),
{
    let Some(f) = flat(&x.linear, rank) else {
        return false;
    };
    let n = x.words.len();
    let words = if let Some(e) = &s.e {
        let (Some(a), Some(b), Some(c), Some(d)) = (&s.a, &s.b, &s.c, &s.d) else {
            return false;
        };
        n == 5 && is_word(&x.words[0], rank, a) && is_word(&x.words[1], rank, b) && is_word(
            &x.words[2],
            rank,
            c,
        ) && is_word(&x.words[3], rank, d) && is_word(&x.words[4], rank, e)
    } else {
        match (&s.a, &s.b, &s.c, &s.d) {
            (None, None, None, None) => n == 0,
            (Some(a), None, None, None) => n == 1 && is_word(&x.words[0], rank, a),
            // The order of two words says nothing.
            (Some(a), Some(b), None, None) => n == 2 && (is_word(&x.words[0], rank, a) && is_word(
                &x.words[1],
                rank,
                b,
            ) || is_word(&x.words[0], rank, b) && is_word(&x.words[1], rank, a)),
            (Some(a), Some(b), Some(c), None) => n == 3 && is_word(&x.words[0], rank, a) && is_word(
                &x.words[1],
                rank,
                b,
            ) && is_word(&x.words[2], rank, c),
            (Some(a), Some(b), Some(c), Some(d)) => n == 4 && is_word(&x.words[0], rank, a)
                && is_word(&x.words[1], rank, b) && is_word(&x.words[2], rank, c) && is_word(
                &x.words[3],
                rank,
                d,
            ),
            _ => false,
        }
    };
    if !words || !same_flat(&f, &s.flat) {
        return false;
    }
    proof {
        lemma_says_sum(*x, rank, *s);
    }
    true
}

// ---------------------------------------------------------------- A family of points
/// What a fact speaks of: the points below the bounds, where each guard is not negative, and a sum.
#[derive(Debug)]
pub(crate) struct Said {
    /// The bound of each coordinate.
    pub tops: Vec<Flat>,
    /// The guards.
    pub guards: Vec<Sum>,
    /// The sum.
    pub value: Sum,
}

impl Said {
    /// The point lies below the bounds.
    pub(crate) open spec fn inside(self, args: Args, pt: Point) -> bool {
        &&& pt.len() == self.tops@.len()
        &&& forall|k: int|
            0 <= k < pt.len() ==> (#[trigger] self.tops@[k].at(args, pt) matches Some(top) && 0
                <= pt[k] < top)
    }

    /// Each guard has a value there.
    pub(crate) open spec fn defined(self, m: Mem, args: Args, pt: Point) -> bool {
        forall|g: int|
            0 <= g < self.guards@.len() ==> (#[trigger] self.guards@[g]).at(m, args, pt) is Some
    }

    /// And none is negative.
    pub(crate) open spec fn guarded(self, m: Mem, args: Args, pt: Point) -> bool {
        forall|g: int|
            0 <= g < self.guards@.len() ==> ((#[trigger] self.guards@[g]).at(
                m,
                args,
                pt,
            ) matches Some(x) && 0 <= x)
    }

    /// **The fact**: the sum is not negative at each such point.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, m: Mem, args: Args) -> bool {
        forall|pt: Point| #[trigger]
            self.inside(args, pt) ==> self.defined(m, args, pt) && (self.guarded(m, args, pt) ==> (
            self.value.at(m, args, pt) matches Some(x) && 0 <= x))
    }

    /// The sum has a value at each such point.
    pub(crate) open spec fn has_values(self, m: Mem, args: Args) -> bool {
        forall|pt: Point| #[trigger]
            self.inside(args, pt) ==> self.defined(m, args, pt) && (self.guarded(m, args, pt)
                ==> self.value.at(m, args, pt) is Some)
    }

    /// One point of it.
    pub(crate) proof fn lemma_at(self, m: Mem, args: Args, pt: Point)
        requires
            self.holds(m, args) && self.inside(args, pt),
        ensures
            self.defined(m, args, pt),
            self.guarded(m, args, pt) ==> (self.value.at(m, args, pt) matches Some(x) && 0 <= x),
    {
        reveal(Said::holds);
    }
}

/// **No value of the one family is a value of the other.**
#[verifier::opaque]
pub(crate) open spec fn apart(x: Said, y: Said, m: Mem, args: Args) -> bool {
    &&& x.has_values(m, args) && y.has_values(m, args)
    &&& forall|p: Point, q: Point| #[trigger]
        x.inside(args, p) && #[trigger] y.inside(args, q) && x.guarded(m, args, p) && y.guarded(
            m,
            args,
            q,
        ) ==> x.value.at(m, args, p) != y.value.at(m, args, q)
}

/// The box, the guards and the sum of a contract are the family's.
#[verifier::opaque]
spec fn is_family(x: (nat, Seq<Linear>, Seq<Affine>, Affine), s: Said) -> bool {
    &&& forall|args: Args, pt: Point| #[trigger] in_box(args, pt, x.0, x.1) == s.inside(args, pt)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == x.0 ==> #[trigger] guards_defined(m, args, pt, x.2) == s.defined(m, args, pt)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == x.0 ==> #[trigger] guards_hold(m, args, pt, x.2) == s.guarded(m, args, pt)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == x.0 ==> #[trigger] eval_affine(m, args, pt, x.3) == s.value.at(m, args, pt)
}

/// Whether the bounds are those.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn same_tops(bounds: &Vec<LinearWire>, rank: u64, tops: &Vec<Flat>) -> (r: bool)
    requires
        rank <= 5,
    ensures
        r ==> bounds@.len() == rank && tops@.len() == rank && forall|k: int, args: Args, pt: Point|
            0 <= k < rank && pt.len() == rank ==> #[trigger] eval_linear(
                args,
                pt,
                read_linears(bounds@)[k],
            ) == tops@[k].at(args, pt),
{
    if bounds.len() as u64 != rank || tops.len() as u64 != rank {
        return false;
    }
    let mut k = 0;
    while k < bounds.len()
        invariant
            k <= bounds@.len() && bounds@.len() == rank && tops@.len() == rank && rank <= 5,
            forall|j: int, args: Args, pt: Point|
                0 <= j < k && pt.len() == rank ==> #[trigger] eval_linear(
                    args,
                    pt,
                    read_linears(bounds@)[j],
                ) == tops@[j].at(args, pt),
        decreases bounds@.len() - k,
    {
        let Some(f) = flat(&bounds[k], rank) else {
            return false;
        };
        if !same_flat(&f, &tops[k]) {
            return false;
        }
        assert(read_linears(bounds@)[k as int] == read_linear(bounds@[k as int]));
        k += 1;
    }
    true
}

/// Whether the guards are those, in this order.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn same_guards(guards: &Vec<AffineWire>, rank: u64, own: &Vec<Sum>) -> (r: bool)
    requires
        rank <= 5,
    ensures
        r ==> guards@.len() == own@.len() && forall|k: int|
            0 <= k < own@.len() ==> says_sum(#[trigger] guards@[k], rank, own@[k]),
{
    if guards.len() != own.len() {
        return false;
    }
    let mut k = 0;
    while k < guards.len()
        invariant
            k <= guards@.len() && guards@.len() == own@.len() && rank <= 5,
            forall|j: int| 0 <= j < k ==> says_sum(#[trigger] guards@[j], rank, own@[j]),
        decreases guards@.len() - k,
    {
        if !is_sum(&guards[k], rank, &own[k]) {
            return false;
        }
        k += 1;
    }
    true
}

/// Each guard has the family's value at a point.
pub(crate) proof fn lemma_guards_at(
    guards: Seq<AffineWire>,
    rank: u64,
    own: Seq<Sum>,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        guards.len() == own.len() && pt.len() == rank,
        forall|k: int| 0 <= k < own.len() ==> says_sum(#[trigger] guards[k], rank, own[k]),
    ensures
        forall|g: int|
            #![trigger eval_affine(m, args, pt, read_affines(guards)[g])]
            #![trigger own[g]]
            0 <= g < own.len() ==> eval_affine(m, args, pt, read_affines(guards)[g]) == own[g].at(
                m,
                args,
                pt,
            ),
{
    assert forall|g: int|
        #![trigger eval_affine(m, args, pt, read_affines(guards)[g])]
        #![trigger own[g]]
        0 <= g < own.len() implies eval_affine(m, args, pt, read_affines(guards)[g]) == own[g].at(
        m,
        args,
        pt,
    ) by {
        assert(says_sum(guards[g], rank, own[g]));
        reveal(says_sum);
        assert(read_affines(guards)[g] == read_affine(guards[g]));
    }
}

/// Whether the box, the guards and the sum are the family's.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn same_family(
    rank: u64,
    bounds: &Vec<LinearWire>,
    guards: &Vec<AffineWire>,
    value: &AffineWire,
    s: &Said,
) -> (r: bool)
    ensures
        r ==> is_family(
            (rank as nat, read_linears(bounds@), read_affines(guards@), read_affine(*value)),
            *s,
        ),
{
    if rank > 5 || !same_tops(bounds, rank, &s.tops) || !same_guards(guards, rank, &s.guards)
        || !is_sum(value, rank, &s.value) {
        return false;
    }
    proof {
        let (bs, gs) = (read_linears(bounds@), read_affines(guards@));
        assert forall|args: Args, pt: Point| #[trigger]
            in_box(args, pt, rank as nat, bs) == s.inside(args, pt) by {
            if pt.len() == rank {
                assert forall|k: int| 0 <= k < rank implies eval_linear(args, pt, bs[k])
                    == #[trigger] s.tops@[k].at(args, pt) by {}
                if s.inside(args, pt) {
                    assert forall|k: int| 0 <= k < rank implies (#[trigger] eval_linear(
                        args,
                        pt,
                        bs[k],
                    ) matches Some(top) && 0 <= pt[k] < top) by {
                        assert(s.tops@[k].at(args, pt) is Some);
                    }
                }
            }
        }
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank implies #[trigger] guards_defined(m, args, pt, gs) == s.defined(
            m,
            args,
            pt,
        ) by {
            lemma_guards_at(guards@, rank, s.guards@, m, args, pt);
            if s.defined(m, args, pt) {
                assert forall|g: int| 0 <= g < gs.len() implies (#[trigger] eval_affine(
                    m,
                    args,
                    pt,
                    gs[g],
                )) is Some by {
                    assert(s.guards@[g].at(m, args, pt) is Some);
                }
            }
        }
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank implies #[trigger] guards_hold(m, args, pt, gs) == s.guarded(
            m,
            args,
            pt,
        ) by {
            lemma_guards_at(guards@, rank, s.guards@, m, args, pt);
            if s.guarded(m, args, pt) {
                assert forall|g: int| 0 <= g < gs.len() implies (#[trigger] eval_affine(
                    m,
                    args,
                    pt,
                    gs[g],
                ) matches Some(x) && x >= 0) by {
                    assert(s.guards@[g].at(m, args, pt) is Some);
                }
            }
        }
        reveal(says_sum);
        reveal(is_family);
    }
    true
}

/// What the core has at a point is what the family has there.
proof fn lemma_one_point(
    x: (nat, Seq<Linear>, Seq<Affine>, Affine),
    s: Said,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        is_family(x, s) && s.inside(args, pt),
    ensures
        in_box(args, pt, x.0, x.1),
        guards_defined(m, args, pt, x.2) == s.defined(m, args, pt),
        guards_hold(m, args, pt, x.2) == s.guarded(m, args, pt),
        eval_affine(m, args, pt, x.3) == s.value.at(m, args, pt),
{
    reveal(is_family);
    assert(in_box(args, pt, x.0, x.1) == s.inside(args, pt));
    assert(pt.len() == x.0);
}

// ---------------------------------------------------------------- Among the facts
/// The parts of a family of the core.
spec fn parts(f: Family) -> (nat, Seq<Linear>, Seq<Affine>, Affine) {
    (f.rank, f.bounds, f.guards, f.value)
}

/// The fact of the core over a family.
spec fn fact_of(f: Family) -> MemAssert {
    MemAssert::AllHold { rank: f.rank, bounds: f.bounds, guards: f.guards, conclusion: f.value }
}

/// It, at one point.
proof fn lemma_core_point(f: Family, m: Mem, args: Args, pt: Point)
    requires
        holds(no_codecs(), m, args, IMap::empty(), fact_of(f), IMap::empty()),
        in_box(args, pt, f.rank, f.bounds),
    ensures
        guards_defined(m, args, pt, f.guards),
        guards_hold(m, args, pt, f.guards) ==> (eval_affine(m, args, pt, f.value) matches Some(v)
            && 0 <= v),
{
    let a = fact_of(f);
    assert(a is AllHold && a->AllHold_rank == f.rank && a->AllHold_bounds == f.bounds
        && a->AllHold_guards == f.guards && a->AllHold_conclusion == f.value);
    assert(in_box(args, pt, a->AllHold_rank, a->AllHold_bounds));
}

/// An assertion over the family is the fact.
proof fn lemma_is_said(f: Family, s: Said, m: Mem, args: Args)
    requires
        is_family(parts(f), s),
        holds(no_codecs(), m, args, IMap::empty(), fact_of(f), IMap::empty()),
    ensures
        s.holds(m, args),
{
    reveal(Said::holds);
    assert forall|pt: Point| #[trigger] s.inside(args, pt) implies s.defined(m, args, pt) && (
    s.guarded(m, args, pt) ==> (s.value.at(m, args, pt) matches Some(v) && 0 <= v)) by {
        lemma_one_point(parts(f), s, m, args, pt);
        lemma_core_point(f, m, args, pt);
    }
}

/// Whether the assertion is this fact.
fn is_fact(x: &AssertWire, s: &Said) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            holds(no_codecs(), m, args, IMap::empty(), read_assert(*x), IMap::empty()) ==> s.holds(
                m,
                args,
            ),
{
    let AssertWire::AllHold { rank, bounds, guards, conclusion } = x else {
        return false;
    };
    if !same_family(*rank, bounds, guards, conclusion, s) {
        return false;
    }
    proof {
        let own = Family {
            rank: *rank as nat,
            bounds: read_linears(bounds@),
            guards: read_affines(guards@),
            value: read_affine(*conclusion),
        };
        assert(read_assert(*x) == fact_of(own)) by {
            reveal(read_assert);
        }
        assert forall|m: Mem, args: Args| #[trigger]
            holds(
                no_codecs(),
                m,
                args,
                IMap::empty(),
                read_assert(*x),
                IMap::empty(),
            ) implies s.holds(m, args) by {
            lemma_is_said(own, *s, m, args);
        }
    }
    true
}

/// **Whether the contract asks this fact of its launch.**
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn asks(facts: &Vec<AssertWire>, s: &Said) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) ==> s.holds(m, args),
{
    let mut k = 0;
    while k < facts.len()
        invariant
            k <= facts@.len(),
        decreases facts@.len() - k,
    {
        if is_fact(&facts[k], s) {
            proof {
                assert forall|m: Mem, args: Args| #[trigger]
                    ints_hold(read_asserts(facts@), m, args) implies s.holds(m, args) by {
                    assert(read_asserts(facts@)[k as int] == read_assert(facts@[k as int]));
                }
            }
            return true;
        }
        k += 1;
    }
    false
}

/// A family of the core whose sum has a value at each point has it as the family's.
proof fn lemma_has_values(f: Family, s: Said, m: Mem, args: Args)
    requires
        is_family(parts(f), s),
        forall|pt: Point| #[trigger]
            in_box(args, pt, f.rank, f.bounds) ==> guards_defined(m, args, pt, f.guards) && (
            guards_hold(m, args, pt, f.guards) ==> eval_affine(m, args, pt, f.value) is Some),
    ensures
        s.has_values(m, args),
{
    assert forall|pt: Point| #[trigger] s.inside(args, pt) implies s.defined(m, args, pt) && (
    s.guarded(m, args, pt) ==> s.value.at(m, args, pt) is Some) by {
        lemma_one_point(parts(f), s, m, args, pt);
    }
}

/// An assertion that two families of the core are apart says it of these two.
proof fn lemma_are_apart((l, r): (Family, Family), (x, y): (Said, Said), m: Mem, args: Args)
    requires
        is_family(parts(l), x) && is_family(parts(r), y),
        holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            MemAssert::Apart { left: l, right: r },
            IMap::empty(),
        ),
    ensures
        apart(x, y, m, args),
{
    reveal(apart);
    lemma_has_values(l, x, m, args);
    lemma_has_values(r, y, m, args);
    assert forall|p: Point, q: Point| #[trigger]
        x.inside(args, p) && #[trigger] y.inside(args, q) && x.guarded(m, args, p) && y.guarded(
            m,
            args,
            q,
        ) implies x.value.at(m, args, p) != y.value.at(m, args, q) by {
        lemma_one_point(parts(l), x, m, args, p);
        lemma_one_point(parts(r), y, m, args, q);
    }
}

/// Whether the assertion is that the two families are apart.
fn is_apart(z: &AssertWire, x: &Said, y: &Said) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            holds(no_codecs(), m, args, IMap::empty(), read_assert(*z), IMap::empty()) ==> apart(
                *x,
                *y,
                m,
                args,
            ),
{
    let AssertWire::Apart { left, right } = z else {
        return false;
    };
    if !same_family(left.rank, &left.bounds, &left.guards, &left.value, x) || !same_family(
        right.rank,
        &right.bounds,
        &right.guards,
        &right.value,
        y,
    ) {
        return false;
    }
    proof {
        let (l, r) = (read_family(*left), read_family(*right));
        assert(read_assert(*z) == (MemAssert::Apart { left: l, right: r })) by {
            reveal(read_assert);
        }
        assert forall|m: Mem, args: Args| #[trigger]
            holds(
                no_codecs(),
                m,
                args,
                IMap::empty(),
                read_assert(*z),
                IMap::empty(),
            ) implies apart(*x, *y, m, args) by {
            lemma_are_apart((l, r), (*x, *y), m, args);
        }
    }
    true
}

/// **Whether the contract asks that the two are apart.**
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn asks_apart(facts: &Vec<AssertWire>, x: &Said, y: &Said) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) ==> apart(*x, *y, m, args),
{
    let mut k = 0;
    while k < facts.len()
        invariant
            k <= facts@.len(),
        decreases facts@.len() - k,
    {
        if is_apart(&facts[k], x, y) {
            proof {
                assert forall|m: Mem, args: Args| #[trigger]
                    ints_hold(read_asserts(facts@), m, args) implies apart(*x, *y, m, args) by {
                    assert(read_asserts(facts@)[k as int] == read_assert(facts@[k as int]));
                }
            }
            return true;
        }
        k += 1;
    }
    false
}

// ---------------------------------------------------------------- No two of one family
/// **No two points of the family have one value.**
#[verifier::opaque]
pub(crate) open spec fn all_differ(x: Said, m: Mem, args: Args) -> bool {
    &&& x.has_values(m, args)
    &&& forall|p: Point, q: Point| #[trigger]
        x.inside(args, p) && #[trigger] x.inside(args, q) && p != q && x.guarded(m, args, p)
            && x.guarded(m, args, q) ==> x.value.at(m, args, p) != x.value.at(m, args, q)
}

/// The assertion of the core over a family that its values are distinct.
spec fn distinct_of(f: Family) -> MemAssert {
    MemAssert::Distinct { rank: f.rank, bounds: f.bounds, guards: f.guards, value: f.value }
}

/// It, at one point: the sum has a value there.
proof fn lemma_distinct_point(f: Family, m: Mem, args: Args, pt: Point)
    requires
        holds(no_codecs(), m, args, IMap::empty(), distinct_of(f), IMap::empty()),
        in_box(args, pt, f.rank, f.bounds),
    ensures
        guards_defined(m, args, pt, f.guards),
        guards_hold(m, args, pt, f.guards) ==> eval_affine(m, args, pt, f.value) is Some,
{
    let a = distinct_of(f);
    assert(a is Distinct && a->Distinct_rank == f.rank && a->Distinct_bounds == f.bounds
        && a->Distinct_guards == f.guards && a->Distinct_value == f.value);
    assert(in_box(args, pt, a->Distinct_rank, a->Distinct_bounds));
}

/// And at two.
proof fn lemma_distinct_two(f: Family, m: Mem, args: Args, p: Point, q: Point)
    requires
        holds(no_codecs(), m, args, IMap::empty(), distinct_of(f), IMap::empty()),
        in_box(args, p, f.rank, f.bounds) && in_box(args, q, f.rank, f.bounds) && p != q,
        guards_hold(m, args, p, f.guards) && guards_hold(m, args, q, f.guards),
    ensures
        eval_affine(m, args, p, f.value) != eval_affine(m, args, q, f.value),
{
    let a = distinct_of(f);
    assert(a is Distinct && a->Distinct_rank == f.rank && a->Distinct_bounds == f.bounds
        && a->Distinct_guards == f.guards && a->Distinct_value == f.value);
    assert(in_box(args, p, a->Distinct_rank, a->Distinct_bounds));
    assert(in_box(args, q, a->Distinct_rank, a->Distinct_bounds));
}

/// An assertion that the values of a family of the core are distinct says it of this one.
proof fn lemma_all_differ(f: Family, x: Said, m: Mem, args: Args)
    requires
        is_family(parts(f), x),
        holds(no_codecs(), m, args, IMap::empty(), distinct_of(f), IMap::empty()),
    ensures
        all_differ(x, m, args),
{
    assert forall|pt: Point| #[trigger] in_box(args, pt, f.rank, f.bounds) implies guards_defined(
        m,
        args,
        pt,
        f.guards,
    ) && (guards_hold(m, args, pt, f.guards) ==> eval_affine(m, args, pt, f.value) is Some) by {
        lemma_distinct_point(f, m, args, pt);
    }
    lemma_has_values(f, x, m, args);
    assert forall|p: Point, q: Point| #[trigger]
        x.inside(args, p) && #[trigger] x.inside(args, q) && p != q && x.guarded(m, args, p)
            && x.guarded(m, args, q) implies x.value.at(m, args, p) != x.value.at(m, args, q) by {
        lemma_one_point(parts(f), x, m, args, p);
        lemma_one_point(parts(f), x, m, args, q);
        lemma_distinct_two(f, m, args, p, q);
    }
    reveal(all_differ);
}

/// Whether the assertion is that the family's values are distinct.
fn is_distinct(z: &AssertWire, x: &Said) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            holds(no_codecs(), m, args, IMap::empty(), read_assert(*z), IMap::empty())
                ==> all_differ(*x, m, args),
{
    let AssertWire::Distinct { rank, bounds, guards, value } = z else {
        return false;
    };
    if !same_family(*rank, bounds, guards, value, x) {
        return false;
    }
    proof {
        let own = Family {
            rank: *rank as nat,
            bounds: read_linears(bounds@),
            guards: read_affines(guards@),
            value: read_affine(*value),
        };
        assert(read_assert(*z) == distinct_of(own)) by {
            reveal(read_assert);
        }
        assert forall|m: Mem, args: Args| #[trigger]
            holds(
                no_codecs(),
                m,
                args,
                IMap::empty(),
                read_assert(*z),
                IMap::empty(),
            ) implies all_differ(*x, m, args) by {
            lemma_all_differ(own, *x, m, args);
        }
    }
    true
}

/// **Whether the contract asks that no two points of the family have one value.**
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn asks_distinct(facts: &Vec<AssertWire>, x: &Said) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) ==> all_differ(*x, m, args),
{
    let mut k = 0;
    while k < facts.len()
        invariant
            k <= facts@.len(),
        decreases facts@.len() - k,
    {
        if is_distinct(&facts[k], x) {
            proof {
                assert forall|m: Mem, args: Args| #[trigger]
                    ints_hold(read_asserts(facts@), m, args) implies all_differ(*x, m, args) by {
                    assert(read_asserts(facts@)[k as int] == read_assert(facts@[k as int]));
                }
            }
            return true;
        }
        k += 1;
    }
    false
}

} // verus!
