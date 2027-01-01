//! A sum of a contract, term by term: what it adds for each coordinate of a point and for one of
//! the launch's numbers (`Flat`), and the same beside one word of a table (`WordSum`). The
//! order of the terms says nothing here, so nothing of it is asked.
use coral_plan_schema::data::{AffineWire, LinearWire, VarWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;
use crate::compose::sums::copy_kind;
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;

verus! {

/// `constant`, a factor for each of five coordinates, and one for a number of the launch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Flat {
    /// What stands alone.
    pub constant: i64,
    /// The first coordinate's factor.
    pub d0: i64,
    /// The second's.
    pub d1: i64,
    /// The third's.
    pub d2: i64,
    /// The fourth's.
    pub d3: i64,
    /// The fifth's.
    pub d4: i64,
    /// The factor of the launch's number.
    pub times: i64,
    /// Which number of the launch.
    pub param: Option<u64>,
}

/// Coordinate `k` of a point, 0 behind the last.
pub(crate) open spec fn coordinate(pt: Point, k: int) -> int {
    if 0 <= k < pt.len() {
        pt[k]
    } else {
        0
    }
}

/// `a` times `b`, where either is a number that needs no multiplying.
pub(crate) open spec fn is_simple(a: int, b: int) -> bool {
    &&& a == 0 ==> a * b == 0
    &&& a == 1 ==> a * b == b
    &&& a == -1 ==> a * b == -b
    &&& b == 0 ==> a * b == 0
}

/// It is so of all.
pub(crate) proof fn lemma_simple(a: int, b: int)
    ensures
        is_simple(a, b),
{
    // Each names the product with the plain number, which is that number's multiple by its own sum.
    lemma_mul_is_commutative(0, b);
    lemma_mul_is_commutative(1, b);
    lemma_mul_is_commutative(-1, b);
    lemma_mul_is_commutative(a, 0);
}

/// And of each factor of a sum at a point.
pub(crate) proof fn lemma_factors(f: Flat, pt: Point)
    ensures
        is_simple(f.d0 as int, coordinate(pt, 0)) && is_simple(f.d1 as int, coordinate(pt, 1))
            && is_simple(f.d2 as int, coordinate(pt, 2)) && is_simple(
            f.d3 as int,
            coordinate(pt, 3),
        ) && is_simple(f.d4 as int, coordinate(pt, 4)),
{
    lemma_simple(f.d0 as int, coordinate(pt, 0));
    lemma_simple(f.d1 as int, coordinate(pt, 1));
    lemma_simple(f.d2 as int, coordinate(pt, 2));
    lemma_simple(f.d3 as int, coordinate(pt, 3));
    lemma_simple(f.d4 as int, coordinate(pt, 4));
}

impl Flat {
    /// What the coordinates add.
    pub(crate) open spec fn of_point(self, pt: Point) -> int {
        self.d0 * coordinate(pt, 0) + self.d1 * coordinate(pt, 1) + self.d2 * coordinate(pt, 2)
            + self.d3 * coordinate(pt, 3) + self.d4 * coordinate(pt, 4)
    }

    /// What all but the constant add; none where the launch has not the number.
    pub(crate) open spec fn terms(self, args: Args, pt: Point) -> Option<int> {
        match self.param {
            Some(p) => if args.ints.contains_key(ParamId(p as nat)) {
                Some(self.of_point(pt) + self.times * args.ints[ParamId(p as nat)])
            } else {
                None
            },
            None => Some(self.of_point(pt)),
        }
    }

    /// The sum.
    pub(crate) open spec fn at(self, args: Args, pt: Point) -> Option<int> {
        match self.terms(args, pt) {
            Some(x) => Some(self.constant + x),
            None => None,
        }
    }

    /// It is these factors, and nothing of the launch.
    pub(crate) fn is(&self, constant: i64, of: (i64, i64, i64), last: (i64, i64)) -> (r: bool)
        ensures
            r ==> self.constant == constant && self.param is None && self.d0 == of.0 && self.d1
                == of.1 && self.d2 == of.2 && self.d3 == last.0 && self.d4 == last.1,
    {
        self.constant == constant && self.param.is_none() && self.d0 == of.0 && self.d1 == of.1
            && self.d2 == of.2 && self.d3 == last.0 && self.d4 == last.1
    }

    /// It has number `p` of the launch, so many times.
    pub(crate) fn has_param(&self, p: u64, times: i64) -> (r: bool)
        ensures
            r ==> self.param == Some(p) && self.times == times,
    {
        match self.param {
            Some(q) => q == p && self.times == times,
            None => false,
        }
    }

    /// With `n` times one more variable, of points of `rank` coordinates.
    fn and(self, n: i64, x: &VarWire, rank: u64) -> (r: Option<Self>)
        requires
            rank <= 5,
        ensures
            r matches Some(f) ==> f.constant == self.constant && forall|args: Args, pt: Point|
                pt.len() == rank ==> #[trigger] f.terms(args, pt) == match (
                    self.terms(args, pt),
                    var_val(args, pt, read_var(*x)),
                ) {
                    (Some(a), Some(b)) => Some(a + n * b),
                    _ => None,
                },
    {
        let mut f = self;
        match x {
            VarWire::Dim(d) => {
                if *d >= rank {
                    return None;
                }
                match *d {
                    0 => f.d0 = f.d0.checked_add(n)?,
                    1 => f.d1 = f.d1.checked_add(n)?,
                    2 => f.d2 = f.d2.checked_add(n)?,
                    3 => f.d3 = f.d3.checked_add(n)?,
                    _ => f.d4 = f.d4.checked_add(n)?,
                }
                proof {
                    assert forall|args: Args, pt: Point|
                        pt.len() == rank implies #[trigger] f.terms(args, pt) == match (
                        self.terms(args, pt),
                        var_val(args, pt, read_var(*x)),
                    ) {
                        (Some(a), Some(b)) => Some(a + n * b),
                        _ => None,
                    } by {
                        let y = pt[*d as int];
                        lemma_mul_is_distributive_add_other_way(y, self.d0 as int, n as int);
                        lemma_mul_is_distributive_add_other_way(y, self.d1 as int, n as int);
                        lemma_mul_is_distributive_add_other_way(y, self.d2 as int, n as int);
                        lemma_mul_is_distributive_add_other_way(y, self.d3 as int, n as int);
                        lemma_mul_is_distributive_add_other_way(y, self.d4 as int, n as int);
                    }
                }
            },
            VarWire::Param(p) => {
                match self.param {
                    Some(q) => {
                        if q != p.0 {
                            return None;
                        }
                        f.times = f.times.checked_add(n)?;
                    },
                    None => {
                        f.times = n;
                        f.param = Some(p.0);
                    },
                }
                proof {
                    assert forall|args: Args, pt: Point|
                        pt.len() == rank implies #[trigger] f.terms(args, pt) == match (
                        self.terms(args, pt),
                        var_val(args, pt, read_var(*x)),
                    ) {
                        (Some(a), Some(b)) => Some(a + n * b),
                        _ => None,
                    } by {
                        let y = args.ints[ParamId(p.0 as nat)];
                        lemma_mul_is_distributive_add_other_way(y, self.times as int, n as int);
                        assert(f.of_point(pt) == self.of_point(pt));
                    }
                }
            },
            _ => return None,
        }
        Some(f)
    }
}

/// The sum by its factors, over points of `rank` coordinates.
pub(crate) fn flat(l: &LinearWire, rank: u64) -> (r: Option<Flat>)
    requires
        rank <= 5,
    ensures
        r matches Some(f) ==> forall|args: Args, pt: Point|
            pt.len() == rank ==> #[trigger] eval_linear(args, pt, read_linear(*l)) == f.at(
                args,
                pt,
            ),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut f = Flat {
        constant: l.constant,
        d0: 0,
        d1: 0,
        d2: 0,
        d3: 0,
        d4: 0,
        times: 0,
        param: None,
    };
    let ghost ts = read_linear(*l).terms;
    let mut i = 0;
    proof {
        assert forall|args: Args, pt: Point| #[trigger] f.terms(args, pt) == Some(0int) by {
            lemma_factors(f, pt);
        }
    }
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            rank <= 5,
            f.constant == l.constant,
            ts == read_linear(*l).terms && ts.len() == l.terms.len(),
            forall|args: Args, pt: Point|
                pt.len() == rank ==> #[trigger] sum_terms(args, pt, ts, i as nat) == f.terms(
                    args,
                    pt,
                ),
        decreases l.terms.len() - i,
    {
        let ghost was = f;
        f = f.and(l.terms[i].0, &l.terms[i].1, rank)?;
        proof {
            assert(ts[i as int] == (l.terms@[i as int].0 as int, read_var(l.terms@[i as int].1)));
            assert forall|args: Args, pt: Point| pt.len() == rank implies #[trigger] sum_terms(
                args,
                pt,
                ts,
                (i + 1) as nat,
            ) == f.terms(args, pt) by {
                assert(sum_terms(args, pt, ts, i as nat) == was.terms(args, pt));
            }
        }
        i += 1;
    }
    proof {
        reveal_with_fuel(sum_strides, 1);
    }
    Some(f)
}

/// The launch's number that a sum is, and nothing else.
pub(crate) fn is_param(l: &LinearWire) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> read_linear(*l) == param_sum(p),
{
    if l.constant != 0 || !l.stride_terms.is_empty() || l.terms.len() != 1 || l.terms[0].0 != 1 {
        return None;
    }
    match &l.terms[0].1 {
        VarWire::Param(p) => {
            proof {
                assert(read_linear(*l).terms =~= param_sum(p.0).terms);
                assert(read_linear(*l).stride_terms =~= param_sum(p.0).stride_terms);
            }
            Some(p.0)
        },
        _ => None,
    }
}

/// The sum that is number `p` of the launch.
pub(crate) open spec fn param_sum(p: u64) -> Linear {
    Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(p as nat)))],
        stride_terms: Seq::empty(),
    }
}

/// Its value.
pub(crate) proof fn lemma_param(p: u64, args: Args, pt: Point)
    ensures
        eval_linear(args, pt, param_sum(p)) == if args.ints.contains_key(ParamId(p as nat)) {
            Some(args.ints[ParamId(p as nat)])
        } else {
            None
        },
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    lemma_simple(param_sum(p).terms[0].0, args.ints[ParamId(p as nat)]);
}

/// A sum with one word: `sum + times * table[index]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct WordSum {
    /// All but the word.
    pub sum: Flat,
    /// The word's factor.
    pub times: i64,
    /// The table.
    pub table: BufferIxWire,
    /// How its words are read.
    pub kind: WordKindWire,
    /// Which word, counted from the buffer's first byte.
    pub index: Flat,
}

/// Word `n` of a buffer.
pub(crate) open spec fn word_number(
    m: Mem,
    args: Args,
    table: BufferIxWire,
    kind: WordKindWire,
    n: int,
) -> Option<int> {
    let (b, k) = (BufferId(table.0 as nat), read_word_kind(kind));
    if args.base.contains_key(b) {
        match read_bytes(m, addr_plus(args.base[b], word_width(k) * n), word_width(k)) {
            Some(bs) => Some(decode_word(k, bs)),
            None => None,
        }
    } else {
        None
    }
}

impl WordSum {
    /// The word at a point.
    pub(crate) open spec fn word(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        match self.index.at(args, pt) {
            Some(n) => word_number(m, args, self.table, self.kind, n),
            None => None,
        }
    }

    /// The whole sum there.
    pub(crate) open spec fn at(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        match (self.sum.at(args, pt), self.word(m, args, pt)) {
            (Some(x), Some(n)) => Some(x + self.times * n),
            _ => None,
        }
    }
}

/// The sum with its one word, over points of `rank` coordinates.
pub(crate) fn word_sum(a: &AffineWire, rank: u64) -> (r: Option<WordSum>)
    requires
        rank <= 5,
    ensures
        r matches Some(f) ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank ==> #[trigger] eval_affine(m, args, pt, read_affine(*a)) == f.at(
                m,
                args,
                pt,
            ),
{
    if a.words.len() != 1 {
        return None;
    }
    let w = &a.words[0].1;
    let f = WordSum {
        sum: flat(&a.linear, rank)?,
        times: a.words[0].0,
        table: w.buffer,
        kind: copy_kind(&w.kind),
        index: flat(&w.index, rank)?,
    };
    proof {
        let all = read_affine(*a);
        assert(all.words.len() == 1 && all.words[0] == (f.times as int, read_word(*w)));
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank implies #[trigger] eval_affine(m, args, pt, all) == f.at(
            m,
            args,
            pt,
        ) by {
            reveal_with_fuel(sum_words, 2);
            assert(eval_linear(args, pt, all.linear) == f.sum.at(args, pt));
            assert(eval_linear(args, pt, read_linear(w.index)) == f.index.at(args, pt));
            assert(word_value(m, args, pt, read_word(*w)) == f.word(m, args, pt));
        }
    }
    Some(f)
}

/// The sum without a word, over points of `rank` coordinates.
pub(crate) fn no_word(a: &AffineWire, rank: u64) -> (r: Option<Flat>)
    requires
        rank <= 5,
    ensures
        r matches Some(f) ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank ==> #[trigger] eval_affine(m, args, pt, read_affine(*a)) == f.at(
                args,
                pt,
            ),
{
    if !a.words.is_empty() {
        return None;
    }
    let f = flat(&a.linear, rank)?;
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank implies #[trigger] eval_affine(m, args, pt, read_affine(*a)) == f.at(
            args,
            pt,
        ) by {
            reveal_with_fuel(sum_words, 1);
            assert(eval_linear(args, pt, read_affine(*a).linear) == f.at(args, pt));
        }
    }
    Some(f)
}

} // verus!
