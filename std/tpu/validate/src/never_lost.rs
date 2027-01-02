//! **A float that no run loses** ([`is_never_lost`]): a number or an infinity, at every point and
//! in every run. Of a NaN the larger of two says nothing, so each run may have a number of its own
//! there. Of two numbers that are never lost it is one of them, and nothing is rounded: so it is
//! the same in every run if they are ([`lemma_larger_is_steady`]), as is the largest of a row.
//!
//! [`never_lost`] finds it for a constant that the type has just so; for
//! `select(is_finite(k) and .., k, c)` with such a `c`; and for the larger and the smaller of two
//! of them, or of a row.
#[cfg(verus_keep_ghost)]
use crate::points::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_product_as_real, lemma_real_distrib, lemma_real_mul_comm, lemma_zero_over,
};
#[cfg(verus_keep_ghost)]
use coral_math::vector::lemma_quotient_times;
use coral_tpu_program::kept::is_among;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::{exact_twin, is_steady};
use vstd::prelude::*;

verus! {

/// A number, or an infinity.
pub(crate) open(crate) spec fn is_kept(n: ElementValue) -> bool {
    n is Real || n is Low || n is High
}

/// So is each element of the value, in every run.
#[verifier::opaque]
pub(crate) open(crate) spec fn is_never_lost(t: ProgramText, v: int) -> bool {
    forall|s: RunInputs, p: Seq<int>| is_kept(#[trigger] val(t, s, v, p))
}

/// A format that has both infinities.
pub(crate) open(crate) spec fn has_both(e: Element) -> bool {
    e is F32 || e is Bf16 || e is F16
}

/// The line takes the larger or the smaller of two values that no run loses, or of the numbers of
/// one.
pub(crate) open(crate) spec fn takes_one(t: ProgramText, v: int) -> bool {
    &&& 0 <= v < t.values@.len() && has_both(t.values@[v].element)
    &&& match t.values@[v].line {
        Line::Binary(op, x, y) => (op is Maximum || op is Minimum) && is_never_lost(t, x as int)
            && is_never_lost(t, y as int),
        Line::Reduce { x, by, .. } => (by is Maximum || by is Minimum) && is_never_lost(
            t,
            x as int,
        ),
        _ => false,
    }
}

/// The larger of two such numbers is one.
proof fn lemma_of_two(op: BinaryOp, e: Element, x: ElementValue, y: ElementValue)
    requires
        (op is Maximum || op is Minimum) && has_both(e) && is_kept(x) && is_kept(y),
    ensures
        is_kept(two(op, e, x, y)),
{
    reveal(two);
    reveal(two_reals);
    reveal(infinity_bits);
}

proof fn lemma_of_many(by: Reduction, e: Element, n: nat, f: spec_fn(int) -> ElementValue)
    requires
        (by is Maximum || by is Minimum) && has_both(e),
        forall|k: int| 0 <= k < n ==> is_kept(#[trigger] f(k)),
    ensures
        is_kept(gathered(by, e, n, f)),
    decreases n,
{
    reveal_with_fuel(gathered, 2);
    if n == 0 {
        reveal(neutral);
        reveal(is_float);
    } else {
        lemma_of_many(by, e, (n - 1) as nat, f);
        reveal(repeated);
        assert(is_kept(f(n - 1)));
        lemma_of_two(repeated(by), e, gathered(by, e, (n - 1) as nat, f), f(n - 1));
    }
}

proof fn lemma_of_all(
    by: Reduction,
    e: Element,
    sizes: Seq<u64>,
    f: spec_fn(Seq<int>) -> ElementValue,
)
    requires
        (by is Maximum || by is Minimum) && has_both(e),
        forall|k: Seq<int>| is_kept(#[trigger] f(k)),
    ensures
        is_kept(gathered_over(by, e, sizes, f)),
    decreases sizes.len(),
{
    reveal(gathered_over);
    if sizes.len() != 0 {
        let g = |k: int|
            gathered_over(by, e, sizes.drop_first(), |rest: Seq<int>| f(seq![k] + rest));
        assert forall|k: int| is_kept(#[trigger] g(k)) by {
            lemma_of_all(by, e, sizes.drop_first(), |rest: Seq<int>| f(seq![k] + rest));
        }
        lemma_of_many(by, e, sizes[0] as nat, g);
        coral_tpu_program::number_laws::lemma_over_more(by, e, sizes, f, g);
    }
}

/// A float that a line says, where it works none out.
proof fn lemma_as_said(
    (s, v): (RunInputs, int),
    i: Seq<int>,
    e: Element,
    n: ElementValue,
    enters: Seq<ElementValue>,
)
    requires
        is_float(e) && is_kept(n),
    ensures
        run_gives(s, v, i, e, false, n, enters) == n,
{
    reveal(run_gives);
    reveal(said);
    reveal(as_float);
}

/// What such a line gives: one of what it reads, whatever the run rounds.
proof fn lemma_taken(t: ProgramText, s: RunInputs, v: int, p: Seq<int>)
    requires
        ordered(t) && takes_one(t, v),
    ensures
        is_kept(val(t, s, v, p)),
        match t.values@[v].line {
            Line::Binary(op, x, y) => val(t, s, v, p) == two(
                op,
                t.values@[v].element,
                val(t, s, x as int, p),
                val(t, s, y as int, p),
            ),
            Line::Reduce { x, by, dims } => val(t, s, v, p) == gathered_over(
                by,
                t.values@[v].element,
                lengths_of(t.values@[x as int].shape@, dims@),
                row_of(t, s, x as int, dims@, p),
            ),
            _ => true,
        },
{
    let (e, c, i) = (t.values@[v].element, p[0], p.skip(1));
    reveal(is_never_lost);
    reveal(is_float);
    match t.values@[v].line {
        Line::Binary(op, x, y) => {
            lemma_binary(t, s, v, op, x, y, c, i);
            let (a, b) = (val(t, s, x as int, p), val(t, s, y as int, p));
            lemma_of_two(op, e, a, b);
            lemma_as_said((s, v), i, e, two(op, e, a, b), seq![a, b]);
        },
        Line::Reduce { x, by, dims } => {
            let f = row_of(t, s, x as int, dims@, p);
            let sizes = lengths_of(t.values@[x as int].shape@, dims@);
            lemma_reduce(t, s, v, x, by, dims, f, c, i);
            assert forall|k: Seq<int>| is_kept(#[trigger] f(k)) by {
                let q = seq![c] + in_reduction(t.values@[x as int].shape@.len(), dims@, i, k);
                assert(q.skip(1) =~= in_reduction(t.values@[x as int].shape@.len(), dims@, i, k));
                assert(is_kept(val(t, s, x as int, q)));
            }
            lemma_of_all(by, e, sizes, f);
            lemma_as_said((s, v), i, e, gathered_over(by, e, sizes, f), all_read(sizes, f));
        },
        _ => {},
    }
}

/// The numbers of `x` that a fold reads for the point `p`.
spec fn row_of(t: ProgramText, s: RunInputs, x: int, dims: Seq<u64>, p: Seq<int>) -> spec_fn(
    Seq<int>,
) -> ElementValue {
    |k: Seq<int>|
        value(
            t.values@,
            t.kernels@,
            s,
            x,
            p[0],
            in_reduction(t.values@[x].shape@.len(), dims, p.skip(1), k),
        )
}

/// **The larger of two that no run loses is the same in every run, if they are.**
pub(crate) proof fn lemma_larger_is_steady(t: ProgramText, v: int)
    requires
        ordered(t) && takes_one(t, v),
        forall|k: int|
            0 <= k < operands(t.values@[v].line).len() ==> is_steady(
                t,
                #[trigger] operands(t.values@[v].line)[k] as int,
            ),
    ensures
        is_steady(t, v),
{
    reveal(is_steady);
    reveal(operands);
    let xs = operands(t.values@[v].line);
    assert forall|s: RunInputs, p: Seq<int>| #[trigger]
        val(t, s, v, p) == val(t, exact_twin(s), v, p) by {
        let o = exact_twin(s);
        lemma_taken(t, s, v, p);
        lemma_taken(t, o, v, p);
        match t.values@[v].line {
            Line::Binary(op, x, y) => {
                assert(xs[0] == x && xs[1] == y);
                assert(val(t, s, x as int, p) == val(t, o, x as int, p));
                assert(val(t, s, y as int, p) == val(t, o, y as int, p));
            },
            Line::Reduce { x, by, dims } => {
                assert(xs[0] == x);
                let (f, g) = (row_of(t, s, x as int, dims@, p), row_of(t, o, x as int, dims@, p));
                assert forall|k: Seq<int>| #[trigger] f(k) == g(k) by {
                    let at = in_reduction(t.values@[x as int].shape@.len(), dims@, p.skip(1), k);
                    let q = seq![p[0]] + at;
                    assert(q.skip(1) =~= at);
                    assert(val(t, s, x as int, q) == val(t, o, x as int, q));
                }
                assert(f =~= g);
            },
            _ => {},
        }
    }
}

/// A truth that a line makes is 0 or 1, in every run.
proof fn lemma_a_truth(s: RunInputs, v: int, i: Seq<int>, b: bool, enters: Seq<ElementValue>)
    ensures
        run_gives(s, v, i, Element::Bool, false, truth(b), enters) == truth(b),
{
    reveal(run_gives);
    reveal(said);
    reveal(is_of_type);
    reveal(truth);
    reveal(is_float);
    reveal(in_range);
    reveal(range);
}

/// **`select(is_finite(k) and .., k, c)` is never lost**, if `c` is not.
proof fn lemma_a_plain_one(
    t: ProgramText,
    v: int,
    (on, yes, no): (usize, usize, usize),
    (f, q): (usize, usize),
)
    requires
        ordered(t) && 0 <= v < t.values@.len(),
        t.values@[v].line == (Line::Select(on, yes, no)),
        on < v && f < on && q < on,
        t.values@[on as int].line == (Line::Binary(BinaryOp::And, f, q)),
        t.values@[f as int].line == (Line::IsFinite(yes)) && t.values@[q as int].line is Compare,
        t.values@[on as int].element is Bool && t.values@[f as int].element is Bool,
        t.values@[q as int].element is Bool && yes < v && no < v,
        t.values@[yes as int].element == t.values@[v].element,
        t.values@[no as int].element == t.values@[v].element,
        is_never_lost(t, no as int),
    ensures
        is_never_lost(t, v),
{
    reveal(is_never_lost);
    assert forall|s: RunInputs, p: Seq<int>| is_kept(#[trigger] val(t, s, v, p)) by {
        let (c, i) = (p[0], p.skip(1));
        let k = val(t, s, yes as int, p);
        lemma_is_finite(t, s, f as int, yes, c, i);
        lemma_a_truth(s, f as int, i, k is Real, Seq::empty());
        match t.values@[q as int].line {
            Line::Compare(order, x, y) => {
                lemma_compare(t, s, q as int, order, x, y, c, i);
            },
            _ => {},
        }
        let (a, b) = (val(t, s, f as int, p), val(t, s, q as int, p));
        assert(a == truth(k is Real));
        assert(b is Int) by {
            reveal(run_gives);
            reveal(said);
            reveal(is_of_type);
            reveal(compared);
            reveal(truth);
            reveal(is_float);
        }
        lemma_binary(t, s, on as int, BinaryOp::And, f, q, c, i);
        let w = val(t, s, on as int, p);
        assert(w is Int && (!(k is Real) ==> w == ElementValue::Int(0))) by {
            reveal(truth);
            reveal(two);
            reveal(two_wholes);
            reveal(pattern);
            reveal(of_pattern);
            reveal(patterns);
            reveal(is_signed);
            let (m, n) = (pattern(Element::Bool, a->Int_0), pattern(Element::Bool, b->Int_0));
            assert((0u64 & n as u64) == 0u64) by (bit_vector);
            reveal(run_gives);
            reveal(said);
            reveal(is_of_type);
            reveal(is_float);
            reveal(in_range);
            reveal(range);
        }
        lemma_select(t, s, v, on, yes, no, w->Int_0, c, i);
        assert(is_kept(val(t, s, no as int, p)));
    }
}

/// A constant that the type has just so.
proof fn lemma_a_constant(t: ProgramText, v: int, n: Number)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Constant(n)),
        is_float(t.values@[v].element),
        forall|f: Functions|
            holds(t.values@[v].element, #[trigger] constant_by(f, n, t.values@[v].element)),
        !(n is TwiceRootOfTwoOverPi),
    ensures
        is_never_lost(t, v),
{
    reveal(is_never_lost);
    let e = t.values@[v].element;
    assert forall|s: RunInputs, p: Seq<int>| is_kept(#[trigger] val(t, s, v, p)) by {
        assert(holds(e, constant_by(s.meaning.of, n, e)));
        assert(constant_by(s.meaning.of, n, e) == constant(n, e)) by {
            reveal(constant_by);
        }
        assert(is_kept(constant(n, e))) by {
            reveal(holds);
        }
        lemma_constant(t, s, v, n, p[0], p.skip(1));
        lemma_as_said((s, v), p.skip(1), e, constant(n, e), Seq::empty());
    }
}

/// Of such numbers the line takes one, at every point and in every run.
proof fn lemma_all_taken(t: ProgramText, v: int)
    requires
        ordered(t) && takes_one(t, v),
    ensures
        is_never_lost(t, v),
{
    reveal(is_never_lost);
    assert forall|s: RunInputs, p: Seq<int>| is_kept(#[trigger] val(t, s, v, p)) by {
        lemma_taken(t, s, v, p);
    }
}

/// Of each of these values no run loses an element.
spec fn none_lost(t: ProgramText, known: Seq<usize>) -> bool {
    forall|k: int| 0 <= k < known.len() ==> is_never_lost(t, #[trigger] known[k] as int)
}

proof fn lemma_one_more_kept(t: ProgramText, known: Seq<usize>, v: usize)
    requires
        none_lost(t, known) && is_never_lost(t, v as int),
    ensures
        none_lost(t, known.push(v)),
{
    let more = known.push(v);
    assert forall|k: int| 0 <= k < more.len() implies is_never_lost(
        t,
        #[trigger] more[k] as int,
    ) by {
        if k < known.len() {
            assert(more[k] == known[k]);
        }
    }
}

/// **Whether no run loses an element of value `v`.** Each value is asked once, however many lines
/// read it: those of which it is so stand in `known`, and the first one of which it is not ends it
/// all.
fn asked_once(t: &ProgramText, v: usize, known: &mut Vec<usize>) -> (r: bool)
    requires
        ordered(*t) && v < t.values@.len(),
        none_lost(*t, old(known)@),
    ensures
        r ==> is_never_lost(*t, v as int),
        none_lost(*t, final(known)@),
    decreases v, 2int,
{
    if is_among(known, v) {
        return true;
    }
    let yes = asked_new(t, v, known);
    if yes {
        proof {
            lemma_one_more_kept(*t, known@, v);
        }
        known.push(v);
    }
    yes
}

/// The same of a value that is not in the list.
fn asked_new(t: &ProgramText, v: usize, known: &mut Vec<usize>) -> (r: bool)
    requires
        ordered(*t) && v < t.values@.len(),
        none_lost(*t, old(known)@),
    ensures
        r ==> is_never_lost(*t, v as int),
        none_lost(*t, final(known)@),
    decreases v, 1int,
{
    let e = t.values[v].element;
    if !matches!(e, Element::F32 | Element::Bf16 | Element::F16) {
        return false;
    }
    proof {
        lemma_before(*t, v as int);
        reveal(operands);
        reveal(is_float);
    }
    match &t.values[v].line {
        Line::Constant(n) => {
            let yes = !matches!(n, Number::TwiceRootOfTwoOverPi) && is_held(*n, e);
            proof {
                if yes {
                    lemma_a_constant(*t, v as int, *n);
                }
            }
            yes
        },
        Line::Select(on, yes, no) => {
            let (on, yes, no) = (*on, *yes, *no);
            let Line::Binary(BinaryOp::And, f, q) = &t.values[on].line else {
                return false;
            };
            proof {
                lemma_before(*t, on as int);
            }
            let (f, q) = (*f, *q);
            let of_it = match &t.values[f].line {
                Line::IsFinite(k) => *k == yes,
                _ => false,
            };
            if !of_it || !matches!(t.values[q].line, Line::Compare(..)) || t.values[on].element
                != Element::Bool || t.values[f].element != Element::Bool || t.values[q].element
                != Element::Bool || t.values[yes].element != e || t.values[no].element != e
                || !asked_once(t, no, known) {
                return false;
            }
            proof {
                lemma_a_plain_one(*t, v as int, (on, yes, no), (f, q));
            }
            true
        },
        _ => {
            let yes = takes_known(t, v, known);
            proof {
                if yes {
                    lemma_all_taken(*t, v as int);
                }
            }
            yes
        },
    }
}

/// Whether the line takes one of such numbers, where the values in `known` are not asked again.
fn takes_known(t: &ProgramText, v: usize, known: &mut Vec<usize>) -> (r: bool)
    requires
        ordered(*t) && v < t.values@.len(),
        none_lost(*t, old(known)@),
    ensures
        r ==> takes_one(*t, v as int),
        none_lost(*t, final(known)@),
    decreases v, 0int,
{
    if !matches!(t.values[v].element, Element::F32 | Element::Bf16 | Element::F16) {
        return false;
    }
    proof {
        lemma_before(*t, v as int);
        reveal(operands);
    }
    match &t.values[v].line {
        Line::Binary(BinaryOp::Maximum | BinaryOp::Minimum, x, y) => asked_once(t, *x, known)
            && asked_once(t, *y, known),
        Line::Reduce { x, by: Reduction::Maximum | Reduction::Minimum, .. } => asked_once(
            t,
            *x,
            known,
        ),
        _ => false,
    }
}

/// Whether the line takes one of such numbers.
pub(crate) fn takes_one_of(t: &ProgramText, v: usize) -> (r: bool)
    requires
        ordered(*t) && v < t.values@.len(),
    ensures
        r ==> takes_one(*t, v as int),
{
    let mut known: Vec<usize> = Vec::new();
    takes_known(t, v, &mut known)
}

/// A whole number up to 16, by either way of writing it, or an infinity that the type has.
spec fn is_small_one(n: Number, e: Element) -> bool {
    match n {
        Number::Whole { size, .. } => size <= 16,
        Number::Decimal { whole, part, power, .. } => whole <= 16 && part == 0 && power == 0,
        Number::Infinity { .. } => !(e is F8E4M3Fn),
        _ => false,
    }
}

/// Every type of floats has such a number just so.
proof fn lemma_a_small_one(n: Number, e: Element)
    requires
        is_float(e) && is_small_one(n, e),
    ensures
        forall|f: Functions| holds(e, #[trigger] constant_by(f, n, e)),
{
    let (minus, size) = match n {
        Number::Whole { minus, size } => (minus, size),
        Number::Decimal { minus, whole, .. } => (minus, whole),
        _ => (false, 0u64),
    };
    assert forall|f: Functions| holds(e, #[trigger] constant_by(f, n, e)) by {
        reveal(constant_by);
        reveal(constant);
        reveal(holds);
        reveal(is_float);
        if !(n is Infinity) {
            let m = if minus {
                -(size as int)
            } else {
                size as int
            };
            reveal(signed);
            if let Number::Decimal { places, .. } = n {
                lemma_ten(places as nat);
                lemma_zero_over(ten_to(places as nat));
                reveal_with_fuel(ten_to, 1);
                assert(ten_to(0) == 1real);
            }
            assert(constant_by(f, n, e) == ElementValue::Real(m as real));
            reveal(is_short_number);
            reveal(is_short);
            reveal(reach);
            reveal(two_to);
            vstd::arithmetic::power2::lemma2_to64();
            assert(two_to(0) == 1real);
            assert(m as real * 1real == m as real);
            assert(is_short(e, m as real, m, 0));
        }
    }
}

/// The type has the number just so.
pub(crate) fn is_held(n: Number, e: Element) -> (r: bool)
    requires
        is_float(e),
    ensures
        r ==> forall|f: Functions| holds(e, #[trigger] constant_by(f, n, e)),
{
    if let Number::Decimal { minus, whole, part, places, low: false, power } = n {
        if whole <= 9 && places <= 8 && power == places as u64 && matches!(e, Element::F32) {
            return is_whole_in_f32((minus, whole, part, places, power));
        }
    }
    let r = match n {
        Number::Whole { size, .. } => size <= 16,
        Number::Decimal { whole, part, power, .. } => whole <= 16 && part == 0 && power == 0,
        Number::Infinity { .. } => !matches!(e, Element::F8E4M3Fn),
        _ => false,
    };
    proof {
        if r {
            lemma_a_small_one(n, e);
        }
    }
    r
}

/// The decimal is `size` over the power of ten `ten`, and f32 has `size` just so.
proof fn lemma_whole_in_f32(
    (minus, whole, part, places, power): (bool, u64, u64, u32, u64),
    (ten, size): (u64, u64),
)
    requires
        whole <= 9 && places <= 8 && power == places,
        ten as real == ten_to(places as nat) && part < ten,
        size == whole * ten + part && size <= 0x100_0000,
    ensures
        forall|f: Functions|
            holds(
                Element::F32,
                #[trigger] constant_by(
                    f,
                    Number::Decimal { minus, whole, part, places, low: false, power },
                    Element::F32,
                ),
            ),
{
    let n = Number::Decimal { minus, whole, part, places, low: false, power };
    let (w, x, a) = (whole as real, part as real, ten_to(places as nat));
    lemma_ten(places as nat);
    assert((w + x / a) * a == w * a + x) by {
        lemma_real_mul_comm(w + x / a, a);
        lemma_real_distrib(a, w, x / a);
        lemma_real_mul_comm(a, w);
        lemma_real_mul_comm(a, x / a);
        lemma_quotient_times(x, a);
    }
    lemma_product_as_real(whole as int, ten as int);
    assert(size as real == w * a + x);
    let m = if minus {
        -(size as int)
    } else {
        size as int
    };
    assert forall|f: Functions| holds(Element::F32, #[trigger] constant_by(f, n, Element::F32)) by {
        reveal(constant_by);
        reveal(constant);
        reveal(signed);
        reveal(is_float);
        assert(constant_by(f, n, Element::F32) == ElementValue::Real(m as real));
        reveal(holds);
        reveal(is_short_number);
        reveal(is_short);
        reveal(reach);
        reveal(two_to);
        vstd::arithmetic::power2::lemma2_to64();
        assert(two_to(0) == 1real);
        assert(m as real * 1real == m as real);
        assert(is_short(Element::F32, m as real, m, 0));
    }
}

/// `(whole + part / 10^places) * 10^places` is a whole number, and f32 has each one up to `2^24`.
pub(crate) fn is_whole_in_f32(
    (minus, whole, part, places, power): (bool, u64, u64, u32, u64),
) -> (r: bool)
    requires
        whole <= 9 && places <= 8 && power == places,
    ensures
        r ==> forall|f: Functions|
            holds(
                Element::F32,
                #[trigger] constant_by(
                    f,
                    Number::Decimal { minus, whole, part, places, low: false, power },
                    Element::F32,
                ),
            ),
{
    let (mut ten, mut k): (u64, u32) = (1, 0);
    proof {
        reveal_with_fuel(ten_to, 1);
    }
    while k < places
        invariant
            k <= places <= 8 && ten as real == ten_to(k as nat) && ten <= 100_000_000,
            k == 0 ==> ten == 1,
            k == 1 ==> ten == 10,
            k == 2 ==> ten == 100,
            k == 3 ==> ten == 1_000,
            k == 4 ==> ten == 10_000,
            k == 5 ==> ten == 100_000,
            k == 6 ==> ten == 1_000_000,
            k == 7 ==> ten == 10_000_000,
            k == 8 ==> ten == 100_000_000,
        decreases places - k,
    {
        proof {
            reveal_with_fuel(ten_to, 2);
        }
        ten *= 10;
        k += 1;
    }
    if part >= ten {
        return false;
    }
    let size = whole * ten + part;
    if size > 0x100_0000 {
        return false;
    }
    proof {
        lemma_whole_in_f32((minus, whole, part, places, power), (ten, size));
    }
    true
}

pub(crate) proof fn lemma_ten(n: nat)
    ensures
        ten_to(n) > 0real,
    decreases n,
{
    reveal(ten_to);
    if n > 0 {
        lemma_ten((n - 1) as nat);
    }
}

} // verus!
