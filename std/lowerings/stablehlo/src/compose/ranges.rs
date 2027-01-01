//! How far a launch's numbers go, by what its contract asks of them. A contract states both sides
//! of each number that it counts by as facts (`int_pre`), and a sum of such numbers is no more than
//! what its terms are at their farther ends ([`most_said`]). The plan has the same ranges in its
//! frame, but the statement of a unit speaks of the facts alone.
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use coral_plan_schema::data::{AssertWire, LinearWire, VarWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Which end of a range.
#[derive(Clone, Copy)]
enum End {
    Least,
    Most,
}

/// The number does not go past `n` at this end.
spec fn keeps_to(args: Args, p: ParamId, end: End, n: int) -> bool {
    args.ints.contains_key(p) && match end {
        End::Least => n <= args.ints[p],
        End::Most => args.ints[p] <= n,
    }
}

/// The facts say so of each launch where they hold.
#[verifier::opaque]
spec fn said(facts: Seq<MemAssert>, p: ParamId, end: End, n: int) -> bool {
    forall|m: Mem, args: Args| #[trigger] ints_hold(facts, m, args) ==> keeps_to(args, p, end, n)
}

/// What one fact says of this end: `x - n >= 0` or `n - x >= 0`, always.
fn said_by(f: &AssertWire, p: u64, end: End) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> forall|m: Mem, args: Args|
            #![trigger holds(no_codecs(), m, args, IMap::empty(), read_assert(*f), IMap::empty())]
            holds(no_codecs(), m, args, IMap::empty(), read_assert(*f), IMap::empty()) ==> keeps_to(
                args,
                ParamId(p as nat),
                end,
                n as int,
            ),
{
    let (rank, bounds, guards, conclusion) = match f {
        AssertWire::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    let l = &conclusion.linear;
    let always = *rank == 0 && bounds.is_empty() && guards.is_empty();
    if !always || !conclusion.words.is_empty() || !l.stride_terms.is_empty() || l.terms.len() != 1 {
        return None;
    }
    let factor = l.terms[0].0;
    match &l.terms[0].1 {
        VarWire::Param(q) if q.0 == p => {},
        _ => return None,
    }
    let n = match end {
        End::Least if factor == 1 && l.constant > i64::MIN => -l.constant,
        End::Most if factor == -1 => l.constant,
        _ => return None,
    };
    proof {
        lemma_said_by(*f, p, end, n as int);
    }
    Some(n)
}

/// Such a fact keeps the number there.
proof fn lemma_said_by(f: AssertWire, p: u64, end: End, n: int)
    requires
        f matches AssertWire::AllHold { rank, bounds, guards, conclusion: c } && rank == 0
            && bounds@.len() == 0 && guards@.len() == 0 && c.words@.len() == 0
            && c.linear.stride_terms@.len() == 0 && c.linear.terms@.len() == 1 && (
        c.linear.terms@[0].1 matches VarWire::Param(q) && q.0 == p) && match end {
            End::Least => c.linear.terms@[0].0 == 1 && n == -c.linear.constant,
            End::Most => c.linear.terms@[0].0 == -1 && n == c.linear.constant,
        },
    ensures
        forall|m: Mem, args: Args|
            #![trigger holds(no_codecs(), m, args, IMap::empty(), read_assert(f), IMap::empty())]
            holds(no_codecs(), m, args, IMap::empty(), read_assert(f), IMap::empty()) ==> keeps_to(
                args,
                ParamId(p as nat),
                end,
                n,
            ),
{
    assert forall|m: Mem, args: Args|
        #![trigger holds(no_codecs(), m, args, IMap::empty(), read_assert(f), IMap::empty())]
        holds(no_codecs(), m, args, IMap::empty(), read_assert(f), IMap::empty()) implies keeps_to(
        args,
        ParamId(p as nat),
        end,
        n,
    ) by {
        reveal(read_assert);
        if let MemAssert::AllHold { rank, bounds, guards, conclusion } = read_assert(f) {
            let pt: Point = Seq::empty();
            assert(in_box(args, pt, rank, bounds));
            assert(guards_hold(m, args, pt, guards));
            assert(eval_affine(m, args, pt, conclusion) matches Some(c) && c >= 0);
            let only = conclusion.linear.terms[0];
            assert(only.1 == Var::Param(ParamId(p as nat)));
            reveal_with_fuel(sum_terms, 2);
            reveal_with_fuel(sum_strides, 1);
            reveal_with_fuel(sum_words, 1);
        }
    }
}

/// What the facts say of this end of number `p`.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn end_of(facts: &Vec<AssertWire>, p: u64, end: End) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> said(read_asserts(facts@), ParamId(p as nat), end, n as int),
{
    let mut i = 0;
    while i < facts.len()
        invariant
            i <= facts.len(),
        decreases facts.len() - i,
    {
        if let Some(n) = said_by(&facts[i], p, end) {
            proof {
                let all = read_asserts(facts@);
                reveal(said);
                assert forall|m: Mem, args: Args| #[trigger]
                    ints_hold(all, m, args) implies keeps_to(
                    args,
                    ParamId(p as nat),
                    end,
                    n as int,
                ) by {
                    assert(all[i as int] == read_assert(facts@[i as int]));
                }
            }
            return Some(n);
        }
        i += 1;
    }
    None
}

/// **In each launch where the facts hold, the sum has a value, and it is no more than `most`.**
#[verifier::opaque]
pub(crate) open spec fn at_most(facts: Seq<MemAssert>, l: Linear, most: int) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger]
        ints_hold(facts, m, args) ==> ((#[trigger] eval_linear(args, pt, l)) matches Some(n) && n
            <= most)
}

/// The most that one term is, by the facts.
fn most_of_term(facts: &Vec<AssertWire>, n: i64, of: &VarWire) -> (r: Option<i64>)
    ensures
        r matches Some(most) ==> forall|m: Mem, args: Args, pt: Point|
            #![trigger ints_hold(read_asserts(facts@), m, args), var_val(args, pt, read_var(*of))]
            ints_hold(read_asserts(facts@), m, args) ==> (var_val(
                args,
                pt,
                read_var(*of),
            ) matches Some(v) && n * v <= most),
{
    let VarWire::Param(p) = of else {
        return None;
    };
    let end = if n < 0 {
        End::Least
    } else {
        End::Most
    };
    let far = end_of(facts, p.0, end)?;
    let most = n.checked_mul(far)?;
    proof {
        reveal(said);
        assert forall|m: Mem, args: Args, pt: Point|
            #![trigger ints_hold(read_asserts(facts@), m, args), var_val(args, pt, read_var(*of))]
            ints_hold(read_asserts(facts@), m, args) implies (var_val(
            args,
            pt,
            read_var(*of),
        ) matches Some(v) && n * v <= most) by {
            let v = args.ints[ParamId(p.0 as nat)];
            assert(keeps_to(args, ParamId(p.0 as nat), end, far as int));
            lemma_mul_is_commutative(n as int, v);
            lemma_mul_is_commutative(n as int, far as int);
            if n < 0 {
                lemma_mul_inequality(far as int, v, -n);
                lemma_mul_unary_negation(far as int, n as int);
                lemma_mul_unary_negation(v, n as int);
            } else {
                lemma_mul_inequality(v, far as int, n as int);
            }
        }
    }
    Some(most)
}

/// The most that a sum of a launch's numbers is, by the facts; none where they do not say it.
pub(crate) fn most_said(facts: &Vec<AssertWire>, l: &LinearWire) -> (r: Option<i64>)
    ensures
        r matches Some(most) ==> at_most(read_asserts(facts@), read_linear(*l), most as int),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut most = l.constant;
    let mut i = 0;
    let ghost (all, ts) = (read_asserts(facts@), read_linear(*l).terms);
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            all == read_asserts(facts@),
            ts == read_linear(*l).terms,
            ts.len() == l.terms.len(),
            forall|m: Mem, args: Args, pt: Point|
                #![trigger ints_hold(all, m, args), sum_terms(args, pt, ts, i as nat)]
                ints_hold(all, m, args) ==> (sum_terms(args, pt, ts, i as nat) matches Some(x)
                    && l.constant + x <= most),
        decreases l.terms.len() - i,
    {
        let n = l.terms[i].0;
        let ghost was = most;
        let more = most_of_term(facts, n, &l.terms[i].1)?;
        most = most.checked_add(more)?;
        proof {
            assert(ts[i as int] == (n as int, read_var(l.terms@[i as int].1)));
            assert forall|m: Mem, args: Args, pt: Point|
                #![trigger ints_hold(all, m, args), sum_terms(args, pt, ts, (i + 1) as nat)]
                ints_hold(all, m, args) implies (sum_terms(
                args,
                pt,
                ts,
                (i + 1) as nat,
            ) matches Some(x) && l.constant + x <= most) by {
                assert(sum_terms(args, pt, ts, i as nat) matches Some(x) && l.constant + x <= was);
                assert(var_val(args, pt, ts[i as int].1) matches Some(v) && n * v <= more);
            }
        }
        i += 1;
    }
    proof {
        reveal(at_most);
        reveal_with_fuel(sum_strides, 1);
    }
    Some(most)
}

} // verus!
