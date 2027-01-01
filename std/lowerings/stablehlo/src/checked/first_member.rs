//! **A contract without a window**: each port that an operand goes on from counts its members from
//! the first position, so that no point of it stands before the first member. Of such a contract
//! the promise leaves out nothing for places before a window (`numbers_before_first`), and
//! [`no_window`] says so of the contract's own data.
//!
//! What it looks for is one guard of the port's view, `j - PAGE * p - i`: member `j` is place `i`
//! of page `p` or a later one. It is at most `j`, and no point with `j` below 0 meets it.
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*, wire::*};
use coral_plan_schema::data::{ContractWire, OperandWire, VarWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// The term is the member itself, or takes something away for another coordinate.
spec fn falls(t: (i64, VarWire), rank: int) -> bool {
    match t.1 {
        VarWire::Dim(d) => d < rank && if d == 1 {
            t.0 == 1
        } else {
            t.0 <= 0
        },
        _ => false,
    }
}

/// How many of the first `n` terms are the member.
spec fn members_in(ts: Seq<(i64, VarWire)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        members_in(ts, (n - 1) as nat) + if ts[n - 1].1 == VarWire::Dim(1) {
            1int
        } else {
            0
        }
    }
}

/// So many of such terms add at most the member as often as they have it.
proof fn lemma_terms_at_most(ts: Seq<(i64, VarWire)>, args: Args, pt: Point, n: nat)
    requires
        n <= ts.len() && pt.len() >= 2,
        forall|j: int| 0 <= j < ts.len() ==> falls(#[trigger] ts[j], pt.len() as int),
        forall|d: int| 0 <= d < pt.len() && d != 1 ==> 0 <= #[trigger] pt[d],
    ensures
        ({
            let own = ts.map_values(|t: (i64, VarWire)| (t.0 as int, read_var(t.1)));
            sum_terms(args, pt, own, n) matches Some(v) && v <= members_in(ts, n) * pt[1]
        }),
    decreases n,
{
    let own = ts.map_values(|t: (i64, VarWire)| (t.0 as int, read_var(t.1)));
    if n > 0 {
        let k = (n - 1) as nat;
        lemma_terms_at_most(ts, args, pt, k);
        let t = ts[k as int];
        assert(falls(t, pt.len() as int) && own[k as int] == (t.0 as int, read_var(t.1)));
        let d = match t.1 {
            VarWire::Dim(d) => d,
            _ => 0u64,
        };
        let (a, many) = (t.0 as int, members_in(ts, k));
        assert(var_val(args, pt, read_var(t.1)) == Some(pt[d as int]));
        if d == 1 {
            lemma_mul_is_distributive_add_other_way(pt[1], many, 1);
            lemma_mul_basics(pt[1]);
            assert(a == 1 && (many + 1) * pt[1] == many * pt[1] + pt[1]);
        } else {
            let x = pt[d as int];
            lemma_mul_inequality(a, 0, x);
            lemma_mul_basics(x);
            assert(a * x <= 0);
        }
    } else {
        lemma_mul_basics(pt[1]);
    }
}

/// Whether guard `i` of the view is at most the member, at every point whose other coordinates are
/// 0 or more.
// verus-lint: allow(planted-checks-run): no server asks it: a test asks it of all of Llama's plans
fn is_at_most_the_member(v: &ViewWire, i: usize) -> (r: bool)
    requires
        i < v.guards@.len(),
    ensures
        r ==> at_most_the_member(read_view(*v), i as int),
{
    let (g, rank) = (&v.guards[i], v.rank);
    if rank < 3 || !g.words.is_empty() || !g.linear.stride_terms.is_empty() || g.linear.constant
        > 0 {
        return false;
    }
    let terms = &g.linear.terms;
    let (mut n, mut found) = (0usize, false);
    while n < terms.len()
        invariant
            n <= terms@.len(),
            members_in(terms@, n as nat) == if found {
                1int
            } else {
                0
            },
            forall|j: int| 0 <= j < n ==> falls(#[trigger] terms@[j], rank as int),
        decreases terms@.len() - n,
    {
        let (times, of) = &terms[n];
        let VarWire::Dim(d) = of else {
            return false;
        };
        if *d >= rank || (*d == 1 && (found || *times != 1)) || (*d != 1 && *times > 0) {
            return false;
        }
        if *d == 1 {
            found = true;
        }
        n += 1;
    }
    proof {
        if found {
            let (view, own) = (read_view(*v), read_affine(*g));
            assert(view.rank == rank && view.guards[i as int] == own) by {
                reveal(read_view);
            }
            assert forall|m: Mem, args: Args, pt: Point|
                #![trigger eval_affine(m, args, pt, own)]
                pt.len() == rank && rank >= 3 && (forall|d: int|
                    0 <= d < rank && d != 1 ==> 0 <= #[trigger] pt[d]) implies (eval_affine(
                m,
                args,
                pt,
                own,
            ) matches Some(at) ==> at <= pt[1]) by {
                lemma_terms_at_most(terms@, args, pt, terms@.len());
                reveal_with_fuel(sum_strides, 1);
                reveal_with_fuel(sum_words, 1);
                lemma_mul_basics(pt[1]);
            }
            reveal(at_most_the_member);
        }
    }
    found
}

/// Whether the view has such a guard.
fn starts_at_first(v: &ViewWire) -> (r: bool)
    ensures
        r ==> counts_from_first(read_view(*v)),
{
    let mut n = 0;
    while n < v.guards.len()
        invariant
            n <= v.guards@.len(),
        decreases v.guards@.len() - n,
    {
        if is_at_most_the_member(v, n) {
            proof {
                reveal(read_view);
                assert(at_most_the_member(read_view(*v), n as int));
                reveal(counts_from_first);
            }
            return true;
        }
        n += 1;
    }
    false
}

/// An operand that goes on from a port of the contract goes on from one that starts at the first.
spec fn goes_on_from_first(c: ContractWire, b: int, a: int) -> bool {
    match c.body@[b].args@[a] {
        OperandWire::Extended { init, .. } => init < c.inputs@.len() ==> counts_from_first(
            read_view(c.inputs@[init as int].view),
        ),
        _ => true,
    }
}

/// Whether each operand of node `b` does.
fn node_from_first(c: &ContractWire, b: usize) -> (r: bool)
    requires
        b < c.body@.len(),
    ensures
        r ==> forall|a: int|
            0 <= a < c.body@[b as int].args@.len() ==> #[trigger] goes_on_from_first(
                *c,
                b as int,
                a,
            ),
{
    let args = &c.body[b].args;
    let mut a = 0;
    while a < args.len()
        invariant
            b < c.body@.len() && *args == c.body@[b as int].args && a <= args@.len(),
            forall|k: int| 0 <= k < a ==> #[trigger] goes_on_from_first(*c, b as int, k),
        decreases args@.len() - a,
    {
        if let OperandWire::Extended { init, .. } = &args[a] {
            if *init < c.inputs.len() as u64 && !starts_at_first(&c.inputs[*init as usize].view) {
                return false;
            }
        }
        assert(goes_on_from_first(*c, b as int, a as int));
        a += 1;
    }
    true
}

/// Each port that an operand goes on from starts at the first, once each operand does.
proof fn lemma_ports_from_first(c: ContractWire, p: int)
    requires
        forall|b: int, a: int|
            0 <= b < c.body@.len() && 0 <= a < c.body@[b].args@.len()
                ==> #[trigger] goes_on_from_first(c, b, a),
        0 <= p < read_contract(c).inputs.len() && goes_on_from(read_contract(c), p),
    ensures
        counts_from_first(read_contract(c).inputs[p].view),
{
    reveal(read_operand);
    let k = read_contract(c);
    reveal(goes_on_from);
    reveal(read_contract);
    let (b, a) = choose|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() && (
        #[trigger] k.body[b].args[a] matches Operand::Extended { init, .. } && init == p);
    assert(k.body[b] == read_body_node(c.body@[b]));
    assert(k.body[b].args[a] == read_operand(c.body@[b].args@[a]));
    assert(goes_on_from_first(c, b, a));
    assert(k.inputs[p] == read_port(c.inputs@[p]));
    reveal(read_port);
}

/// **Whether no operand of the contract goes on from a window.** Then the promise asks nothing of
/// places before a first member, in any run and of any item.
pub fn no_window(c: &ContractWire) -> (r: bool)
    ensures
        r ==> forall|cx: CodecEnv, ev: UnitEvent, i: int| #[trigger]
            numbers_before_first(cx, read_contract(*c), ev, i),
{
    let mut b = 0;
    while b < c.body.len()
        invariant
            b <= c.body@.len(),
            forall|k: int, a: int|
                0 <= k < b && 0 <= a < c.body@[k].args@.len() ==> #[trigger] goes_on_from_first(
                    *c,
                    k,
                    a,
                ),
        decreases c.body@.len() - b,
    {
        if !node_from_first(c, b) {
            return false;
        }
        b += 1;
    }
    proof {
        let k = read_contract(*c);
        assert forall|p: int|
            0 <= p < k.inputs.len() && #[trigger] goes_on_from(k, p) implies counts_from_first(
            k.inputs[p].view,
        ) by {
            lemma_ports_from_first(*c, p);
        }
        assert forall|cx: CodecEnv, ev: UnitEvent, i: int| #[trigger]
            numbers_before_first(cx, k, ev, i) by {
            lemma_nothing_asked_without_a_window(cx, k, ev, i);
        }
    }
    true
}

} // verus!
