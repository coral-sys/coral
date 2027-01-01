//! Rule::Contract, the outputs: **each byte of each output of every contract that a plan uses is
//! one that some event of the contract may write** (`outputs_in_writes`). A contract says "this
//! output holds the result" of bytes in memory. If no event may write them, no kernel can keep the
//! contract, and the trusted row about kernels would be false of it. The tester refuses such a
//! kernel on a card; this refuses the plan.
//!
//! A write is read in the memory that its event starts in, an output in the memory after the last
//! event, as the core reads them.
//!
//! No kind of contract is left out. A copy passes **by its form**, which `copy::check_copies` has
//! asked already: each output is its port moved with the block that is copied. Of any other
//! contract each cell of each output is judged alone, against each write view of each event:
//! - **by the write's form** (`check_cell_in_write_view`): the cell is one of the write units, each
//!   guard of the write is one of the output's, and each bound of the output is at most the
//!   write's;
//! - **under other names** (`places::check_cell_placed`): the same place, its coordinates named
//!   otherwise and its terms in any order. Index words that pick the place are the same ones, each
//!   read at the same index. A guard of the write is one of the output's or the sum of two
//!   (`places::guards`);
//! - **in one run** (`places::check_cell_in_run`): the write fills bytes without a gap, as a block
//!   or as rows of which each begins where the one before it ends, and the cell lies in them.
//!
//! One bound is at most another by the parameters' ranges in the plan, narrowed by what the events
//! ask at their start (`narrow_param_ranges`): the live rows, against the rows that the launch was
//! captured at. Facts that contradict each other narrow nothing.
//!
//! It says what an event **may** write. It does not promise that the bytes are written: that is
//! trusted of the kernel's declaration.
//!
//! **It can refuse a contract that a kernel could keep**, by its name. The kinds that are known
//! (the tests `right_contracts_that_are_refused` and `rows_that_a_word_picks` have an example of
//! each but the rows with a gap):
//! - rows that only a fact about two parameters bounds, such as "the live rows are at most the
//!   written ones";
//! - a write with a guard that is neither one of the output's nor the sum of two, though it always
//!   holds;
//! - one output that several writes fill;
//! - a write with one coordinate more, whose bound can be 0 where the output has no row either;
//! - rows with a gap that are put out in another form, and a row that an index word picks and the
//!   output splits.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use {
    crate::copy::meets::stored::lemma_copy_unit_outputs,
    crate::copy::{copies_ok, is_copy},
    crate::devices::{lemma_contract_den, lemma_unit_contract, lemma_view_den},
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_param, lemma_bounds_unit},
    coral_plan_ir::facts::lemma_event_den,
    coral_plan_analysis::inside::lemma_frame_params,
    coral_plan_analysis::ranges::{params_in, within},
    coral_plan_analysis::room::grown,
    coral_theorems::execution::memory::frame_proof::{lemma_cells_at_agree, lemma_guards_agree},
    coral_spec::execution::plan_verifier::{args_ok, contract_of, Deployment},
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::{View, *},
    vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_unary_negation},
};
use crate::copy::host::check_host_writer;
use crate::copy::check_names_peer;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::{affine_eq, cell_eq, linear_eq};
use coral_plan_analysis::ranges::Ivl;
use coral_plan_analysis::room::{add_linear, room_left, zero_room};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

pub mod of_unit;
mod places;

verus! {

// ---------------------------------------------------------------- The statement
/// The integer facts that each event asks for hold at that event's own start, `at[j]`.
// verus-lint: allow(no-new-open-spec): opaque; the condition of this check's statement, in the core's words
#[verifier::opaque]
pub open spec fn start_facts_hold(k: KernelContract, args: Args, at: Seq<Mem>) -> bool {
    at.len() == k.events.len() && forall|j: int|
        0 <= j < k.events.len() ==> ints_hold(#[trigger] k.events[j].int_pre, at[j], args)
}

/// Each index word that an output's view reads is at every event's start what it is at the end.
// verus-lint: allow(no-new-open-spec): opaque; the condition of this check's statement, in the core's words
#[verifier::opaque]
pub open spec fn output_words_kept(k: KernelContract, args: Args, at: Seq<Mem>, end: Mem) -> bool {
    forall|j: int, o: int|
        #![trigger at[j], k.outputs[o]]
        0 <= j < at.len() && 0 <= o < k.outputs.len() ==> agree_on(
            at[j],
            end,
            view_index_words(args, k.outputs[o].view),
        )
}

/// Some event may write byte `x`, from the memory that it starts in.
// verus-lint: allow(no-new-open-spec): opaque; the statement of this check, in the core's words
#[verifier::opaque]
pub open spec fn byte_may_be_written(k: KernelContract, args: Args, at: Seq<Mem>, x: Addr) -> bool {
    exists|j: int|
        0 <= j < k.events.len() && #[trigger] views_write_bytes(
            at[j],
            args,
            k.events[j].writes,
        ).contains(x)
}

/// **Each byte of each output, read at the end, is one that some event may write.**
// verus-lint: allow(no-new-open-spec): opaque; the statement of this check, in the core's words
#[verifier::opaque]
pub open spec fn output_bytes_covered_by_writes(
    k: KernelContract,
    args: Args,
    at: Seq<Mem>,
    end: Mem,
) -> bool {
    forall|o: int, pt: Point, x: Addr|
        0 <= o < k.outputs.len() && #[trigger] point_ok(end, args, k.outputs[o].view, pt)
            && #[trigger] cells_bytes(end, args, pt, k.outputs[o].view.cells).contains(x)
            ==> byte_may_be_written(k, args, at, x)
}

/// **Each byte of each output of every contract that a plan uses is one that some event may
/// write**, at every argument that the plan admits, where each event's facts hold when it starts
/// and no index word of the output changes on the way. "May write" is no promise that the bytes are
/// written: that is trusted of the kernel's declaration. `of_unit` says it of the runs of a unit.
// verus-lint: allow(no-new-open-spec): opaque; the conclusion of this check, which `verify_plan` hands on
#[verifier::opaque]
pub open spec fn outputs_in_writes(d: Deployment) -> bool {
    forall|q: nat, u: int, args: Args, at: Seq<Mem>, end: Mem|
        #![trigger args_ok(d, q, args), start_facts_hold(contract_of(d, q, u), args, at), output_words_kept(contract_of(d, q, u), args, at, end)]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && args_ok(d, q, args)
            && start_facts_hold(contract_of(d, q, u), args, at) && output_words_kept(
            contract_of(d, q, u),
            args,
            at,
            end,
        ) ==> output_bytes_covered_by_writes(contract_of(d, q, u), args, at, end)
}

// ---------------------------------------------------------------- The parameters, by the start
// facts
/// The parameters lie from `lo` to `hi`, by index.
#[verifier::opaque]
spec fn between(args: Args, lo: Seq<i64>, hi: Seq<i64>) -> bool {
    forall|p: int| 0 <= p < lo.len() ==> lo[p] <= #[trigger] args.ints[ParamId(p as nat)] <= hi[p]
}

/// The integer fact `a` holds at `m`, as `ints_hold` asks each.
spec fn fact_holds(a: AssertData, m: Mem, args: Args) -> bool {
    !(a.den() is Stores) && holds(no_codecs(), m, args, IMap::empty(), a.den(), IMap::empty())
}

/// Fact `a` is `c + s * p >= 0` for a parameter `p` alone.
spec fn of_one_param(a: AssertData) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds@.len()
        == 0 && guards@.len() == 0 && conclusion.words@.len() == 0
        && conclusion.linear.stride_terms@.len() == 0 && conclusion.linear.terms@.len() == 1
        && conclusion.linear.terms@[0].1 is Param
}

/// What such a fact says of its parameter, at every memory where it holds.
proof fn lemma_fact_range(a: AssertData, args: Args, m: Mem)
    requires
        of_one_param(a) && fact_holds(a, m, args),
    ensures
        ({
            let l = a->AllHold_conclusion.linear;
            let p = ParamId(l.terms@[0].1->Param_0.0 as nat);
            args.ints.contains_key(p) && l.constant + l.terms@[0].0 * args.ints[p] >= 0
        }),
{
    let c = a->AllHold_conclusion;
    let at: Point = Seq::empty();
    assert(a.den() == (MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: c.den(),
    })) by {
        reveal(AssertData::den);
        assert(linears_den(a->AllHold_bounds@) =~= Seq::<Linear>::empty());
        assert(affines_den(a->AllHold_guards@) =~= Seq::<Affine>::empty());
    }
    let f = a.den();
    assert(in_box(args, at, f->AllHold_rank, f->AllHold_bounds));
    assert(guards_hold(m, args, at, f->AllHold_guards));
    assert(eval_affine(m, args, at, c.den()) matches Some(v) && v >= 0);
    assert(c.den().words.len() == 0);
    let l = c.linear;
    reveal_with_fuel(sum_terms, 2);
    assert(l.den().terms.len() == 1 && l.den().terms[0] == (
        l.terms@[0].0 as int,
        l.terms@[0].1.den(),
    ));
    assert(l.den().stride_terms.len() == 0);
}

/// Narrows the ends of the parameter that fact `a` bounds, if it bounds one alone.
fn narrow_by_fact(a: &AssertData, lo: &mut Vec<i64>, hi: &mut Vec<i64>)
    requires
        old(lo)@.len() == old(hi)@.len(),
    ensures
        final(lo)@.len() == old(lo)@.len() && final(hi)@.len() == old(hi)@.len(),
        forall|args: Args, m: Mem|
            #![trigger between(args, old(lo)@, old(hi)@), fact_holds(*a, m, args)]
            between(args, old(lo)@, old(hi)@) && fact_holds(*a, m, args) ==> between(
                args,
                final(lo)@,
                final(hi)@,
            ),
{
    let l = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let l = &conclusion.linear;
            if *rank != 0 || !bounds.is_empty() || !guards.is_empty()
                || !conclusion.words.is_empty() || !l.stride_terms.is_empty() || l.terms.len()
                != 1 {
                return;
            }
            l
        },
        _ => return,
    };
    let p = match l.terms[0].1 {
        VarData::Param(p) => p.0,
        _ => return,
    };
    if p >= lo.len() as u64 {
        return;
    }
    let p = p as usize;
    let c = l.constant;
    let ghost (lo0, hi0) = (lo@, hi@);
    if l.terms[0].0 == -1 {
        let top = c;
        if top < hi[p] {
            hi.set(p, top);
        }
    } else if l.terms[0].0 == 1 && c != i64::MIN {
        let least = -c;
        if least > lo[p] {
            lo.set(p, least);
        }
    }
    proof {
        assert forall|args: Args, m: Mem|
            #![trigger between(args, lo0, hi0), fact_holds(*a, m, args)]
            between(args, lo0, hi0) && fact_holds(*a, m, args) implies between(args, lo@, hi@) by {
            lemma_fact_range(*a, args, m);
            reveal(between);
            let i = p as int;
            let (s, v) = (l.terms@[0].0 as int, args.ints[ParamId(i as nat)]);
            lemma_mul_basics(v);
            lemma_mul_unary_negation(1, v);
            assert((s == -1 ==> s * v == -v) && (s == 1 ==> s * v == v));
            assert(lo0[i] <= v <= hi0[i]);
        }
    }
}

/// The parameters lie from `lo` to `hi` wherever they lie in `ps` and `k`'s start facts hold.
#[verifier::opaque]
spec fn collected(ps: Seq<Ivl>, k: ContractData, lo: Seq<i64>, hi: Seq<i64>) -> bool {
    &&& lo.len() == ps.len() && hi.len() == ps.len()
    &&& forall|args: Args, at: Seq<Mem>|
        #![trigger params_in(args, ps), start_facts_hold(k.den(), args, at)]
        params_in(args, ps) && start_facts_hold(k.den(), args, at) ==> between(args, lo, hi)
}

/// Before any fact: the ranges themselves.
proof fn lemma_collected_none(ps: Seq<Ivl>, k: ContractData, lo: Seq<i64>, hi: Seq<i64>)
    requires
        lo.len() == ps.len() && hi.len() == ps.len(),
        forall|x: int| 0 <= x < ps.len() ==> #[trigger] lo[x] == ps[x].0 && hi[x] == ps[x].1,
    ensures
        collected(ps, k, lo, hi),
{
    reveal(collected);
    reveal(params_in);
    reveal(between);
    assert forall|args: Args, at: Seq<Mem>|
        #![trigger params_in(args, ps), start_facts_hold(k.den(), args, at)]
        params_in(args, ps) && start_facts_hold(k.den(), args, at) implies between(
        args,
        lo,
        hi,
    ) by {
        assert forall|p: int| 0 <= p < lo.len() implies lo[p] <= #[trigger] args.ints[ParamId(
            p as nat,
        )] <= hi[p] by {
            assert(lo[p] == ps[p].0 && within(args.ints[ParamId(p as nat)], ps[p]));
        }
    }
}

/// One fact more: fact `x` of event `j`.
proof fn lemma_collected_one(
    ps: Seq<Ivl>,
    k: ContractData,
    at: (int, int),
    old: (Seq<i64>, Seq<i64>),
    new: (Seq<i64>, Seq<i64>),
)
    requires
        collected(ps, k, old.0, old.1) && new.0.len() == old.0.len() && new.1.len() == old.1.len(),
        0 <= at.0 < k.events@.len() && 0 <= at.1 < k.events@[at.0].int_pre@.len(),
        forall|args: Args, m: Mem|
            #![trigger between(args, old.0, old.1), fact_holds(k.events@[at.0].int_pre@[at.1], m, args)]
            between(args, old.0, old.1) && fact_holds(k.events@[at.0].int_pre@[at.1], m, args)
                ==> between(args, new.0, new.1),
    ensures
        collected(ps, k, new.0, new.1),
{
    reveal(collected);
    let (e, a) = (k.events@[at.0], k.events@[at.0].int_pre@[at.1]);
    lemma_contract_den(k);
    lemma_event_den(e);
    assert forall|args: Args, ms: Seq<Mem>|
        #![trigger params_in(args, ps), start_facts_hold(k.den(), args, ms)]
        params_in(args, ps) && start_facts_hold(k.den(), args, ms) implies between(
        args,
        new.0,
        new.1,
    ) by {
        reveal(start_facts_hold);
        assert(ints_hold(k.den().events[at.0].int_pre, ms[at.0], args));
        assert(e.den().int_pre[at.1] == a.den());
        assert(fact_holds(a, ms[at.0], args));
    }
}

/// `ns` holds the parameters wherever `ps` does and `k`'s start facts hold, and none of its ranges
/// is empty.
#[verifier::opaque]
spec fn tightens(ps: Seq<Ivl>, k: ContractData, ns: Seq<Ivl>) -> bool {
    &&& ns.len() == ps.len() && forall|p: int| 0 <= p < ns.len() ==> (#[trigger] ns[p]).0 <= ns[p].1
    &&& forall|args: Args, at: Seq<Mem>|
        #![trigger params_in(args, ps), start_facts_hold(k.den(), args, at)]
        params_in(args, ps) && start_facts_hold(k.den(), args, at) ==> params_in(args, ns)
}

/// The parameters' ranges `ps`, narrowed by the facts that `k`'s events ask at their start. All
/// facts are collected first, so their order cannot matter; a parameter that they leave no value
/// keeps its range.
fn narrow_param_ranges(ps: &Vec<Ivl>, k: &ContractData, steps: &mut u64) -> (ns: Vec<Ivl>)
    requires
        forall|p: int| 0 <= p < ps@.len() ==> (#[trigger] ps@[p]).0 <= ps@[p].1,
    ensures
        tightens(ps@, *k, ns@),
{
    let mut lo: Vec<i64> = Vec::new();
    let mut hi: Vec<i64> = Vec::new();
    let mut p: usize = 0;
    while p < ps.len()
        invariant
            p <= ps@.len() && lo@.len() == p && hi@.len() == p,
            forall|x: int| 0 <= x < p ==> #[trigger] lo@[x] == ps@[x].0 && hi@[x] == ps@[x].1,
        decreases ps@.len() - p,
    {
        lo.push(ps[p].0);
        hi.push(ps[p].1);
        p += 1;
    }
    proof {
        lemma_collected_none(ps@, *k, lo@, hi@);
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            collected(ps@, *k, lo@, hi@) && lo@.len() == ps@.len() && hi@.len() == ps@.len(),
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        let mut x: usize = 0;
        while x < e.int_pre.len()
            invariant
                j < k.events@.len() && *e == k.events@[j as int],
                collected(ps@, *k, lo@, hi@) && lo@.len() == ps@.len() && hi@.len() == ps@.len(),
            decreases e.int_pre@.len() - x,
        {
            count(steps, 1);
            let ghost was = (lo@, hi@);
            narrow_by_fact(&e.int_pre[x], &mut lo, &mut hi);
            proof {
                lemma_collected_one(ps@, *k, (j as int, x as int), was, (lo@, hi@));
            }
            x += 1;
        }
        j += 1;
    }
    let mut ns: Vec<Ivl> = Vec::new();
    let mut p: usize = 0;
    while p < ps.len()
        invariant
            p <= ps@.len() && ns@.len() == p && lo@.len() == ps@.len() && hi@.len() == ps@.len(),
            forall|x: int| 0 <= x < ps@.len() ==> (#[trigger] ps@[x]).0 <= ps@[x].1,
            forall|x: int|
                0 <= x < p ==> (#[trigger] ns@[x]).0 <= ns@[x].1 && (ns@[x] == ps@[x] || ns@[x] == (
                    lo@[x],
                    hi@[x],
                )),
        decreases ps@.len() - p,
    {
        ns.push(
            if lo[p] <= hi[p] {
                (lo[p], hi[p])
            } else {
                ps[p]
            },
        );
        p += 1;
    }
    proof {
        lemma_committed(ps@, *k, (lo@, hi@), ns@);
    }
    ns
}

/// The parameters lie from `lo` to `hi` wherever they lie in `ps` and the facts `pre` hold.
#[verifier::opaque]
spec fn kept(ps: Seq<Ivl>, pre: Seq<AssertData>, lo: Seq<i64>, hi: Seq<i64>) -> bool {
    forall|args: Args, m: Mem|
        #![trigger params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args) ==> between(args, lo, hi)
}

/// One fact more: fact `x` of `pre`.
proof fn lemma_kept_one(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    x: int,
    old: (Seq<i64>, Seq<i64>),
    new: (Seq<i64>, Seq<i64>),
)
    requires
        kept(ps, pre, old.0, old.1),
        0 <= x < pre.len(),
        forall|args: Args, m: Mem|
            #![trigger between(args, old.0, old.1), fact_holds(pre[x], m, args)]
            between(args, old.0, old.1) && fact_holds(pre[x], m, args) ==> between(
                args,
                new.0,
                new.1,
            ),
    ensures
        kept(ps, pre, new.0, new.1),
{
    reveal(kept);
    assert forall|args: Args, m: Mem|
        #![trigger params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args) implies between(
        args,
        new.0,
        new.1,
    ) by {
        assert(asserts_den(pre)[x] == pre[x].den());
        assert(fact_holds(pre[x], m, args));
    }
}

/// The ends of the ranges `ps`: the least of each, and the most.
fn ends_of(ps: &Vec<Ivl>) -> (r: (Vec<i64>, Vec<i64>))
    ensures
        r.0@.len() == ps@.len() && r.1@.len() == ps@.len(),
        forall|x: int| 0 <= x < ps@.len() ==> #[trigger] r.0@[x] == ps@[x].0,
        forall|x: int| 0 <= x < ps@.len() ==> #[trigger] r.1@[x] == ps@[x].1,
{
    let mut lo: Vec<i64> = Vec::new();
    let mut hi: Vec<i64> = Vec::new();
    let mut p: usize = 0;
    while p < ps.len()
        invariant
            p <= ps@.len() && lo@.len() == p && hi@.len() == p,
            forall|x: int| 0 <= x < p ==> #[trigger] lo@[x] == ps@[x].0,
            forall|x: int| 0 <= x < p ==> #[trigger] hi@[x] == ps@[x].1,
        decreases ps@.len() - p,
    {
        lo.push(ps[p].0);
        hi.push(ps[p].1);
        p += 1;
    }
    (lo, hi)
}

/// The ranges `ps`, narrowed by the facts `pre`: they hold the parameters at every memory in which
/// these facts hold. Facts that contradict each other leave an empty range, for no parameters are
/// there.
pub fn narrow_by_facts(ps: &Vec<Ivl>, pre: &Vec<AssertData>) -> (ns: Vec<Ivl>)
    ensures
        ns@.len() == ps@.len(),
        forall|args: Args, m: Mem|
            #![trigger params_in(args, ps@), ints_hold(asserts_den(pre@), m, args)]
            params_in(args, ps@) && ints_hold(asserts_den(pre@), m, args) ==> params_in(args, ns@),
{
    let (mut lo, mut hi) = ends_of(ps);
    proof {
        lemma_ends_hold(ps@, lo@, hi@);
        assert(kept(ps@, pre@, lo@, hi@)) by {
            reveal(kept);
        }
    }
    let mut x: usize = 0;
    while x < pre.len()
        invariant
            lo@.len() == ps@.len() && hi@.len() == ps@.len(),
            kept(ps@, pre@, lo@, hi@),
        decreases pre@.len() - x,
    {
        let ghost was = (lo@, hi@);
        narrow_by_fact(&pre[x], &mut lo, &mut hi);
        proof {
            lemma_kept_one(ps@, pre@, x as int, was, (lo@, hi@));
        }
        x += 1;
    }
    let mut ns: Vec<Ivl> = Vec::new();
    let mut p: usize = 0;
    while p < lo.len()
        invariant
            p <= lo@.len() && ns@.len() == p && lo@.len() == hi@.len(),
            forall|x: int| 0 <= x < p ==> #[trigger] ns@[x] == (lo@[x], hi@[x]),
        decreases lo@.len() - p,
    {
        ns.push((lo[p], hi[p]));
        p += 1;
    }
    proof {
        lemma_kept_ranges(ps@, pre@, lo@, hi@, ns@);
    }
    ns
}

/// The ranges with the ends `lo` and `hi`.
proof fn lemma_kept_ranges(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    lo: Seq<i64>,
    hi: Seq<i64>,
    ns: Seq<Ivl>,
)
    requires
        kept(ps, pre, lo, hi),
        lo.len() == ps.len() && hi.len() == ps.len() && ns.len() == ps.len(),
        forall|x: int| 0 <= x < ns.len() ==> #[trigger] ns[x] == (lo[x], hi[x]),
    ensures
        forall|args: Args, m: Mem|
            #![trigger params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
            params_in(args, ps) && ints_hold(asserts_den(pre), m, args) ==> params_in(args, ns),
{
    reveal(kept);
    assert forall|args: Args, m: Mem|
        #![trigger params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args) implies params_in(args, ns) by {
        lemma_within_ends(args, ps, lo, hi, ns);
    }
}

/// The ends of the ranges hold what the ranges hold.
proof fn lemma_ends_hold(ps: Seq<Ivl>, lo: Seq<i64>, hi: Seq<i64>)
    requires
        lo.len() == ps.len() && hi.len() == ps.len(),
        forall|x: int| 0 <= x < ps.len() ==> #[trigger] lo[x] == ps[x].0,
        forall|x: int| 0 <= x < ps.len() ==> #[trigger] hi[x] == ps[x].1,
    ensures
        forall|args: Args| #[trigger] params_in(args, ps) ==> between(args, lo, hi),
{
    reveal(params_in);
    reveal(between);
    assert forall|args: Args| #[trigger] params_in(args, ps) implies between(args, lo, hi) by {
        assert forall|p: int| 0 <= p < lo.len() implies lo[p] <= #[trigger] args.ints[ParamId(
            p as nat,
        )] <= hi[p] by {
            assert(within(args.ints[ParamId(p as nat)], ps[p]));
            assert(lo[p] == ps[p].0 && hi[p] == ps[p].1);
        }
    }
}

/// Parameters that are there and lie between the ends lie in the ranges with these ends.
proof fn lemma_within_ends(args: Args, ps: Seq<Ivl>, lo: Seq<i64>, hi: Seq<i64>, ns: Seq<Ivl>)
    requires
        params_in(args, ps) && between(args, lo, hi),
        lo.len() == ps.len() && hi.len() == ps.len() && ns.len() == ps.len(),
        forall|x: int| 0 <= x < ns.len() ==> #[trigger] ns[x] == (lo[x], hi[x]),
    ensures
        params_in(args, ns),
{
    reveal(params_in);
    reveal(between);
    // Two facts, one trigger each: the goal's first clause does not mention `ns[p]`.
    assert forall|p: int| 0 <= p < ns.len() implies #[trigger] args.ints.contains_key(
        ParamId(p as nat),
    ) by {
        assert(within(args.ints[ParamId(p as nat)], ps[p]));
    }
    assert forall|p: int| 0 <= p < ns.len() implies args.ints.contains_key(ParamId(p as nat))
        && within(args.ints[ParamId(p as nat)], #[trigger] ns[p]) by {
        assert(within(args.ints[ParamId(p as nat)], ps[p]));
        assert(lo[p] <= args.ints[ParamId(p as nat)] <= hi[p]);
    }
}

/// Each parameter takes its range or what the facts leave of it.
proof fn lemma_committed(ps: Seq<Ivl>, k: ContractData, ends: (Seq<i64>, Seq<i64>), ns: Seq<Ivl>)
    requires
        collected(ps, k, ends.0, ends.1) && ns.len() == ps.len(),
        forall|x: int|
            0 <= x < ns.len() ==> (#[trigger] ns[x]).0 <= ns[x].1 && (ns[x] == ps[x] || ns[x] == (
                ends.0[x],
                ends.1[x],
            )),
    ensures
        tightens(ps, k, ns),
{
    reveal(collected);
    reveal(tightens);
    assert forall|args: Args, at: Seq<Mem>|
        #![trigger params_in(args, ps), start_facts_hold(k.den(), args, at)]
        params_in(args, ps) && start_facts_hold(k.den(), args, at) implies params_in(args, ns) by {
        assert(between(args, ends.0, ends.1));
        reveal(between);
        reveal(params_in);
        // Two facts, one trigger each: the goal's first clause does not mention `ns[p]`.
        assert forall|p: int| 0 <= p < ns.len() implies #[trigger] args.ints.contains_key(
            ParamId(p as nat),
        ) by {
            assert(within(args.ints[ParamId(p as nat)], ps[p]));
        }
        assert forall|p: int| 0 <= p < ns.len() implies args.ints.contains_key(ParamId(p as nat))
            && within(args.ints[ParamId(p as nat)], #[trigger] ns[p]) by {
            assert(within(args.ints[ParamId(p as nat)], ps[p]));
            assert(ends.0[p] <= args.ints[ParamId(p as nat)] <= ends.1[p]);
        }
    }
}

// ---------------------------------------------------------------- One bound inside another
/// `a` has a value at any point and `b` at any other, and the first is at most the second, at every
/// argument in `ns`.
#[verifier::opaque]
spec fn never_less(ns: Seq<Ivl>, a: Linear, b: Linear) -> bool {
    forall|args: Args, p: Point, q: Point|
        #![trigger eval_linear(args, p, a), eval_linear(args, q, b), params_in(args, ns)]
        params_in(args, ns) ==> (eval_linear(args, p, a) matches Some(x) && eval_linear(
            args,
            q,
            b,
        ) matches Some(y) && x <= y)
}

/// `never_less`, soundly: both must read parameters alone.
fn check_never_less(ns: &Vec<Ivl>, a: &LinearData, b: &LinearData) -> (ok: bool)
    ensures
        ok ==> never_less(ns@, a.den(), b.den()),
{
    let mut r = zero_room(ns.len());
    let ghost r0 = r;
    if !add_linear(&mut r, b, 1, ns) {
        return false;
    }
    let ghost r1 = r;
    if !add_linear(&mut r, a, -1, ns) || !room_left(&r, ns) {
        return false;
    }
    proof {
        reveal(never_less);
        reveal(grown);
        let (x, y) = (a.den(), b.den());
        assert forall|args: Args, p: Point, q: Point|
            #![trigger eval_linear(args, p, x), eval_linear(args, q, y), params_in(args, ns@)]
            params_in(args, ns@) implies (eval_linear(args, p, x) matches Some(v) && eval_linear(
            args,
            q,
            y,
        ) matches Some(w) && v <= w) by {
            assert(eval_linear(args, q, y) is Some && r1.val(args) == r0.val(args) + 1
                * eval_linear(args, q, y)->Some_0);
            assert(eval_linear(args, p, x) is Some && r.val(args) == r1.val(args) + (-1)
                * eval_linear(args, p, x)->Some_0);
        }
    }
    true
}

/// `l` is a number.
spec fn number(l: LinearData) -> bool {
    l.terms@.len() == 0 && l.stride_terms@.len() == 0
}

/// `number`, decided.
fn check_is_number(l: &LinearData) -> (r: bool)
    ensures
        r == number(*l),
{
    l.terms.is_empty() && l.stride_terms.is_empty()
}

/// Bound `a` of an output is the term `b`, or at most `b` at every argument in `ns`.
spec fn bound_within(ns: Seq<Ivl>, a: LinearData, b: LinearData) -> bool {
    ||| a.den() == b.den()
    ||| number(a) && number(b) && a.constant <= b.constant
    ||| never_less(ns, a.den(), b.den())
}

/// `bound_within`, decided. The same term may read coordinates, so this is asked only where both
/// bounds are read at one point.
fn check_bound_within(ns: &Vec<Ivl>, a: &LinearData, b: &LinearData) -> (ok: bool)
    ensures
        ok ==> bound_within(ns@, *a, *b),
{
    if linear_eq(a, b) {
        return true;
    }
    if check_is_number(a) && check_is_number(b) {
        return a.constant <= b.constant;
    }
    check_never_less(ns, a, b)
}

/// So at one point the output's bound is at most the write's.
proof fn lemma_bound(ns: Seq<Ivl>, a: LinearData, b: LinearData, args: Args, pt: Point)
    requires
        bound_within(ns, a, b) && params_in(args, ns),
    ensures
        eval_linear(args, pt, a.den()) matches Some(v) ==> (eval_linear(
            args,
            pt,
            b.den(),
        ) matches Some(n) && v <= n),
{
    reveal(never_less);
    if number(a) && number(b) {
        assert(a.den().terms.len() == 0 && a.den().stride_terms.len() == 0);
        assert(b.den().terms.len() == 0 && b.den().stride_terms.len() == 0);
    }
}

// ---------------------------------------------------------------- One cell of an output in one
// write
/// **Write view `w` writes cell `c` of output view `o`**: each byte that the cell has at a point of
/// `o` in the memory `end`, a write through `w` may store from the memory `m`, at every argument in
/// `ns`, if no index word of `o` differs between the two memories.
#[verifier::opaque]
spec fn lies_in(ns: Seq<Ivl>, o: ViewData, c: CellData, w: ViewData) -> bool {
    forall|args: Args, m: Mem, end: Mem, pt: Point, x: Addr|
        #![trigger params_in(args, ns), agree_on(m, end, view_index_words(args, o.den())), point_ok(end, args, o.den(), pt), cell_bytes(end, args, pt, c.den()).contains(x)]
        params_in(args, ns) && agree_on(m, end, view_index_words(args, o.den())) && point_ok(
            end,
            args,
            o.den(),
            pt,
        ) && cell_bytes(end, args, pt, c.den()).contains(x) ==> view_write_bytes(
            m,
            args,
            w.den(),
        ).contains(x)
}

/// Guard `g` is one of `gs`.
spec fn is_guard(gs: Seq<AffineData>, g: AffineData) -> bool {
    exists|h: int| 0 <= h < gs.len() && (#[trigger] gs[h]).den() == g.den()
}

/// A point of output view `o` is one of write view `w`: the same coordinates, no guard more, and no
/// smaller bound.
spec fn points_within(ns: Seq<Ivl>, o: ViewData, w: ViewData) -> bool {
    &&& o.rank == w.rank && o.bounds@.len() == w.bounds@.len()
    &&& forall|g: int| 0 <= g < w.guards@.len() ==> is_guard(o.guards@, #[trigger] w.guards@[g])
    &&& forall|b: int|
        0 <= b < o.bounds@.len() ==> bound_within(ns, #[trigger] o.bounds@[b], w.bounds@[b])
}

/// Cell `c` is a write unit of `w`.
spec fn is_unit(w: ViewData, c: CellData) -> bool {
    exists|u: int| 0 <= u < w.write_units@.len() && (#[trigger] w.write_units@[u]).den() == c.den()
}

/// At a point of its box, a view's guards and cells read the same in two memories that hold the
/// same index words for it.
proof fn lemma_words_at(v: View, args: Args, m: Mem, end: Mem, pt: Point)
    requires
        agree_on(m, end, view_index_words(args, v)) && in_box(args, pt, v.rank, v.bounds),
    ensures
        forall|g: int|
            0 <= g < v.guards.len() ==> #[trigger] eval_affine(m, args, pt, v.guards[g])
                == eval_affine(end, args, pt, v.guards[g]),
        forall|c: int|
            0 <= c < v.cells.len() ==> #[trigger] cell_bytes(m, args, pt, v.cells[c]) == cell_bytes(
                end,
                args,
                pt,
                v.cells[c],
            ),
{
    let s = view_index_words(args, v);
    assert(agree_on(m, end, guards_reads(args, pt, v.guards))) by {
        assert forall|x: Addr| #[trigger]
            guards_reads(args, pt, v.guards).contains(x) implies s.contains(x) by {}
    }
    assert(agree_on(m, end, cells_reads(args, pt, v.cells))) by {
        assert forall|x: Addr| #[trigger]
            cells_reads(args, pt, v.cells).contains(x) implies s.contains(x) by {}
    }
    lemma_guards_agree(m, end, args, pt, v.guards);
    lemma_cells_at_agree(m, end, args, pt, v.cells);
    assert forall|c: int| 0 <= c < v.cells.len() implies #[trigger] cell_bytes(
        m,
        args,
        pt,
        v.cells[c],
    ) == cell_bytes(end, args, pt, v.cells[c]) by {
        assert(cell_addr(m, args, pt, v.cells[c]) == cell_addr(end, args, pt, v.cells[c]));
    }
}

/// **A point of the output is one of the write**, from the memory that the event starts in.
proof fn lemma_point_within(
    ns: Seq<Ivl>,
    o: ViewData,
    w: ViewData,
    args: Args,
    m: Mem,
    end: Mem,
    pt: Point,
)
    requires
        points_within(ns, o, w) && params_in(args, ns) && point_ok(end, args, o.den(), pt),
        agree_on(m, end, view_index_words(args, o.den())),
    ensures
        point_ok(m, args, w.den(), pt),
{
    lemma_view_den(o);
    lemma_view_den(w);
    let (a, b) = (o.den(), w.den());
    assert(a.rank == o.rank && b.rank == w.rank && a.bounds == linears_den(o.bounds@) && b.bounds
        == linears_den(w.bounds@)) by {
        reveal(ViewData::den);
    }
    lemma_words_at(a, args, m, end, pt);
    assert forall|k: int| #![trigger eval_linear(args, pt, b.bounds[k])] 0 <= k < b.rank implies (
    eval_linear(args, pt, b.bounds[k]) matches Some(n) && 0 <= pt[k] < n) by {
        assert(a.bounds[k] == o.bounds@[k].den() && b.bounds[k] == w.bounds@[k].den());
        assert(eval_linear(args, pt, a.bounds[k]) is Some);
        lemma_bound(ns, o.bounds@[k], w.bounds@[k], args, pt);
    }
    assert forall|g: int|
        #![trigger eval_affine(m, args, pt, b.guards[g])]
        0 <= g < b.guards.len() implies (eval_affine(m, args, pt, b.guards[g]) matches Some(v) && v
        >= 0) by {
        assert(b.guards[g] == w.guards@[g].den());
        assert(is_guard(o.guards@, w.guards@[g]));
        let h = choose|h: int|
            0 <= h < o.guards@.len() && (#[trigger] o.guards@[h]).den() == w.guards@[g].den();
        assert(a.guards[h] == b.guards[g]);
        assert(eval_affine(end, args, pt, a.guards[h]) is Some);
        assert(eval_affine(m, args, pt, a.guards[h]) == eval_affine(end, args, pt, a.guards[h]));
    }
}

/// **By the write's form**: the cell is a write unit, and each point of the output is a point of
/// the write.
proof fn lemma_cell_form(ns: Seq<Ivl>, o: ViewData, c: int, w: ViewData)
    requires
        points_within(ns, o, w) && 0 <= c < o.cells@.len() && is_unit(w, o.cells@[c]),
    ensures
        lies_in(ns, o, o.cells@[c], w),
{
    reveal(lies_in);
    lemma_view_den(o);
    lemma_view_den(w);
    let u = choose|u: int|
        0 <= u < w.write_units@.len() && (#[trigger] w.write_units@[u]).den() == o.cells@[c].den();
    let (a, b, s) = (o.den(), w.den(), o.cells@[c].den());
    assert(a.cells[c] == s && b.write_units[u] == s);
    assert forall|args: Args, m: Mem, end: Mem, pt: Point, x: Addr|
        #![trigger params_in(args, ns), agree_on(m, end, view_index_words(args, a)), point_ok(end, args, a, pt), cell_bytes(end, args, pt, s).contains(x)]
        params_in(args, ns) && agree_on(m, end, view_index_words(args, a)) && point_ok(
            end,
            args,
            a,
            pt,
        ) && cell_bytes(end, args, pt, s).contains(x) implies view_write_bytes(m, args, b).contains(
        x,
    ) by {
        lemma_point_within(ns, o, w, args, m, end, pt);
        lemma_words_at(a, args, m, end, pt);
        assert(cell_bytes(m, args, pt, b.write_units[u]).contains(x));
        assert(cells_bytes(m, args, pt, b.write_units).contains(x));
    }
}

/// Cell `c` of output view `v` lies in a write view of one of `k`'s events.
spec fn cell_passes(ns: Seq<Ivl>, k: ContractData, v: ViewData, c: int) -> bool {
    exists|j: int, w: int|
        0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() && lies_in(
            ns,
            v,
            v.cells@[c],
            #[trigger] k.events@[j].writes@[w],
        )
}

/// Every cell of output view `v` does.
spec fn view_passes(ns: Seq<Ivl>, k: ContractData, v: ViewData) -> bool {
    forall|c: int| 0 <= c < v.cells@.len() ==> #[trigger] cell_passes(ns, k, v, c)
}

/// Every output of `k` does, for ranges that the plan's and the facts give.
pub closed spec fn by_rule(ps: Seq<Ivl>, k: ContractData) -> bool {
    exists|ns: Seq<Ivl>| #[trigger]
        tightens(ps, k, ns) && forall|o: int|
            0 <= o < k.outputs@.len() ==> view_passes(ns, k, (#[trigger] k.outputs@[o]).view)
}

/// One byte of one cell of a contract that passes. `run`: the arguments, the memory that each event
/// starts in, and the one after the last.
proof fn lemma_cell_byte(
    ns: Seq<Ivl>,
    k: ContractData,
    o: int,
    c: int,
    run: (Args, Seq<Mem>, Mem),
    pt: Point,
    x: Addr,
)
    requires
        0 <= o < k.outputs@.len() && 0 <= c < k.outputs@[o].view.cells@.len() && cell_passes(
            ns,
            k,
            k.outputs@[o].view,
            c,
        ),
        params_in(run.0, ns) && run.1.len() == k.events@.len() && output_words_kept(
            k.den(),
            run.0,
            run.1,
            run.2,
        ),
        point_ok(run.2, run.0, k.outputs@[o].view.den(), pt) && cell_bytes(
            run.2,
            run.0,
            pt,
            k.outputs@[o].view.cells@[c].den(),
        ).contains(x),
    ensures
        byte_may_be_written(k.den(), run.0, run.1, x),
{
    let (args, at, end) = run;
    let v = k.outputs@[o].view;
    lemma_contract_den(k);
    let (j, w) = choose|j: int, w: int|
        0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() && lies_in(
            ns,
            v,
            v.cells@[c],
            #[trigger] k.events@[j].writes@[w],
        );
    let e = k.events@[j];
    lemma_event_den(e);
    assert(agree_on(at[j], end, view_index_words(args, v.den()))) by {
        reveal(output_words_kept);
        assert(k.den().outputs[o] == k.outputs@[o].den() && k.den().outputs[o].view == v.den());
    }
    assert(view_write_bytes(at[j], args, e.writes@[w].den()).contains(x)) by {
        reveal(lies_in);
    }
    reveal(byte_may_be_written);
    assert(k.den().events[j] == e.den() && e.den().writes[w] == e.writes@[w].den());
    assert(views_write_bytes(at[j], args, k.den().events[j].writes).contains(x));
}

/// A contract that passes by the rule keeps the statement.
proof fn lemma_by_rule(ps: Seq<Ivl>, k: ContractData, args: Args, at: Seq<Mem>, end: Mem)
    requires
        by_rule(ps, k) && params_in(args, ps) && start_facts_hold(k.den(), args, at)
            && output_words_kept(k.den(), args, at, end),
    ensures
        output_bytes_covered_by_writes(k.den(), args, at, end),
{
    reveal(output_bytes_covered_by_writes);
    lemma_contract_den(k);
    let ns = choose|ns: Seq<Ivl>| #[trigger]
        tightens(ps, k, ns) && forall|o: int|
            0 <= o < k.outputs@.len() ==> view_passes(ns, k, (#[trigger] k.outputs@[o]).view);
    assert(params_in(args, ns)) by {
        reveal(tightens);
    }
    assert(at.len() == k.events@.len()) by {
        reveal(start_facts_hold);
    }
    let d = k.den();
    assert forall|o: int, pt: Point, x: Addr|
        0 <= o < d.outputs.len() && #[trigger] point_ok(end, args, d.outputs[o].view, pt)
            && #[trigger] cells_bytes(end, args, pt, d.outputs[o].view.cells).contains(
            x,
        ) implies byte_may_be_written(d, args, at, x) by {
        let v = k.outputs@[o].view;
        assert(d.outputs[o] == k.outputs@[o].den() && d.outputs[o].view == v.den());
        lemma_view_den(v);
        let c = choose|c: int|
            0 <= c < v.den().cells.len() && #[trigger] cell_bytes(
                end,
                args,
                pt,
                v.den().cells[c],
            ).contains(x);
        assert(v.den().cells[c] == v.cells@[c].den());
        assert(view_passes(ns, k, v) && cell_passes(ns, k, v, c));
        lemma_cell_byte(ns, k, o, c, (args, at, end), pt, x);
    }
}

/// Unit `u` of plan `q` runs a copy, or a contract that passes by the rule.
spec fn unit_passes(d: DeploymentData, q: int, u: int) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    is_copy(d.devices@, k) || by_rule(d.plans@[q].frame.params@, k)
}

/// Each unit of plan `q` does.
spec fn plan_passes(d: DeploymentData, q: int) -> bool {
    forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_passes(d, q, u)
}

/// **So the deployment keeps the statement.**
proof fn lemma_outputs(d: DeploymentData)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_passes(d, q),
        copies_ok(d) && input_bounds_ok(d),
    ensures
        outputs_in_writes(d.den()),
{
    reveal(outputs_in_writes);
    let dd = d.den();
    assert forall|q: nat, u: int, args: Args, at: Seq<Mem>, end: Mem|
        #![trigger args_ok(dd, q, args), start_facts_hold(contract_of(dd, q, u), args, at), output_words_kept(contract_of(dd, q, u), args, at, end)]
        q < dd.plans.len() && 0 <= u < dd.plans[q as int].units.len() && args_ok(dd, q, args)
            && start_facts_hold(contract_of(dd, q, u), args, at) && output_words_kept(
            contract_of(dd, q, u),
            args,
            at,
            end,
        ) implies output_bytes_covered_by_writes(contract_of(dd, q, u), args, at, end) by {
        assert(dd.plans.len() == d.plans@.len() && dd.plans[q as int].units.len()
            == d.plans@[q as int].units@.len()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        lemma_bounds_unit(d, q as int, u);
        lemma_unit_contract(d, q as int, u);
        let k = d.contracts@[d.plans@[q as int].units@[u].contract.0 as int];
        assert(plan_passes(d, q as int));
        assert(unit_passes(d, q as int, u));
        if is_copy(d.devices@, k) {
            lemma_copy_unit_outputs(d, q as int, u, args, at, end);
        } else {
            lemma_frame_params(dd, q, args, d.plans@[q as int].frame);
            lemma_by_rule(d.plans@[q as int].frame.params@, k, args, at, end);
        }
    }
}

// ---------------------------------------------------------------- Decided
/// The refusal of an output with a cell that no way finds in a write, and that is a write unit of
/// no write of the output's rank (`site`: the plan, the unit and the contract; `values`: the
/// output).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUT_CELLS: &'static str =
    "an output of a contract that is no copy is not seen to lie in what the contract's events may write";

/// The refusal of an output with a cell that some write has, with a guard that the output lacks
/// (`site`: the plan, the unit and the contract; `values`: the output, the event, the write and the
/// guard).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUT_GUARD: &'static str =
    "an output of a contract that is no copy may have points where the event that writes the cell does not write";

/// The refusal of an output that reaches further than the write that has its cell (`site`: the
/// plan, the unit and the contract; `values`: the output, the event, the write and the bound).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUT_BOUND: &'static str =
    "an output of a contract that is no copy may be larger than what the event that writes the cell writes";

/// Why a cell of an output is not seen to lie in a write view by its form.
enum Miss {
    /// No such write unit, or another rank.
    Cells,
    /// This guard of the write is none of the output's.
    Guard(usize),
    /// This bound of the output is not at most the write's.
    Bound(usize),
}

/// `is_guard`, decided.
fn check_is_guard(gs: &[AffineData], g: &AffineData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> is_guard(gs@, *g),
{
    let mut h: usize = 0;
    while h < gs.len()
        decreases gs@.len() - h,
    {
        count(steps, 1);
        if affine_eq(&gs[h], g) {
            assert(gs@[h as int].den() == g.den());
            return true;
        }
        h += 1;
    }
    false
}

/// **By the write's form**: cell `i` of output view `o` is a write unit of `w`, and each point of
/// `o` is one of `w`. The cell first, as most views differ there.
fn check_cell_in_write_view(
    ns: &Vec<Ivl>,
    o: &ViewData,
    i: usize,
    w: &ViewData,
    steps: &mut u64,
) -> (r: Result<(), Miss>)
    requires
        i < o.cells@.len(),
    ensures
        r is Ok ==> lies_in(ns@, *o, o.cells@[i as int], *w),
{
    let c = &o.cells[i];
    let mut found = false;
    let mut u: usize = 0;
    while !found && u < w.write_units.len()
        invariant
            i < o.cells@.len() && *c == o.cells@[i as int],
            found ==> is_unit(*w, *c),
        decreases
                w.write_units@.len() - u + if found {
                    0int
                } else {
                    1
                },
    {
        count(steps, 1);
        if !cell_eq(c, &w.write_units[u]) {
            u += 1;
        } else {
            found = true;
        }
    }
    if !found || o.rank != w.rank || o.bounds.len() != w.bounds.len() {
        return Err(Miss::Cells);
    }
    let mut g: usize = 0;
    while g < w.guards.len()
        invariant
            g <= w.guards@.len(),
            forall|y: int| 0 <= y < g ==> is_guard(o.guards@, #[trigger] w.guards@[y]),
        decreases w.guards@.len() - g,
    {
        if !check_is_guard(o.guards.as_slice(), &w.guards[g], steps) {
            return Err(Miss::Guard(g));
        }
        g += 1;
    }
    let mut b: usize = 0;
    while b < o.bounds.len()
        invariant
            b <= o.bounds@.len(),
            o.bounds@.len() == w.bounds@.len(),
            forall|y: int| 0 <= y < b ==> bound_within(ns@, #[trigger] o.bounds@[y], w.bounds@[y]),
        decreases o.bounds@.len() - b,
    {
        if !check_bound_within(ns, &o.bounds[b], &w.bounds[b]) {
            return Err(Miss::Bound(b));
        }
        b += 1;
    }
    proof {
        lemma_cell_form(ns@, *o, i as int, *w);
    }
    Ok(())
}

/// Cell `i` of output `at` lies in some write of `k` by the write's form. Else the cause and its
/// numbers: the write that has the cell, if there is one.
fn check_cell_by_form(ns: &Vec<Ivl>, k: &ContractData, at: usize, i: usize, steps: &mut u64) -> (r:
    Result<(), (&'static str, Vec<i64>)>)
    requires
        at < k.outputs@.len() && i < k.outputs@[at as int].view.cells@.len(),
    ensures
        r is Ok ==> cell_passes(ns@, *k, k.outputs@[at as int].view, i as int),
{
    let o = &k.outputs[at].view;
    let mut why = (CAUSE_OUTPUT_CELLS, vec![at as i64]);
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            i < o.cells@.len() && *o == k.outputs@[at as int].view,
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        let mut w: usize = 0;
        while w < e.writes.len()
            invariant
                i < o.cells@.len() && *o == k.outputs@[at as int].view,
                j < k.events@.len() && *e == k.events@[j as int],
            decreases e.writes@.len() - w,
        {
            match check_cell_in_write_view(ns, o, i, &e.writes[w], steps) {
                Ok(()) => {
                    assert(lies_in(
                        ns@,
                        *o,
                        o.cells@[i as int],
                        k.events@[j as int].writes@[w as int],
                    ));
                    return Ok(());
                },
                Err(Miss::Cells) => {},
                Err(Miss::Guard(g)) => {
                    why = (CAUSE_OUTPUT_GUARD, vec![at as i64, j as i64, w as i64, g as i64]);
                },
                Err(Miss::Bound(b)) => {
                    why = (CAUSE_OUTPUT_BOUND, vec![at as i64, j as i64, w as i64, b as i64]);
                },
            }
            w += 1;
        }
        j += 1;
    }
    Err(why)
}

/// Cell `i` of output `at` lies in some write of `k` under other names, or in one run.
fn check_cell_by_place(
    ns: &Vec<Ivl>,
    k: &ContractData,
    at: usize,
    i: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        at < k.outputs@.len() && i < k.outputs@[at as int].view.cells@.len(),
    ensures
        ok ==> cell_passes(ns@, *k, k.outputs@[at as int].view, i as int),
{
    let o = &k.outputs[at].view;
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            i < o.cells@.len() && *o == k.outputs@[at as int].view,
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        let mut w: usize = 0;
        while w < e.writes.len()
            invariant
                i < o.cells@.len() && *o == k.outputs@[at as int].view,
                j < k.events@.len() && *e == k.events@[j as int],
            decreases e.writes@.len() - w,
        {
            if places::check_cell_in_write_unit(ns, o, i, &e.writes[w], steps) {
                assert(lies_in(ns@, *o, o.cells@[i as int], k.events@[j as int].writes@[w as int]));
                return true;
            }
            w += 1;
        }
        j += 1;
    }
    false
}

/// Every cell of output `at` lies in some write of `k`. Else the cause and its numbers, of the
/// first cell that does not.
fn check_output_written(ns: &Vec<Ivl>, k: &ContractData, at: usize, steps: &mut u64) -> (r: Result<
    (),
    (&'static str, Vec<i64>),
>)
    requires
        at < k.outputs@.len(),
    ensures
        r is Ok ==> view_passes(ns@, *k, k.outputs@[at as int].view),
{
    let o = &k.outputs[at].view;
    let mut c: usize = 0;
    while c < o.cells.len()
        invariant
            at < k.outputs@.len() && *o == k.outputs@[at as int].view,
            forall|x: int| 0 <= x < c ==> #[trigger] cell_passes(ns@, *k, *o, x),
        decreases o.cells@.len() - c,
    {
        if let Err(why) = check_cell_by_form(ns, k, at, c, steps) {
            if !check_cell_by_place(ns, k, at, c, steps) {
                return Err(why);
            }
        }
        c += 1;
    }
    Ok(())
}

/// [`check_outputs_written`] where the ranges `ps` are asked first: a range whose least is above
/// its largest is `false`. Code outside `verus!` calls this one (the ports test,
/// `coral-ports-read`).
pub fn check_outputs_written_in(ps: &Vec<Ivl>, k: &ContractData) -> (r: bool)
    ensures
        r ==> by_rule(ps@, *k),
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            forall|p: int| 0 <= p < i ==> (#[trigger] ps@[p]).0 <= ps@[p].1,
        decreases ps@.len() - i,
    {
        if ps[i].0 > ps[i].1 {
            return false;
        }
        i += 1;
    }
    let mut steps: u64 = 0;
    check_outputs_written(ps, k, &mut steps).is_ok()
}

/// `by_rule`, decided: of one contract, whose parameters have the ranges `ps`.
pub fn check_outputs_written(ps: &Vec<Ivl>, k: &ContractData, steps: &mut u64) -> (r: Result<
    (),
    (&'static str, Vec<i64>),
>)
    requires
        forall|p: int| 0 <= p < ps@.len() ==> (#[trigger] ps@[p]).0 <= ps@[p].1,
    ensures
        r is Ok ==> by_rule(ps@, *k),
{
    let ns = narrow_param_ranges(ps, k, steps);
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> view_passes(ns@, *k, (#[trigger] k.outputs@[x]).view),
        decreases k.outputs@.len() - o,
    {
        check_output_written(&ns, k, o, steps)?;
        o += 1;
    }
    assert(tightens(ps@, *k, ns@));
    Ok(())
}

/// Unit `u` of plan `q`: a copy, which `check_copies` judged, or by the rule in the plan's ranges.
fn check_unit(d: &DeploymentData, q: usize, u: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len()
            && d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
        forall|p: int|
            0 <= p < d.plans@[q as int].frame.params@.len() ==> (
            #[trigger] d.plans@[q as int].frame.params@[p]).0
                <= d.plans@[q as int].frame.params@[p].1,
    ensures
        r is Ok ==> unit_passes(*d, q as int, u as int),
{
    let c = d.plans[q].units[u].contract;
    let k = &d.contracts[c.0 as usize];
    // The length is a machine word, so the index is the contract's own number.
    assert(d.contracts@.len() == d.contracts.len());
    assert(*k == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int]);
    if check_names_peer(k) || check_host_writer(&d.devices, k) {
        proof {
            crate::copy::lemma_is_copy(d.devices@, *k);
            assert(is_copy(d.devices@, *k));
        }
        return Ok(());
    }
    let ps = &d.plans[q].frame.params;
    match check_outputs_written(ps, k, steps) {
        Ok(()) => {
            assert(by_rule(d.plans@[q as int].frame.params@, *k));
            Ok(())
        },
        Err((cause, values)) => {
            let site = Site {
                plan: Some(q as u64),
                unit: Some(UnitIx(u as u64)),
                contract: Some(c),
                ..Site::none()
            };
            Err(Refusal::Failed { rule: Rule::Contract, cause, site, values })
        },
    }
}

/// **Each byte of each output of every contract that a plan uses is one that some event may write**
/// (`outputs_in_writes`). One pass over the plans' units; the copies among them were judged by
/// `check_copies`.
pub fn check_outputs(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        copies_ok(*d) && input_bounds_ok(*d),
    ensures
        r is Ok ==> outputs_in_writes(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && input_bounds_ok(*d),
            forall|x: int| 0 <= x < q ==> #[trigger] plan_passes(*d, x),
        decreases d.plans@.len() - q,
    {
        let mut u: usize = 0;
        while u < d.plans[q].units.len()
            invariant
                q < d.plans@.len() && u <= d.plans@[q as int].units@.len() && input_bounds_ok(*d),
                forall|x: int| 0 <= x < u ==> #[trigger] unit_passes(*d, q as int, x),
            decreases d.plans@[q as int].units@.len() - u,
        {
            proof {
                lemma_bounds_unit(*d, q as int, u as int);
                assert forall|p: int| 0 <= p < d.plans@[q as int].frame.params@.len() implies (
                #[trigger] d.plans@[q as int].frame.params@[p]).0
                    <= d.plans@[q as int].frame.params@[p].1 by {
                    lemma_bounds_param(*d, q as int, p);
                }
            }
            check_unit(d, q, u, steps)?;
            u += 1;
        }
        assert(plan_passes(*d, q as int));
        q += 1;
    }
    proof {
        lemma_outputs(*d);
    }
    Ok(())
}

} // verus!
