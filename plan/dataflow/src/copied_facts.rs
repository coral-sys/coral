//! **What a copy moves keeps the whole-number facts that its maker left** (`lemma_fact_copied`):
//! where a unit copies a list of whole numbers to another place, exactly and in order, a fact that
//! an earlier unit left of each number of the list holds of each number of the copy. So a launch on
//! another device reads numbers in the range that the first device's kernel gave them.
//!
//! What is moved is what the contract's output says, place by place, and no more: a call that
//! carries `ROWS` rows and names the live ones as its output moves the fact for those alone.
//!
//! **What it rests on**, and nothing else of a kernel: that the maker left its fact (`event_ok`:
//! trusted of its contract), and that a copy is exact (`copies_exact`, in `meets_frame`: trusted of
//! the call that copies). No contract states the moved fact, so no event may ask it before it runs,
//! and nobody's bytes rest on it: it is a fact of values. A launch that forms an address from a
//! copied number has to keep it in range by itself.
//!
//! The clauses of `copies_fact`, and what a plan could do without each:
//!
//! - the output's source is an input (`Operand::Input`): else a sum of four ranks' numbers would
//!   pass for one rank's;
//! - the fact's words are those of the buffer that this very port reads: else one rank's fact would
//!   be told of another rank's part;
//! - the fact covers every place of the port (`says_of_each`), and the moved fact is over the
//!   output's own box: else it would speak of numbers that nobody moved;
//! - no event writes the list between the one that left the fact and the copy: else the copy is of
//!   other numbers;
//! - input and output have the same places, format and lane, and each item and member is counted: a
//!   copy is exact for those alone;
//! - the port has no guard, zero or pin: at such a place the kernel takes a 0 that memory does not
//!   hold.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use crate::lists_compared::*;
use crate::lists_same::*;
use crate::values_src::*;
#[cfg(verus_keep_ghost)]
use crate::values_index::index_ok;
use crate::values_index::{build_index, check_units_disjoint, WriterIndex};
#[cfg(verus_keep_ghost)]
use crate::reach_values::{lemma_miss_at, writes_miss_at};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::read_places::name_fits;
use crate::values_disjoint::name_fits_x;
#[cfg(verus_keep_ghost)]
use crate::values_disjoint::{event_misses, lemma_event_misses};
use crate::zero_means_same::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read_proof::lemma_all_at;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::{decodes_word, format_ok, formats_ok};
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
use coral_graph_ir::steps::count;
use coral_plan_analysis::inside::check_view_fits;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::view_fits;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
use coral_plan_analysis::ranges::Ivl;
use coral_plan_analysis::shared_answers::SharedAnswers;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::span::within;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// Fact `a` says of each number of view `v`, whose word is `x`, that `constant + by * number >= 0`:
/// it is over a flat run of words in which those of `v` lie, and reads nothing else.
#[verifier::opaque]
pub open spec fn says_of_each(ps: Seq<Ivl>, a: AssertData, v: ViewData, x: WordData) -> bool {
    &&& reads_each(ps, a, v, x)
    &&& a->AllHold_conclusion.words@.len() == 1 && a->AllHold_conclusion.linear.terms@.len() == 0
        && a->AllHold_conclusion.linear.stride_terms@.len() == 0
}

/// **The moved form of fact `a`**: the same said of the word `y` at each place of view `w`.
#[verifier::opaque]
pub open spec fn copied_to(a: AssertData, w: View, y: Word) -> MemAssert {
    MemAssert::AllHold {
        rank: w.rank,
        bounds: w.bounds,
        guards: seq![],
        conclusion: Affine {
            linear: Linear {
                constant: a->AllHold_conclusion.linear.constant as int,
                terms: seq![],
                stride_terms: seq![],
            },
            words: seq![(a->AllHold_conclusion.words@[0].0 as int, y)],
        },
    }
}

/// A moved fact, by its places in the plan: exit fact `fact` of event `event` of unit `maker`,
/// moved by output `output` of unit `by`.
#[derive(Clone, Copy)]
pub struct CopiedFact {
    /// The unit that made the list and left the fact.
    pub maker: usize,
    /// The event of the maker that left it.
    pub event: usize,
    /// The fact's place among those that the event leaves.
    pub fact: usize,
    /// The unit that copies.
    pub by: usize,
    /// Its output.
    pub output: usize,
}

/// The fact that `x` moves.
// verus-lint: allow(no-new-open-spec): two indices into the plan
pub open spec fn fact_of(d: DeploymentData, q: int, x: CopiedFact) -> AssertData {
    unit_contract(d, q, x.maker as int).events@[x.event as int].int_post@[x.fact as int]
}

/// The view that `x` moves its fact to.
// verus-lint: allow(no-new-open-spec): two indices into the plan
pub open spec fn view_of(d: DeploymentData, q: int, x: CopiedFact) -> ViewData {
    unit_contract(d, q, x.by as int).outputs@[x.output as int].view
}

/// Each number of view `v` is one 32-bit word in lane 0 of a format of `whole`, at every place of
/// the box.
pub closed spec fn plain_numbers(v: ViewData, whole: Seq<bool>) -> bool {
    &&& v.codec < whole.len() && whole[v.codec as int]
    &&& v.guards@.len() == 0 && v.cells@.len() == 1 && v.lane.den() == zero_linear()
}

/// Event `x.event` of the maker leaves the fact `x` of each number of view `v`, and no later event
/// of the maker writes one.
pub closed spec fn left_of(
    d: DeploymentData,
    q: int,
    x: CopiedFact,
    v: ViewData,
    t: TargetData,
) -> bool {
    let from = unit_contract(d, q, x.maker as int);
    &&& x.event < from.events@.len() && x.fact < from.events@[x.event as int].int_post@.len()
    &&& exists|z: WordData| #[trigger]
        says_of_each(d.plans@[q].frame.params@, fact_of(d, q, x), v, z)
    &&& forall|i: int|
        x.event < i < from.events@.len() ==> #[trigger] event_misses(
            d.plans@[q].frame,
            from.events@[i],
            v,
            t,
        )
}

/// Output `g` of contract `k` is input `p`, number by number: the same places, each item and member
/// counted, and no place that is read as 0 or left out.
pub closed spec fn copies_input(
    f: FrameData,
    k: ContractData,
    g: int,
    p: int,
    whole: Seq<bool>,
) -> bool {
    let (port, out) = (k.inputs@[p], k.outputs@[g]);
    &&& same_places(port.view.den(), out.view.den()) && plain_numbers(port.view, whole)
        && out.view.cells@.len() == 1
    &&& port.zero@.len() == 0 && port.pin is None && out.live@.len() == 0
    &&& all_counted(k, p, out.view) && plain_box(f, out.view)
}

/// **The copy moves the fact** (the module says what each clause is for). `whole` marks the formats
/// that are signed 32-bit words.
#[verifier::opaque]
pub open spec fn copies_fact(d: DeploymentData, q: int, whole: Seq<bool>, x: CopiedFact) -> bool {
    let (to, us, c) = (unit_contract(d, q, x.by as int), d.plans@[q].units@, x.by as int);
    &&& x.maker < x.by < us.len()
    &&& x.output < to.outputs@.len() && (
    to.outputs@[x.output as int].source matches OperandData::Input(p) && p < to.inputs@.len() && p
        < us[c].binding.inputs@.len() && {
        let (v, t) = (to.inputs@[p as int].view, us[c].binding.inputs@[p as int]);
        &&& copies_input(d.plans@[q].frame, to, x.output as int, p as int, whole)
        &&& left_of(d, q, x, v, t)
        &&& units_disjoint(d, q, x.maker + 1, c, v, t)
    })
}

/// `whole` marks only formats that are signed 32-bit words.
#[verifier::opaque]
pub open spec fn signed_words(cx: CodecEnv, whole: Seq<bool>) -> bool {
    forall|c: int|
        0 <= c < whole.len() && #[trigger] whole[c] ==> decodes_word(
            cx,
            CodecId(c as nat),
            WordKind::I32,
        )
}

// ---------------------------------------------------------------- One number, before the copy and
// behind it
/// Where the fact holds, the number at each place of the list is there, and is as the fact says.
proof fn lemma_said_at(ps: Seq<Ivl>, a: AssertData, v: ViewData, x: WordData, h: (Mem, Args, Point))
    requires
        says_of_each(ps, a, v, x),
        params_in(h.1, ps),
        int_fact_holds(h.0, h.1, a.den()),
        at_box(h.1, h.2, linears_den(v.bounds@)),
    ensures
        v.den().cells.len() == 1,
        cell_value(h.0, h.1, h.2, v.den().cells[0]) matches Some(bs) && bs.len() == 4
            && a->AllHold_conclusion.linear.constant + a->AllHold_conclusion.words@[0].0
            * decode_word(WordKind::I32, bs) >= 0,
{
    reveal(says_of_each);
    reveal(reads_each);
    let (m, args, p) = h;
    let (bounds, conclusion) = (a->AllHold_bounds, a->AllHold_conclusion);
    let w = conclusion.words@[0].1;
    let first = w.index.constant as int;
    let lo = Linear { constant: first, terms: seq![], stride_terms: seq![] };
    let top = bounds@[0].den();
    assert(within(ps, lo, top, 1, x.index.den(), linears_den(v.bounds@), 1));
    reveal(within);
    assert(eval_linear(args, p, x.index.den()) is Some);
    let there = eval_linear(args, p, x.index.den())->Some_0;
    lemma_constant(args, p, lo);
    lemma_constant(args, p, top);
    let r = seq![there - first];
    lemma_run_index(args, w.den().index, r);
    assert(word_addr(args, r, w.den()) == word_addr(args, p, x.den()));
    lemma_word_at_cell(m, args, p, x.den(), v.den().cells[0]);
    lemma_run_says(m, args, a, there - first);
}

/// A fact of one word over a flat run that holds has that word at place `n` of the run, and says
/// its bound of it.
proof fn lemma_run_says(m: Mem, args: Args, a: AssertData, n: int)
    requires
        a is AllHold && a->AllHold_rank == 1 && a->AllHold_bounds@.len() == 1
            && a->AllHold_guards@.len() == 0,
        a->AllHold_bounds@[0].terms@.len() == 0 && a->AllHold_bounds@[0].stride_terms@.len() == 0,
        a->AllHold_conclusion.words@.len() == 1,
        a->AllHold_conclusion.linear.terms@.len() == 0,
        a->AllHold_conclusion.linear.stride_terms@.len() == 0,
        int_fact_holds(m, args, a.den()),
        0 <= n < a->AllHold_bounds@[0].constant,
    ensures
        word_value(m, args, seq![n], a->AllHold_conclusion.words@[0].1.den()) matches Some(k)
            && a->AllHold_conclusion.linear.constant + a->AllHold_conclusion.words@[0].0 * k >= 0,
{
    let (fact, r) = (a.den(), seq![n]);
    let (top, end) = (a->AllHold_bounds@[0].den(), a->AllHold_conclusion.den());
    assert(fact is AllHold && fact->AllHold_rank == 1 && fact->AllHold_bounds == linears_den(
        a->AllHold_bounds@,
    ) && fact->AllHold_guards.len() == 0 && fact->AllHold_conclusion == end) by {
        reveal(AssertData::den);
    }
    lemma_constant(args, r, top);
    assert(fact->AllHold_bounds[0] == top);
    assert(in_box(args, r, fact->AllHold_rank, fact->AllHold_bounds));
    assert(guards_hold(m, args, r, fact->AllHold_guards));
    lemma_all_at(m, args, fact, r);
    lemma_one_term(m, args, r, end);
    assert(end.words[0] == (
        a->AllHold_conclusion.words@[0].0 as int,
        a->AllHold_conclusion.words@[0].1.den(),
    ));
}

/// A term of a constant and one word.
proof fn lemma_one_term(m: Mem, args: Args, r: Point, a: Affine)
    requires
        a.words.len() == 1,
        a.linear.terms.len() == 0,
        a.linear.stride_terms.len() == 0,
    ensures
        eval_affine(m, args, r, a) == (match word_value(m, args, r, a.words[0].1) {
            Some(n) => Some(a.linear.constant + a.words[0].0 * n),
            None => None::<int>,
        }),
{
    lemma_constant(args, r, a.linear);
    reveal_with_fuel(sum_words, 2);
}

/// In a format of signed words, four bytes that are there are the number that they are as a word.
proof fn lemma_number_is(cx: CodecEnv, m: Mem, args: Args, v: View, p: Point)
    requires
        decodes_word(cx, v.codec, WordKind::I32),
        v.cells.len() == 1,
        v.lane == zero_linear(),
        cell_value(m, args, p, v.cells[0]) matches Some(bs) && bs.len() == 4,
    ensures
        number_at(cx, m, args, v, p) == Some(
            Scalar::Finite(
                decode_word(WordKind::I32, cell_value(m, args, p, v.cells[0])->Some_0) as real,
            ),
        ),
{
    reveal(number_at);
    reveal(decodes_word);
    lemma_constant(args, p, v.lane);
    let bs = Seq::new(v.cells.len(), |k: int| cell_value(m, args, p, v.cells[k]).unwrap());
    assert(bs =~= seq![cell_value(m, args, p, v.cells[0])->Some_0]);
}

/// A number that is there in a view of one 4-byte cell is the word there.
proof fn lemma_word_is(cx: CodecEnv, m: Mem, args: Args, w: View, y: Word, p: Point, n: int)
    requires
        decodes_word(cx, w.codec, WordKind::I32),
        one_word(w, y),
        w.lane == zero_linear(),
        number_at(cx, m, args, w, p) == Some(Scalar::Finite(n as real)),
    ensures
        word_value(m, args, p, y) == Some(n),
{
    assert(cell_value(m, args, p, w.cells[0]) is Some) by {
        reveal(number_at);
    }
    lemma_number_is(cx, m, args, w, p);
    lemma_word_at_cell(m, args, p, y, w.cells[0]);
}

// ---------------------------------------------------------------- The fact, moved
/// The arguments of an invocation that ran are in its plan's frame, and it has the plan's units.
proof fn lemma_in_plan(d: DeploymentData, st: PlanInvocation)
    requires
        ran(d.den(), st),
    ensures
        st.plan < d.plans@.len(),
        st.units.len() == d.plans@[st.plan as int].units@.len(),
        args_ok(d.den(), st.plan, st.args),
{
    reveal(ran);
    lemma_plan_den(d, st.plan);
}

/// The fact holds where the maker's event ends.
proof fn lemma_left(d: DeploymentData, st: PlanInvocation, x: CopiedFact)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        x.maker < st.units.len(),
        x.event < unit_contract(d, st.plan as int, x.maker as int).events@.len(),
        x.fact < unit_contract(
            d,
            st.plan as int,
            x.maker as int,
        ).events@[x.event as int].int_post@.len(),
    ensures
        st.units[x.maker as int].events.len() == unit_contract(
            d,
            st.plan as int,
            x.maker as int,
        ).events@.len(),
        int_fact_holds(
            st.units[x.maker as int].events[x.event as int].m1,
            st.args,
            fact_of(d, st.plan as int, x).den(),
        ),
{
    let (u, e, dd) = (x.maker as int, x.event as int, d.den());
    let from = unit_contract(d, st.plan as int, u);
    lemma_in_plan(d, st);
    lemma_unit_den(d, st.plan, u);
    assert(from.den().events.len() == from.events@.len() && from.den().events[e].int_post
        == asserts_den(from.events@[e].int_post@)) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    lemma_unit_joins(dd, st, u);
    lemma_event_ran(dd, st, u, 0);
    lemma_event_ran(dd, st, u, e);
    assert(asserts_den(from.events@[e].int_post@)[x.fact as int] == fact_of(
        d,
        st.plan as int,
        x,
    ).den());
}

/// The maker's later events leave the number at a place of the list as event `x.event` left it.
proof fn lemma_later_leave(
    d: DeploymentData,
    st: PlanInvocation,
    x: CopiedFact,
    v: ViewData,
    t: TargetData,
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        x.maker < st.units.len(),
        left_of(d, st.plan as int, x, v, t),
        st.units[x.maker as int].events.len() == unit_contract(
            d,
            st.plan as int,
            x.maker as int,
        ).events@.len(),
        plain_at(st.args, (v.den(), t.den(), p)),
    ensures
        same_bytes(
            st.args,
            (exit(st.units[x.maker as int]), (v.den(), t.den(), p)),
            (st.units[x.maker as int].events[x.event as int].m1, (v.den(), t.den(), p)),
        ),
{
    let (u, e, dd, args) = (x.maker as int, x.event as int, d.den(), st.args);
    let (from, f) = (unit_contract(d, st.plan as int, u), d.plans@[st.plan as int].frame);
    let at = (v.den(), t.den(), p);
    let last = from.events@.len() - 1;
    if e < last {
        lemma_in_plan(d, st);
        lemma_unit_den(d, st.plan, u);
        assert forall|j: int| e + 1 <= j <= last implies writes_miss_at(
            #[trigger] contract_of(dd, st.plan, u).events[j],
            args,
            stores_of(at),
        ) by {
            assert(from.den().events[j] == from.events@[j].den()) by {
                reveal(ContractData::den);
            }
            assert(event_misses(f, from.events@[j], v, t));
            lemma_event_misses(dd, st.plan, args, f, from.events@[j], v, t);
            lemma_miss_at(from.events@[j].den(), args, stores_of(at));
        }
        lemma_events_leave(dd, st, u, (e + 1, last), at);
        lemma_event_ran(dd, st, u, e);
    }
}

/// What the maker's event left of the list is what the copying unit finds: at each place a number,
/// as the fact says.
proof fn lemma_found(
    d: DeploymentData,
    st: PlanInvocation,
    whole: Seq<bool>,
    x: CopiedFact,
    i: int,
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        copies_fact(d, st.plan as int, whole, x),
        view_out_source(d, st.plan as int, x) is Input && view_out_source(
            d,
            st.plan as int,
            x,
        )->Input_0 == i,
        0 <= i < unit_contract(d, st.plan as int, x.by as int).inputs@.len(),
        ({
            let v = unit_contract(d, st.plan as int, x.by as int).inputs@[i].view.den();
            in_box(st.args, p, v.rank, v.bounds)
        }),
    ensures
        ({
            let a = fact_of(d, st.plan as int, x);
            let v = unit_contract(d, st.plan as int, x.by as int).inputs@[i].view.den();
            cell_value(entry(st.units[x.by as int]), st.args, p, v.cells[0]) matches Some(bs)
                && bs.len() == 4 && a->AllHold_conclusion.linear.constant
                + a->AllHold_conclusion.words@[0].0 * decode_word(WordKind::I32, bs) >= 0
        }),
{
    let (u, c, q, dd, args) = (x.maker as int, x.by as int, st.plan as int, d.den(), st.args);
    let (to, f) = (unit_contract(d, q, c), d.plans@[q].frame);
    let (port, t) = (to.inputs@[i], d.plans@[q].units@[c].binding.inputs@[i]);
    lemma_in_plan(d, st);
    assert(u < c < d.plans@[q].units@.len() && left_of(d, q, x, port.view, t) && units_disjoint(
        d,
        q,
        u + 1,
        c,
        port.view,
        t,
    ) && port.view.guards@.len() == 0 && port.view.cells@.len() == 1) by {
        reveal(copies_fact);
    }
    let a = fact_of(d, q, x);
    let z = choose|z: WordData| #[trigger] says_of_each(f.params@, a, port.view, z);
    let v = port.view.den();
    assert(v.bounds == linears_den(port.view.bounds@) && v.guards.len() == 0 && v.cells.len() == 1)
        by {
        reveal(ViewData::den);
    }
    let at = (v, t.den(), p);
    lemma_left(d, st, x);
    assert(d.den().plans[q].frame == f.den()) by {
        lemma_plan_den(d, st.plan);
    }
    lemma_frame_params(dd, st.plan, args, f);
    lemma_said_at(f.params@, a, port.view, z, (st.units[u].events[x.event as int].m1, args, p));
    lemma_later_leave(d, st, x, port.view, t, p);
    lemma_units_disjoint(d, st.plan, u + 1, c, port.view, t);
    lemma_left_to_unit(dd, st, u, c, at);
}

/// The source of the output by which `x` moves its fact.
spec fn view_out_source(d: DeploymentData, q: int, x: CopiedFact) -> OperandData {
    unit_contract(d, q, x.by as int).outputs@[x.output as int].source
}

/// The copied number at place `p` is the word that the maker's fact speaks of.
proof fn lemma_copied_at(
    cx: CodecEnv,
    d: DeploymentData,
    st: PlanInvocation,
    whole: Seq<bool>,
    x: CopiedFact,
    y: Word,
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        signed_words(cx, whole),
        copies_fact(d, st.plan as int, whole, x),
        meets_frame(contract_of(d.den(), st.plan, x.by as int), cx, st.units[x.by as int]),
        one_word(view_of(d, st.plan as int, x).den(), y),
        in_box(
            st.args,
            p,
            view_of(d, st.plan as int, x).den().rank,
            view_of(d, st.plan as int, x).den().bounds,
        ),
    ensures
        ({
            let a = fact_of(d, st.plan as int, x);
            word_value(exit(st.units[x.by as int]), st.args, p, y) matches Some(n)
                && a->AllHold_conclusion.linear.constant + a->AllHold_conclusion.words@[0].0 * n
                >= 0
        }),
{
    let (c, g, q, dd, args) = (x.by as int, x.output as int, st.plan as int, d.den(), st.args);
    let (to, f) = (unit_contract(d, q, c), d.plans@[q].frame);
    let i = to.outputs@[g].source->Input_0 as int;
    assert(to.outputs@[g].source is Input && 0 <= i < to.inputs@.len() && g < to.outputs@.len() && c
        < d.plans@[q].units@.len()) by {
        reveal(copies_fact);
    }
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len()) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    lemma_unit_den(d, st.plan, c);
    lemma_output_den(to, g);
    lemma_input_den(to, i);
    let (k, ev) = (to.den(), st.units[c]);
    let (v, w) = (to.inputs@[i].view.den(), to.outputs@[g].view.den());
    assert(same_places(v, w) && v.guards.len() == 0 && v.cells.len() == 1 && v.lane == zero_linear()
        && decodes_word(cx, v.codec, WordKind::I32)) by {
        reveal(copies_fact);
        reveal(signed_words);
        reveal(ViewData::den);
    }
    let port = k.inputs[i];
    assert(plain_port(port) && k.items == (Affine { linear: w.bounds[0], words: Seq::empty() })
        && params_only_first(w)) by {
        reveal(copies_fact);
        lemma_box_still(f, to.outputs@[g].view);
        lemma_no_pin();
        assert(w.bounds == linears_den(to.outputs@[g].view.bounds@)) by {
            reveal(ViewData::den);
        }
        assert(w.bounds[0] == to.outputs@[g].view.bounds@[0].den() && w.bounds[1]
            == to.outputs@[g].view.bounds@[1].den());
        reveal(still_box);
        assert(k.items.words =~= Seq::empty());
    }
    lemma_unit_joins(dd, st, c);
    let m = entry(ev);
    assert forall|z: Point| #[trigger] in_box(args, z, v.rank, v.bounds) implies number_at(
        cx,
        m,
        args,
        v,
        z,
    ) matches Some(Scalar::Finite(_)) by {
        lemma_found(d, st, whole, x, i, z);
        lemma_number_is(cx, m, args, v, z);
    }
    assert(eval_linear(args, p, w.bounds[0]) is Some);
    lemma_item_copied(cx, dd, st, c, w.bounds[0], p);
    assert(k.outputs[g].source == Operand::Input(i as nat));
    lemma_copied(cx, k, ev, (i, g), p);
    lemma_found(d, st, whole, x, i, p);
    lemma_number_is(cx, m, args, v, p);
    let n = decode_word(WordKind::I32, cell_value(m, args, p, v.cells[0])->Some_0);
    lemma_word_is(cx, exit(ev), args, w, y, p, n);
}

/// The number of items of the view hangs on the plan's parameters alone.
spec fn params_only_first(w: View) -> bool {
    w.bounds.len() > 0 && crate::values_kv::params_only(w.bounds[0])
}

/// **The copy has the fact of its list**: when the copying unit ends, each number that it wrote is
/// as the maker's fact says.
pub proof fn lemma_fact_copied(
    cx: CodecEnv,
    d: DeploymentData,
    st: PlanInvocation,
    whole: Seq<bool>,
    x: CopiedFact,
    y: Word,
)
    requires
        invocation_shape_ok(d.den(), st),
        invocation_args_ok(d.den(), st),
        events_physical_ok(d.den(), st),
        events_int_pre(d.den(), st),
        contracts_named(d, st.plan as int),
        signed_words(cx, whole),
        copies_fact(d, st.plan as int, whole, x),
        meets_frame(contract_of(d.den(), st.plan, x.by as int), cx, st.units[x.by as int]),
        one_word(view_of(d, st.plan as int, x).den(), y),
    ensures
        int_fact_holds(
            exit(st.units[x.by as int]),
            st.args,
            copied_to(fact_of(d, st.plan as int, x), view_of(d, st.plan as int, x).den(), y),
        ),
{
    reveal(copied_to);
    assert(ran(d.den(), st)) by {
        reveal(ran);
    }
    let (m, args) = (exit(st.units[x.by as int]), st.args);
    let w = view_of(d, st.plan as int, x).den();
    let b = copied_to(fact_of(d, st.plan as int, x), w, y);
    let end = b->AllHold_conclusion;
    assert forall|p: Point| #[trigger] in_box(args, p, w.rank, w.bounds) implies eval_affine(
        m,
        args,
        p,
        end,
    ) matches Some(n) && n >= 0 by {
        lemma_copied_at(cx, d, st, whole, x, y, p);
        lemma_one_term(m, args, p, end);
    }
}

// ---------------------------------------------------------------- What the start asks of every
// plan
/// A call over several devices copies a list of whole numbers of which its maker leaves no range,
/// or another event writes the list in between.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_RANGE: &'static str =
    "a call over several devices copies whole numbers whose maker leaves no range of them";

/// The contract has an event that starts on several devices.
#[verifier::opaque]
pub open spec fn calls_several(k: ContractData) -> bool {
    exists|j: int| 0 <= j < k.events@.len() && (#[trigger] k.events@[j]).launches@.len() > 1
}

/// Fact `a` says of its number: at least `low`.
pub closed spec fn says_from(a: AssertData, low: int) -> bool {
    a->AllHold_conclusion.words@[0].0 == 1 && a->AllHold_conclusion.linear.constant == -low
}

/// Fact `a` says of its number: at most `high`.
pub closed spec fn says_up_to(a: AssertData, high: int) -> bool {
    a->AllHold_conclusion.words@[0].0 == -1 && a->AllHold_conclusion.linear.constant == high
}

/// Output `g` of unit `c` has numbers from `low` to `high` alone: it copies a list whose maker says
/// both of each number.
pub closed spec fn copied_in_range(
    d: DeploymentData,
    q: int,
    whole: Seq<bool>,
    cg: (int, int),
    low: int,
    high: int,
) -> bool {
    exists|x: CopiedFact, y: CopiedFact| #[trigger]
        copies_fact(d, q, whole, x) && #[trigger] copies_fact(d, q, whole, y) && (
            x.by as int,
            x.output as int,
        ) == cg && (y.by as int, y.output as int) == cg && says_from(fact_of(d, q, x), low)
            && says_up_to(fact_of(d, q, y), high)
}

/// **Every list of whole numbers that a call over several devices copies keeps a range that its
/// maker left.**
#[verifier::opaque]
pub open spec fn copied_lists_in_range(d: DeploymentData, whole: Seq<bool>) -> bool {
    forall|q: int, c: int, g: int|
        #![trigger unit_contract(d, q, c).outputs@[g]]
        0 <= q < d.plans@.len() && 0 <= c < d.plans@[q].units@.len() && calls_several(
            unit_contract(d, q, c),
        ) && 0 <= g < unit_contract(d, q, c).outputs@.len() && unit_contract(
            d,
            q,
            c,
        ).outputs@[g].source is Input && unit_contract(d, q, c).outputs@[g].view.codec < whole.len()
            && whole[unit_contract(d, q, c).outputs@[g].view.codec as int] ==> exists|
            low: int,
            high: int,
        | #[trigger]
            copied_in_range(d, q, whole, (c, g), low, high)
}

/// `copied_lists_in_range`, of the formats that are signed 32-bit words in `cx`: what an accepted
/// plan has.
#[verifier::opaque]
pub open spec fn copied_lists_kept(cx: CodecEnv, d: DeploymentData) -> bool {
    exists|whole: Seq<bool>| #[trigger] signed_words(cx, whole) && copied_lists_in_range(d, whole)
}

/// Every unit of an indexed deployment names a contract of it.
proof fn lemma_named(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
    ensures
        contracts_named(d, q),
{
    reveal(contracts_named);
    assert forall|u: int| 0 <= u < d.plans@[q].units@.len() implies (
    #[trigger] d.plans@[q].units@[u]).contract.0 < d.contracts@.len() by {
        lemma_bounds_unit(d, q, u);
    }
}

/// A format whose row says that it is a signed 32-bit word is one.
proof fn lemma_signed(cx: CodecEnv, formats: Seq<FormatData>, c: int)
    requires
        formats_ok(cx, formats),
        0 <= c < formats.len(),
        formats[c].word == Some(WordKindData::I32),
    ensures
        decodes_word(cx, CodecId(c as nat), WordKind::I32),
{
    reveal(formats_ok);
    assert(format_ok(cx, CodecId(c as nat), formats[c]));
}

/// The formats that are signed 32-bit words.
fn signed_formats(formats: &[FormatData], Ghost(cx): Ghost<CodecEnv>) -> (r: Vec<bool>)
    requires
        formats_ok(cx, formats@),
    ensures
        signed_words(cx, r@),
{
    let mut r: Vec<bool> = Vec::with_capacity(formats.len());
    let mut c: usize = 0;
    proof {
        reveal(signed_words);
    }
    while c < formats.len()
        invariant
            formats_ok(cx, formats@),
            c <= formats@.len() && r@.len() == c,
            forall|x: int|
                0 <= x < c && #[trigger] r@[x] ==> decodes_word(
                    cx,
                    CodecId(x as nat),
                    WordKind::I32,
                ),
        decreases formats@.len() - c,
    {
        let is = matches!(formats[c].word, Some(WordKindData::I32));
        proof {
            if is {
                lemma_signed(cx, formats@, c as int);
            }
        }
        r.push(is);
        c += 1;
    }
    r
}

/// `says_of_each`, computed.
fn check_says_of_each(
    ps: &Vec<Ivl>,
    a: &AssertData,
    v: &ViewData,
    z: &WordData,
    steps: &mut u64,
) -> (r: bool)
    requires
        one_word(v.den(), z.den()),
    ensures
        r ==> says_of_each(ps@, *a, *v, *z),
{
    let one = match a {
        AssertData::AllHold { conclusion, .. } => conclusion.words.len() == 1
            && conclusion.linear.terms.is_empty() && conclusion.linear.stride_terms.is_empty(),
        _ => false,
    };
    if !one || !check_reads_each(ps, a, v, z, steps) {
        return false;
    }
    proof {
        reveal(says_of_each);
        reveal(reads_each);
    }
    true
}

/// The number by which the fact bounds its own: from below (`low`) or from above.
fn bound_of(a: &AssertData, low: bool) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> if low {
            says_from(*a, n as int)
        } else {
            says_up_to(*a, n as int)
        },
{
    if let AssertData::AllHold { conclusion, .. } = a {
        if conclusion.words.len() == 1 {
            let (by, at) = (conclusion.words[0].0, conclusion.linear.constant);
            if low && by == 1 && at > i64::MIN {
                return Some(-at);
            }
            if !low && by == -1 {
                return Some(at);
            }
        }
    }
    None
}

/// A list as the copy reads it: its view, the name that the plan gives it, and the word that each
/// number is.
#[derive(Clone, Copy)]
struct ListRead<'a> {
    view: &'a ViewData,
    name: &'a TargetData,
    word: &'a WordData,
}

/// The fact that unit `u` leaves of each number that `read` reads: a bound from below (`low`) or
/// from above. `cg`: the copy.
fn find_left(
    d: &DeploymentData,
    q: usize,
    at: (usize, (usize, usize)),
    read: ListRead<'_>,
    low: bool,
    steps: &mut u64,
) -> (r: Option<(CopiedFact, i64)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        at.0 < d.plans@[q as int].units@.len(),
        one_word(read.view.den(), read.word.den()),
        view_fits(d.plans@[q as int].frame, *read.view),
        name_fits(d.plans@[q as int].frame, *read.view, *read.name),
    ensures
        r matches Some((x, n)) ==> x.maker == at.0 && (x.by, x.output) == at.1 && left_of(
            *d,
            q as int,
            x,
            *read.view,
            *read.name,
        ) && (if low {
            says_from(fact_of(*d, q as int, x), n as int)
        } else {
            says_up_to(fact_of(*d, q as int, x), n as int)
        }),
{
    let (u, (by, output)) = at;
    let f = &d.plans[q].frame;
    let k = contract_at(d, q, u);
    let mut event: usize = 0;
    while event < k.events.len()
        invariant
            at == (u, (by, output)),
            q < d.plans@.len(),
            *f == d.plans@[q as int].frame,
            *k == unit_contract(*d, q as int, u as int),
            one_word(read.view.den(), read.word.den()),
            view_fits(*f, *read.view),
            name_fits(*f, *read.view, *read.name),
        decreases k.events@.len() - event,
    {
        let fs = &k.events[event].int_post;
        let mut fact: usize = 0;
        while fact < fs.len()
            invariant
                at == (u, (by, output)),
                q < d.plans@.len(),
                *f == d.plans@[q as int].frame,
                *k == unit_contract(*d, q as int, u as int),
                event < k.events@.len(),
                *fs == k.events@[event as int].int_post,
                one_word(read.view.den(), read.word.den()),
                view_fits(*f, *read.view),
                name_fits(*f, *read.view, *read.name),
            decreases fs@.len() - fact,
        {
            count(steps, 1);
            if let Some(n) = bound_of(&fs[fact], low) {
                if check_says_of_each(&f.params, &fs[fact], read.view, read.word, steps)
                    && missed_behind(f, k, event, read.view, read.name, steps) {
                    return Some((CopiedFact { maker: u, event, fact, by, output }, n));
                }
            }
            fact += 1;
        }
        event += 1;
    }
    None
}

/// The range of the numbers that output `cg.1` of unit `cg.0` copies from input `p`, as the last
/// unit in front that says one leaves it.
fn find_range(
    d: &DeploymentData,
    q: usize,
    whole: &[bool],
    cg: (usize, usize),
    p: usize,
    ix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Option<(i64, i64)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        cg.0 < d.plans@[q as int].units@.len(),
        cg.1 < unit_contract(*d, q as int, cg.0 as int).outputs@.len(),
        unit_contract(*d, q as int, cg.0 as int).outputs@[cg.1 as int].source == OperandData::Input(
            p as u64,
        ),
    ensures
        r matches Some((low, high)) ==> copied_in_range(
            *d,
            q as int,
            whole@,
            (cg.0 as int, cg.1 as int),
            low as int,
            high as int,
        ),
{
    let (c, g) = cg;
    let (k, f, names) = (
        contract_at(d, q, c),
        &d.plans[q].frame,
        &d.plans[q].units[c].binding.inputs,
    );
    if p >= k.inputs.len() || p >= names.len() {
        return None;
    }
    let (port, out, t) = (&k.inputs[p], &k.outputs[g], &names[p]);
    let v = &port.view;
    if v.codec >= whole.len() as u64 || !whole[v.codec as usize] || !v.guards.is_empty()
        || v.cells.len() != 1 || out.view.cells.len() != 1 || !port.zero.is_empty()
        || port.pin.is_some() || !out.live.is_empty() {
        return None;
    }
    if !check_zero_term(&v.lane) || !check_same_places(v, &out.view) || !check_all_counted(
        k,
        p,
        &out.view,
    ) || !check_plain_box(f, &out.view, steps) {
        return None;
    }
    let z = match word_of_view(v) {
        Some(z) => z,
        None => return None,
    };
    if !check_view_fits(f, v, steps) || !name_fits_x(f, v, t, steps) {
        return None;
    }
    assert(copies_input(*f, *k, g as int, p as int, whole@));
    let read = ListRead { view: v, name: t, word: &z };
    let mut u: usize = c;
    while u > 0
        invariant
            u <= c < d.plans@[q as int].units@.len(),
            cg == (c, g),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            *f == d.plans@[q as int].frame,
            *k == unit_contract(*d, q as int, c as int),
            g < k.outputs@.len() && k.outputs@[g as int].source == OperandData::Input(p as u64),
            p < k.inputs@.len() && p < d.plans@[q as int].units@[c as int].binding.inputs@.len(),
            *v == k.inputs@[p as int].view,
            *t == d.plans@[q as int].units@[c as int].binding.inputs@[p as int],
            copies_input(*f, *k, g as int, p as int, whole@),
            read == (ListRead { view: v, name: t, word: &z }),
            one_word(v.den(), z.den()),
            view_fits(*f, *v),
            name_fits(*f, *v, *t),
        decreases u,
    {
        u -= 1;
        if let Some((x, low)) = find_left(d, q, (u, cg), read, true, steps) {
            if let Some((y, high)) = find_left(d, q, (u, cg), read, false, steps) {
                return match check_units_disjoint(
                    d,
                    q,
                    ix,
                    (u + 1, c),
                    (v, t),
                    (Some(c), p),
                    steps,
                ) {
                    Ok(()) => {
                        proof {
                            reveal(copies_fact);
                            assert(copies_fact(*d, q as int, whole@, x));
                            assert(copies_fact(*d, q as int, whole@, y));
                        }
                        Some((low, high))
                    },
                    Err(_) => None,
                };
            }
        }
    }
    None
}

/// Whether an event of the contract starts on several devices.
fn check_calls_several(k: &ContractData) -> (r: bool)
    ensures
        r == calls_several(*k),
{
    proof {
        reveal(calls_several);
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|i: int| 0 <= i < j ==> (#[trigger] k.events@[i]).launches@.len() <= 1,
        decreases k.events@.len() - j,
    {
        if k.events[j].launches.len() > 1 {
            proof {
                reveal(calls_several);
                assert(k.events@[j as int].launches@.len() > 1);
            }
            return true;
        }
        j += 1;
    }
    false
}

/// A range that a call over several devices moved, by its place in the plans.
pub struct CopiedRange {
    /// The plan.
    pub plan: usize,
    /// The unit that copies.
    pub unit: usize,
    /// Its output.
    pub output: usize,
    /// The least number that the list may have.
    pub low: i64,
    /// The largest.
    pub high: i64,
}

/// **Every list of whole numbers that a call over several devices copies keeps a range that its
/// maker left** (`copied_lists_in_range`), or the first that does not. The ranges are for a reader:
/// no later check asks them. Linear in the plans' units, and for each such copy in the units back
/// to the one that made its list.
pub fn check_copied_lists(
    d: &DeploymentData,
    formats: &[FormatData],
    Ghost(cx): Ghost<CodecEnv>,
    steps: &mut u64,
) -> (r: Result<Vec<CopiedRange>, Refusal>)
    requires
        formats_ok(cx, formats@),
        input_bounds_ok(*d),
    ensures
        r is Ok ==> copied_lists_kept(cx, *d),
{
    let signed = signed_formats(formats, Ghost(cx));
    let whole = signed.as_slice();
    let mut found: Vec<CopiedRange> = Vec::new();
    proof {
        reveal(copied_lists_in_range);
        reveal(copied_lists_kept);
        assert forall|n: int| 0 <= n < d.plans@.len() implies #[trigger] contracts_named(*d, n) by {
            lemma_named(*d, n);
        }
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|n: int| 0 <= n < d.plans@.len() ==> #[trigger] contracts_named(*d, n),
            forall|n: int, c: int, g: int|
                #![trigger unit_contract(*d, n, c).outputs@[g]]
                0 <= n < q && 0 <= c < d.plans@[n].units@.len() ==> output_done(
                    *d,
                    whole@,
                    (n, c, g),
                ),
        decreases d.plans@.len() - q,
    {
        let ix = if check_copies_a_list(d, q, whole) {
            build_index(d, q, &Arc::new(SharedAnswers::new()), steps)
        } else {
            None
        };
        let mut c: usize = 0;
        while c < d.plans[q].units.len()
            invariant
                q < d.plans@.len(),
                ix matches Some(x) ==> index_ok(*d, q as int, x),
                c <= d.plans@[q as int].units@.len(),
                contracts_named(*d, q as int),
                forall|n: int, g: int|
                    #![trigger unit_contract(*d, q as int, n).outputs@[g]]
                    0 <= n < c ==> output_done(*d, whole@, (q as int, n, g)),
            decreases d.plans@[q as int].units@.len() - c,
        {
            count(steps, 1);
            check_unit(d, whole, (q, c), &ix, &mut found, steps)?;
            assert forall|n: int, g: int|
                #![trigger unit_contract(*d, q as int, n).outputs@[g]]
                0 <= n < c + 1 implies output_done(*d, whole@, (q as int, n, g)) by {
                if n == c {
                    assert(unit_contract(*d, q as int, c as int).outputs@[g] == unit_contract(
                        *d,
                        q as int,
                        n,
                    ).outputs@[g]);
                }
            }
            c += 1;
        }
        q += 1;
    }
    Ok(found)
}

/// What `copied_lists_in_range` says of output `g` of unit `c` of plan `q`.
spec fn output_done(d: DeploymentData, whole: Seq<bool>, at: (int, int, int)) -> bool {
    let (q, c, g) = at;
    let k = unit_contract(d, q, c);
    calls_several(k) && 0 <= g < k.outputs@.len() && k.outputs@[g].source is Input
        && k.outputs@[g].view.codec < whole.len() && whole[k.outputs@[g].view.codec as int]
        ==> exists|low: int, high: int| #[trigger] copied_in_range(d, q, whole, (c, g), low, high)
}

/// Whether a unit of plan `q` copies a list of whole numbers in a call over several devices: then
/// the plan's index of writers is worth its making. A hint: nothing hangs on it.
fn check_copies_a_list(d: &DeploymentData, q: usize, whole: &[bool]) -> bool
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
{
    let units = &d.plans[q].units;
    let mut c: usize = 0;
    while c < units.len()
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *units == d.plans@[q as int].units,
        decreases units@.len() - c,
    {
        let k = contract_at(d, q, c);
        if check_calls_several(k) {
            let mut g: usize = 0;
            while g < k.outputs.len()
                decreases k.outputs@.len() - g,
            {
                let o = &k.outputs[g];
                if matches!(o.source, OperandData::Input(_)) && o.view.codec < whole.len() as u64
                    && whole[o.view.codec as usize] {
                    return true;
                }
                g += 1;
            }
        }
        c += 1;
    }
    false
}

/// The outputs of one unit. `ix`: the writers of the plan's tiles, where they are listed.
fn check_unit(
    d: &DeploymentData,
    whole: &[bool],
    at: (usize, usize),
    ix: &Option<WriterIndex>,
    found: &mut Vec<CopiedRange>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        at.0 < d.plans@.len(),
        contracts_named(*d, at.0 as int),
        *ix matches Some(x) ==> index_ok(*d, at.0 as int, x),
        at.1 < d.plans@[at.0 as int].units@.len(),
    ensures
        r is Ok ==> forall|g: int|
            #![trigger unit_contract(*d, at.0 as int, at.1 as int).outputs@[g]]
            output_done(*d, whole@, (at.0 as int, at.1 as int, g)),
{
    let (q, c) = at;
    let k = contract_at(d, q, c);
    if !check_calls_several(k) {
        return Ok(());
    }
    let mut g: usize = 0;
    while g < k.outputs.len()
        invariant
            at == (q, c),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            c < d.plans@[q as int].units@.len(),
            *k == unit_contract(*d, q as int, c as int),
            g <= k.outputs@.len(),
            forall|n: int|
                #![trigger unit_contract(*d, q as int, c as int).outputs@[n]]
                n < g ==> output_done(*d, whole@, (q as int, c as int, n)),
        decreases k.outputs@.len() - g,
    {
        let o = &k.outputs[g];
        if let OperandData::Input(p) = &o.source {
            let codec = o.view.codec;
            if codec < whole.len() as u64 && whole[codec as usize] {
                let p = *p;
                let range = if p < k.inputs.len() as u64 {
                    find_range(d, q, whole, (c, g), p as usize, ix, steps)
                } else {
                    None
                };
                match range {
                    Some((low, high)) => {
                        found.push(CopiedRange { plan: q, unit: c, output: g, low, high });
                    },
                    None => return Err(refuse(q, c, g, NO_RANGE, vec![])),
                }
            }
        }
        g += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- What it gives in a run
/// A copied list and its range: the copy is output `output` of unit `unit`, and its numbers are
/// from `low` to `high`. `whole` marks the formats that are signed 32-bit words.
pub ghost struct RangedCopy {
    /// Which formats are signed 32-bit words.
    pub whole: Seq<bool>,
    /// The unit that copies.
    pub unit: int,
    /// Its output.
    pub output: int,
    /// The least number.
    pub low: int,
    /// The largest.
    pub high: int,
}

/// The view of the copy in plan `q`.
// verus-lint: allow(no-new-open-spec): two indices into the plan
pub open spec fn copy_view(d: DeploymentData, q: int, x: RangedCopy) -> View {
    unit_contract(d, q, x.unit).outputs@[x.output].view.den()
}

/// The start found the range of this copy in plan `q`.
// verus-lint: allow(no-new-open-spec): two named facts, which a caller of the lemmas shows
pub open spec fn found_in_range(cx: CodecEnv, d: DeploymentData, q: int, x: RangedCopy) -> bool {
    signed_words(cx, x.whole) && copied_in_range(d, q, x.whole, (x.unit, x.output), x.low, x.high)
}

/// The invocation ran as its contracts say, and unit `c` of it copied exactly.
// verus-lint: allow(no-new-open-spec): what a caller of the lemmas shows of its run, by the names of the core
pub open spec fn ran_and_copied(cx: CodecEnv, d: Deployment, st: PlanInvocation, c: int) -> bool {
    &&& invocation_shape_ok(d, st) && invocation_args_ok(d, st) && events_physical_ok(d, st)
        && events_int_pre(d, st)
    &&& meets_frame(contract_of(d, st.plan, c), cx, st.units[c])
}

/// **Each number of the copy is in the range**, on whichever device it lies, when the call ends.
/// `y`: the word that each number of the copy is, `p`: its place.
pub proof fn lemma_copy_in_range(
    cx: CodecEnv,
    d: DeploymentData,
    st: PlanInvocation,
    x: RangedCopy,
    y: Word,
    p: Point,
)
    requires
        ran_and_copied(cx, d.den(), st, x.unit),
        contracts_named(d, st.plan as int),
        found_in_range(cx, d, st.plan as int, x),
        one_word(copy_view(d, st.plan as int, x), y),
        ({
            let w = copy_view(d, st.plan as int, x);
            in_box(st.args, p, w.rank, w.bounds)
        }),
    ensures
        word_value(exit(st.units[x.unit]), st.args, p, y) matches Some(n) && x.low <= n <= x.high,
{
    let q = st.plan as int;
    let (a, b) = choose|a: CopiedFact, b: CopiedFact| #[trigger]
        copies_fact(d, q, x.whole, a) && #[trigger] copies_fact(d, q, x.whole, b) && (
            a.by as int,
            a.output as int,
        ) == (x.unit, x.output) && (b.by as int, b.output as int) == (x.unit, x.output)
            && says_from(fact_of(d, q, a), x.low) && says_up_to(fact_of(d, q, b), x.high);
    assert(ran(d.den(), st)) by {
        reveal(ran);
    }
    lemma_copied_at(cx, d, st, x.whole, a, y, p);
    lemma_copied_at(cx, d, st, x.whole, b, y, p);
}

/// **And a later unit that reads the copy finds each number in the range**, if no unit in between
/// writes it: `r` is the unit, `v` and `t` how it reads.
pub proof fn lemma_reader_in_range(
    cx: CodecEnv,
    d: DeploymentData,
    st: PlanInvocation,
    x: RangedCopy,
    reader: (int, ViewData, TargetData),
    y: Word,
    p: Point,
)
    requires
        ran_and_copied(cx, d.den(), st, x.unit),
        contracts_named(d, st.plan as int),
        found_in_range(cx, d, st.plan as int, x),
        one_word(copy_view(d, st.plan as int, x), y),
        0 <= x.unit < reader.0 < st.units.len(),
        same_read(reader.1.den(), copy_view(d, st.plan as int, x)),
        reader.1.guards@.len() == 0,
        units_disjoint(d, st.plan as int, x.unit + 1, reader.0, reader.1, reader.2),
        in_box(st.args, p, reader.1.den().rank, reader.1.den().bounds),
    ensures
        word_value(entry(st.units[reader.0]), st.args, p, y) matches Some(n) && x.low <= n
            <= x.high,
{
    let (q, dd, args, c, r) = (st.plan as int, d.den(), st.args, x.unit, reader.0);
    let (v, t) = (reader.1, reader.2);
    lemma_copy_in_range(cx, d, st, x, y, p);
    assert(ran(dd, st)) by {
        reveal(ran);
    }
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len() && args_ok(
        dd,
        st.plan,
        args,
    )) by {
        lemma_plan_den(d, st.plan);
    }
    assert(v.den().guards.len() == 0) by {
        reveal(ViewData::den);
    }
    lemma_units_disjoint(d, st.plan, c + 1, r, v, t);
    lemma_left_to_unit(dd, st, c, r, (v.den(), t.den(), p));
    let cell = v.den().cells[0];
    lemma_word_at_cell(entry(st.units[r]), args, p, y, cell);
    lemma_word_at_cell(exit(st.units[c]), args, p, y, cell);
}

} // verus!
