//! **A weight that a record's entry says is stored has its source**: the part of
//! `stored_entries_sourced` about values that no request changes.
//!
//! Such a fact (`lasting`, in plan-values' `kept_whole`) names the load step. It reads no word, and
//! only parameters that have one value in every plan, so it says the same thing in every record.
//! The first record loads the value and states it. The plan of each later record states it again,
//! whole, or writes nothing in the allocations where it lies. So for a record that reads the value,
//! the source is the last record before it whose plan states it (`lemma_last_stated`): nothing
//! touched the bytes since (`lemma_bytes_left`).
//!
//! `weights_ready` collects the premises:
//!
//! `lasting_stated` and `lasting_fits` are checks of the plans, besides `kept_stated`.
//!
//! `load_states` and `lasting_off_host` are verified startup's checks against the plan that the
//! first record runs (`CheckedLoadPlan::checked`).
//!
//! `loads_first`: only record 0 runs the load plan, by the session's choice of plans.
//!
//! `load_named` comes from the record's names.
//!
//! `record_ranges_from_open` and `records_placed` come from the session's homes
//! (`SessionAllocations`). An ordinary serving record stages its block, so its list has a slot in
//! place of an allocation's home. Both still hold for it, since they only ask that such a home is
//! on a host.
use super::homes::AllocationRange;
use super::host_writes::SessionPlaces;
use coral_collections::ragged::Ragged;
use coral_spec::model::graph::StepId;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use {
    super::values_in_memory::{
        FactPoint, alike, came_from, cell_alike, held, lemma_alike, lemma_points_held,
        lemma_same_place, place_of, points_held,
    },
    super::homes::kept::{
        kept_cell, kept_cell_buffer, kept_allocation_range_ok, kept_allocation_ranges_ok,
        lemma_kept_bytes,
    },
    super::args_given::{ranges_from_open, lemma_device_home_made},
    super::homes::opened::host_row,
    super::homes::{
        allocation_bytes, allocation_fits_range, allocation_ranges_ok, lemma_in_home,
        one_memory_apart, placed,
    },
    super::kept_args::memory_of,
    super::opened::lasting_off_host,
    super::host_writes::records_placed,
    coral_plan_verifier::accesses_in_frame::contracts_safe,
    coral_plan_analysis::contract_check::{contract_safe, event_safe, views_safe},
    coral_plan_ir::data::*,
    coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    coral_plan_ir::facts::lemma_event_den,
    coral_plan_analysis::inside::{cells_in, lemma_view_in, view_fits, view_in},
    coral_plan_dataflow::page_copies::by_param,
    coral_plan_dataflow::kept_covers::{lemma_paged_word, paged},
    coral_plan_dataflow::kept_stated::*,
    coral_plan_dataflow::kept_whole::*,
    coral_plan_analysis::view_own::{cell_own, view_own},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the session says
/// Some entry or exit fact of the plan is lasting.
#[verifier::opaque]
pub open spec fn has_lasting(d: Deployment, p: ExecutionPlan) -> bool {
    ||| exists|x: int| 0 <= x < p.entry.len() && lasting(d, #[trigger] p.entry[x])
    ||| exists|y: int| 0 <= y < p.exit.len() && lasting(d, #[trigger] p.exit[y])
}

/// **Every record 0 to `k` whose plan has a lasting fact names the load step** under the key
/// `(-1, 0)`.
#[verifier::opaque]
pub open spec fn load_named(d: Deployment, r: Run, k: nat, load: StepId) -> bool {
    forall|n: int|
        #![trigger r.invocations[n]]
        0 <= n <= k && n < r.invocations.len() && has_lasting(
            d,
            d.plans[r.invocations[n].plan as int],
        ) ==> r.invocations[n].names.contains_key(ItemKey { group: -1, index: 0 })
            && r.invocations[n].names[ItemKey { group: -1, index: 0 }] == load
}

/// **Only record 0 runs the load plan**: its entry facts are the weights' files in host memory, and
/// a file arrives only at record 0. The session shows it, since it picks each record's plan.
#[verifier::opaque]
pub open spec fn loads_first(r: Run, load: int) -> bool {
    forall|k: int| 0 < k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan != load
}

/// The session's homes for its records.
pub ghost struct RunAllocationRanges {
    /// The homes of each record and of each plan, as `records_placed` reads them.
    pub session_places: SessionPlaces,
    /// The homes of every plan's allocations.
    pub allocation_homes: Ragged<usize>,
    /// The homes as they were made at open.
    pub made: Seq<AllocationRange>,
}

/// **A record's homes come from the homes at open** (`ranges_from_open`). A home on a GPU is the
/// one made in its place. A home on the host may have an inbox's name, or be a staging slot, which
/// then stands in the record's list twice: at its own index and at the allocation's. So nothing
/// here says that a record's homes are disjoint: the homes at open are. A kept value has one home
/// in every plan.
#[verifier::opaque]
pub open spec fn record_ranges_from_open(
    d: DeploymentData,
    r: Run,
    h: RunAllocationRanges,
) -> bool {
    &&& kept_allocation_ranges_ok(d, h.allocation_homes)
    &&& memory_of(d, h.session_places, h.allocation_homes)
    &&& ranges_from_open(d, r, h.session_places, h.made)
    &&& one_memory_apart(h.made)
}

/// The run of a session up to invocation `k`.
pub ghost struct RunUpToInvocation {
    /// The run.
    pub r: Run,
    /// The last finished record.
    pub last_record: nat,
    /// The step whose values the first record loads.
    pub load_step: StepId,
    /// The homes.
    pub homes: RunAllocationRanges,
}

// ---------------------------------------------------------------- One point, two records
/// The two arguments agree on every parameter that has one value in every plan.
#[verifier::opaque]
pub(crate) open spec fn fixed_agree(d: Deployment, a1: Args, a0: Args) -> bool {
    forall|p: ParamId| #[trigger]
        param_fixed(d, p) ==> a1.ints.contains_key(p) && a0.ints.contains_key(p) && a1.ints[p]
            == a0.ints[p]
}

/// The arguments of any two records agree on the fixed parameters, and each agrees with the least
/// arguments.
pub(crate) proof fn lemma_fixed_agree(d: Deployment, q1: nat, a1: Args, q0: nat, a0: Args)
    requires
        args_ok(d, q1, a1) && args_ok(d, q0, a0),
    ensures
        fixed_agree(d, a1, a0) && fixed_agree(d, a1, least_args(d)) && fixed_agree(
            d,
            a0,
            least_args(d),
        ),
{
    reveal(fixed_agree);
    assert forall|p: ParamId| #[trigger] param_fixed(d, p) implies a1.ints.contains_key(p)
        && a0.ints.contains_key(p) && a1.ints[p] == a0.ints[p] && a1.ints[p]
        == d.plans[0].frame.params[p].lo by {
        reveal(param_fixed);
        assert(d.plans[q1 as int].frame.params.contains_key(p)
            && d.plans[q0 as int].frame.params.contains_key(p));
    }
}

/// A sum of terms that read only the point and fixed parameters has a value.
proof fn lemma_sum_value(d: Deployment, args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        fixed_agree(d, args, args),
        n <= ts.len(),
        forall|t: int| 0 <= t < ts.len() ==> of_point(d, (#[trigger] ts[t]).1, pt.len()),
    ensures
        sum_terms(args, pt, ts, n) is Some,
    decreases n,
{
    if n > 0 {
        lemma_sum_value(d, args, pt, ts, (n - 1) as nat);
        reveal(fixed_agree);
        assert(of_point(d, ts[n - 1].1, pt.len()));
    }
}

/// A linear term that reads only the point and fixed parameters has one value at a point, for two
/// arguments that agree.
pub(crate) proof fn lemma_linear_one(d: Deployment, l: Linear, a1: Args, a0: Args, pt: Point)
    requires
        linear_of_point(d, l, pt.len()),
        fixed_agree(d, a1, a0),
    ensures
        alike(l, (a1, pt), (a0, pt)),
        eval_linear(a1, pt, l) == eval_linear(a0, pt, l),
        eval_linear(a1, pt, l) is Some,
{
    reveal(linear_of_point);
    reveal(fixed_agree);
    assert(alike(l, (a1, pt), (a0, pt))) by {
        reveal(alike);
        assert forall|t: int| 0 <= t < l.terms.len() implies var_val(
            a1,
            pt,
            (#[trigger] l.terms[t]).1,
        ) == var_val(a0, pt, l.terms[t].1) by {
            assert(of_point(d, l.terms[t].1, pt.len()));
        }
    }
    lemma_alike(l, (a1, pt), (a0, pt));
    lemma_sum_value(d, a1, pt, l.terms, l.terms.len());
    reveal_with_fuel(sum_strides, 1);
}

/// An affine term of this kind has one value too, in any two memories.
pub(crate) proof fn lemma_term_one(
    d: Deployment,
    a: Affine,
    r1: (Mem, Args),
    r0: (Mem, Args),
    pt: Point,
)
    requires
        term_of_point(d, a, pt.len()),
        fixed_agree(d, r1.1, r0.1),
    ensures
        eval_affine(r1.0, r1.1, pt, a) == eval_affine(r0.0, r0.1, pt, a),
        eval_affine(r1.0, r1.1, pt, a) is Some,
{
    lemma_linear_one(d, a.linear, r1.1, r0.1, pt);
    reveal_with_fuel(sum_words, 1);
}

/// A constant is its value.
proof fn lemma_constant(a: Affine, c: int, m: Mem, args: Args, pt: Point)
    requires
        constant_term(a, c),
    ensures
        eval_affine(m, args, pt, a) == Some(c),
{
    reveal_with_fuel(sum_words, 1);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// A term that reads only fixed parameters has, at every point, its value at the least arguments.
proof fn lemma_params_value(d: Deployment, l: Linear, args: Args, pt: Point)
    requires
        of_params(d, l),
        fixed_agree(d, args, least_args(d)),
    ensures
        eval_linear(args, pt, l) == eval_linear(least_args(d), Seq::empty(), l),
{
    reveal(of_params);
    reveal(fixed_agree);
    assert(alike(l, (args, pt), (least_args(d), Seq::empty()))) by {
        reveal(alike);
        assert forall|t: int| 0 <= t < l.terms.len() implies var_val(
            args,
            pt,
            (#[trigger] l.terms[t]).1,
        ) == var_val(least_args(d), Seq::empty(), l.terms[t].1) by {
            assert(l.terms[t].1 is Param && param_fixed(d, l.terms[t].1->Param_0));
        }
    }
    lemma_alike(l, (args, pt), (least_args(d), Seq::empty()));
}

/// Two bounds that say the same are one number, whichever record reads each.
proof fn lemma_bound_one(d: Deployment, l1: Linear, l0: Linear, a1: Args, a0: Args, pt: Point)
    requires
        linear_of_point(d, l1, pt.len()),
        one_bound(d, l1, l0),
        fixed_agree(d, a1, a0) && fixed_agree(d, a1, least_args(d)) && fixed_agree(
            d,
            a0,
            least_args(d),
        ),
    ensures
        eval_linear(a1, pt, l1) == eval_linear(a0, pt, l0),
{
    reveal(one_bound);
    if l1 == l0 {
        lemma_linear_one(d, l1, a1, a0, pt);
    } else {
        lemma_params_value(d, l1, a1, pt);
        lemma_params_value(d, l0, a0, pt);
    }
}

/// A fact that says the same as a lasting one is lasting.
proof fn lemma_same_lasting(d: Deployment, a1: MemAssert, a0: MemAssert)
    requires
        lasting(d, a1),
        says_same(d, a1, a0),
    ensures
        lasting(d, a0),
{
    reveal(says_same);
    reveal(lasting);
    if let (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) = (a1, a0) {
        assert forall|i: int| 0 <= i < v0.bounds.len() implies linear_of_point(
            d,
            #[trigger] v0.bounds[i],
            v0.rank,
        ) by {
            assert(linear_of_point(d, v1.bounds[i], v1.rank) && one_bound(
                d,
                v1.bounds[i],
                v0.bounds[i],
            ));
            reveal(one_bound);
            reveal(of_params);
            reveal(linear_of_point);
        }
    }
}

/// **A lasting fact and one that says the same have the same box, and their guards hold at the same
/// points.** The guards have values.
proof fn lemma_box_one(
    d: Deployment,
    a1: MemAssert,
    a0: MemAssert,
    r1: (Mem, Args),
    r0: (Mem, Args),
    pt: Point,
)
    requires
        lasting(d, a1),
        says_same(d, a1, a0),
        fixed_agree(d, r1.1, r0.1) && fixed_agree(d, r1.1, least_args(d)) && fixed_agree(
            d,
            r0.1,
            least_args(d),
        ),
        a1 matches MemAssert::Stores { view, .. } && in_box(r1.1, pt, view.rank, view.bounds),
    ensures
        a1 matches MemAssert::Stores { view: v1, .. } && a0 matches MemAssert::Stores {
            view: v0,
            ..
        } && in_box(r0.1, pt, v0.rank, v0.bounds) && guards_defined(r1.0, r1.1, pt, v1.guards) && (
        guards_hold(r1.0, r1.1, pt, v1.guards) ==> guards_hold(r0.0, r0.1, pt, v0.guards)),
{
    reveal(lasting);
    reveal(says_same);
    if let (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) = (a1, a0) {
        assert(pt.len() == v1.rank);
        assert forall|i: int| 0 <= i < v0.rank implies match #[trigger] eval_linear(
            r0.1,
            pt,
            v0.bounds[i],
        ) {
            Some(b) => 0 <= pt[i] < b,
            None => false,
        } by {
            assert(linear_of_point(d, v1.bounds[i], v1.rank) && one_bound(
                d,
                v1.bounds[i],
                v0.bounds[i],
            ));
            lemma_bound_one(d, v1.bounds[i], v0.bounds[i], r1.1, r0.1, pt);
            assert(eval_linear(r1.1, pt, v1.bounds[i]) is Some);
        }
        assert forall|i: int| 0 <= i < v1.guards.len() implies eval_affine(
            r1.0,
            r1.1,
            pt,
            #[trigger] v1.guards[i],
        ) is Some && eval_affine(r1.0, r1.1, pt, v1.guards[i]) == eval_affine(
            r0.0,
            r0.1,
            pt,
            v1.guards[i],
        ) by {
            assert(term_of_point(d, v1.guards[i], v1.rank));
            lemma_term_one(d, v1.guards[i], r1, r0, pt);
        }
    }
}

/// **At a point, a lasting fact names the same element of the same value in every record that names
/// the load step.**
proof fn lemma_name_one(
    d: Deployment,
    a: MemAssert,
    r1: (Mem, Args, Names),
    r0: (Mem, Args, Names),
    pt: Point,
)
    requires
        lasting(d, a),
        fixed_agree(d, r1.1, r0.1),
        a matches MemAssert::Stores { view, .. } && pt.len() == view.rank,
        r1.2.contains_key(ItemKey { group: -1, index: 0 }) && r0.2.contains_key(
            ItemKey { group: -1, index: 0 },
        ),
        r1.2[(ItemKey { group: -1, index: 0 })] == r0.2[(ItemKey { group: -1, index: 0 })],
    ensures
        a matches MemAssert::Stores { target, .. } && target_id(
            r1.0,
            r1.1,
            r1.2,
            target,
            pt,
        ) is Some && target_id(r1.0, r1.1, r1.2, target, pt) == target_id(
            r0.0,
            r0.1,
            r0.2,
            target,
            pt,
        ),
{
    reveal(lasting);
    if let MemAssert::Stores { target, .. } = a {
        lemma_constant(target.group, -1, r1.0, r1.1, pt);
        lemma_constant(target.group, -1, r0.0, r0.1, pt);
        lemma_constant(target.index, 0, r1.0, r1.1, pt);
        lemma_constant(target.index, 0, r0.0, r0.1, pt);
        lemma_term_one(d, target.element, (r1.0, r1.1), (r0.0, r0.1), pt);
    }
}

// ---------------------------------------------------------------- The plan data and what it
// denotes
/// Entry fact `x` of plan `q` has the same buffers in its cells as data and as what the data
/// denote.
pub(crate) proof fn lemma_entry_data(d: DeploymentData, q: int, x: int)
    requires
        0 <= q < d.plans@.len(),
    ensures
        d.den().plans.len() == d.plans@.len(),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
        d.den().plans[q].entry.len() == d.plans@[q].entry@.len(),
        d.den().plans[q].exit.len() == d.plans@[q].exit@.len(),
        0 <= x < d.plans@[q].entry@.len() ==> {
            let a = d.plans@[q].entry@[x];
            &&& d.den().plans[q].entry[x] == a.den()
            &&& a.den() is Stores <==> a is Stores
            &&& a matches AssertData::Stores { view, .. } ==> a.den()->Stores_view == view.den()
                && view.den().cells.len() == view.cells@.len() && forall|c: int|
                0 <= c < view.cells@.len() ==> (#[trigger] view.den().cells[c]).buffer == BufferId(
                    view.cells@[c].buffer.0 as nat,
                )
        },
        forall|y: int|
            0 <= y < d.plans@[q].exit@.len() ==> #[trigger] d.den().plans[q].exit[y]
                == d.plans@[q].exit@[y].den(),
{
    reveal(PlanData::den);
    reveal(AssertData::den);
    reveal(ViewData::den);
    assert(d.den().plans[q] == d.plans@[q].den());
}

// ---------------------------------------------------------------- The record that states it last
/// **The last record before `n` whose plan states `a` whole**, given that the first record's plan
/// does.
proof fn lemma_last_stated(d: DeploymentData, r: Run, n: int, a: AssertData) -> (j: int)
    requires
        0 < n,
        states_whole(d, r.invocations[0].plan as int, a),
    ensures
        0 <= j < n,
        states_whole(d, r.invocations[j].plan as int, a),
        forall|m: int| j < m < n ==> !states_whole(d, (#[trigger] r.invocations[m]).plan as int, a),
    decreases n,
{
    if n == 1 || states_whole(d, r.invocations[n - 1].plan as int, a) {
        n - 1
    } else {
        lemma_last_stated(d, r, n - 1, a)
    }
}

/// **Every plan has the buffers of an entry fact that is not in host memory.** If neither a word
/// nor a parameter says where the fact's value is, the plan also states it or leaves its
/// allocations alone.
pub(crate) proof fn lemma_off_host_kept(d: DeploymentData, at: (int, int), p: int)
    requires
        kept_stated(d),
        0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len() && 0 <= p
            < d.plans@.len(),
        off_host(d, at.0, d.plans@[at.0].entry@[at.1]),
    ensures
        same_buffers(d, at.0, p, d.plans@[at.0].entry@[at.1]),
        place_plain(d.plans@[at.0].entry@[at.1]) && !by_param(d.plans@[at.0].entry@[at.1])
            ==> states(d, p, d.plans@[at.0].entry@[at.1]) || leaves(
            d,
            p,
            d.plans@[at.0].entry@[at.1],
        ),
{
    let (q, x) = at;
    let a = d.plans@[q].entry@[x];
    assert(stated_by(d, q, x, p)) by {
        reveal(kept_stated);
    }
    assert(a is Stores && !cells_on_host(d, q, a)) by {
        reveal(off_host);
        reveal(cells_on_host);
        if let AssertData::Stores { view, .. } = a {
            assert(!on_host(d, q, view.cells@[0].buffer.0));
        }
    }
    // A word says where a value in a page lies, so a plan that restores a page does not concern
    // this one.
    if place_plain(a) && paged(a) {
        let c = lemma_paged_word(a);
        reveal(place_plain);
        assert(a->Stores_view.cells@[c].offset.words@.len() == 0);
    }
}

/// The place of a value of the load step depends on no word, and no parameter names its step.
proof fn lemma_lasting_plain(d: DeploymentData, a: AssertData)
    requires
        lasting(d.den(), a.den()),
    ensures
        place_plain(a) && !by_param(a),
{
    reveal(lasting);
    reveal(place_plain);
    reveal(AssertData::den);
    reveal(ViewData::den);
    assert(a is Stores);
    assert(!by_param(a)) by {
        reveal(coral_plan_units::key_forms::is_param);
        assert(a.den()->Stores_target.group == a->Stores_target.group.den());
    }
    let cs = a->Stores_view.cells@;
    assert forall|c: int| 0 <= c < cs.len() implies (#[trigger] cs[c]).offset.words@.len() == 0 by {
        assert(a.den()->Stores_view.cells[c] == cs[c].den());
        assert(cs[c].den().offset.words.len() == cs[c].offset.words@.len());
    }
}

/// Every plan has the buffers of a lasting entry fact that is not in host memory. A plan that does
/// not state the fact whole leaves them alone.
proof fn lemma_stated_or_left(d: DeploymentData, at: (int, int), p: int)
    requires
        kept_stated(d) && lasting_stated(d),
        0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len() && 0 <= p
            < d.plans@.len(),
        lasting(d.den(), d.plans@[at.0].entry@[at.1].den()),
        off_host(d, at.0, d.plans@[at.0].entry@[at.1]),
    ensures
        same_buffers(d, at.0, p, d.plans@[at.0].entry@[at.1]),
        states_whole(d, p, d.plans@[at.0].entry@[at.1]) || leaves(
            d,
            p,
            d.plans@[at.0].entry@[at.1],
        ),
{
    lemma_off_host_kept(d, at, p);
    lemma_lasting_plain(d, d.plans@[at.0].entry@[at.1]);
    if states(d, p, d.plans@[at.0].entry@[at.1]) {
        reveal(lasting_stated);
    }
}

// ---------------------------------------------------------------- Where it lies
/// Cell `c` of entry fact `x` of plan `q`.
pub ghost struct FactCell {
    /// The plan.
    pub plan: int,
    /// The entry fact.
    pub fact: int,
    /// The cell.
    pub cell: int,
}

impl FactCell {
    /// The cell's buffer.
    // verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
    pub open spec fn buffer(self, d: DeploymentData) -> u64 {
        kept_cell_buffer(d, self.plan, self.fact, self.cell)
    }

    /// The fact is a stored one that is not in host memory, and it has the cell.
    // verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
    pub open spec fn wf(self, d: DeploymentData) -> bool {
        &&& 0 <= self.plan < d.plans@.len() && 0 <= self.fact < d.plans@[self.plan].entry@.len()
        &&& off_host(d, self.plan, d.plans@[self.plan].entry@[self.fact])
        &&& 0 <= self.cell < d.plans@[self.plan].entry@[self.fact]->Stores_view.cells@.len()
    }
}

/// The cell's buffer has one home, and no plan puts anything else there.
proof fn lemma_cell_home(d: DeploymentData, of: Ragged<usize>, c: FactCell)
    requires
        kept_allocation_ranges_ok(d, of),
        c.wf(d),
    ensures
        kept_allocation_range_ok(d, of, c.plan, c.buffer(d)),
        !on_host(d, c.plan, c.buffer(d)),
{
    let a = d.plans@[c.plan].entry@[c.fact];
    reveal(off_host);
    reveal(kept_allocation_ranges_ok);
    assert(!on_host(d, c.plan, a->Stores_view.cells@[c.cell].buffer.0));
    assert(!cells_on_host(d, c.plan, a)) by {
        reveal(cells_on_host);
    }
    assert(kept_cell(d, c.plan, c.fact, c.cell));
}

/// Where record `n` puts its plan's buffers, given the homes that it had.
pub(crate) proof fn lemma_record_homes(
    d: DeploymentData,
    r: Run,
    k: nat,
    h: RunAllocationRanges,
    n: int,
)
    requires
        records_placed(d.den(), r, h.session_places),
        record_ranges_from_open(d, r, h),
        0 <= n <= k && n < r.invocations.len(),
    ensures
        r.invocations[n].plan < d.plans@.len(),
        placed(
            d.plans@[r.invocations[n].plan as int].frame,
            (h.session_places.invocation_homes)(n),
            h.allocation_homes@[r.invocations[n].plan as int],
            r.invocations[n].args,
        ),
        allocation_ranges_ok(
            d.plans@[r.invocations[n].plan as int].frame,
            (h.session_places.invocation_homes)(n),
            h.allocation_homes@[r.invocations[n].plan as int],
        ),
        one_memory_apart(h.made),
        forall|i: int|
            0 <= i < (h.session_places.invocation_homes)(n).len() && !host_row(
                d,
                (#[trigger] (h.session_places.invocation_homes)(n)[i]).device,
            ) ==> i < h.made.len() && (h.session_places.invocation_homes)(n)[i] == h.made[i],
{
    let q = r.invocations[n].plan as int;
    reveal(record_ranges_from_open);
    assert(q < d.plans@.len() && h.session_places.frames[q] == d.plans@[q].frame && (
    h.session_places.allocation_homes)(q) == h.allocation_homes@[q]) by {
        reveal(records_placed);
        reveal(memory_of);
    }
    assert(placed(
        h.session_places.frames[q],
        (h.session_places.invocation_homes)(n),
        (h.session_places.allocation_homes)(q),
        r.invocations[n].args,
    ) && allocation_ranges_ok(
        h.session_places.frames[q],
        (h.session_places.invocation_homes)(n),
        (h.session_places.allocation_homes)(q),
    )) by {
        reveal(records_placed);
    }
    assert forall|i: int|
        0 <= i < (h.session_places.invocation_homes)(n).len() && !host_row(
            d,
            (#[trigger] (h.session_places.invocation_homes)(n)[i]).device,
        ) implies i < h.made.len() && (h.session_places.invocation_homes)(n)[i] == h.made[i] by {
        lemma_device_home_made(d, r, h.session_places, h.made, n, i);
    }
}

/// The home of a kept buffer that is not in host memory is the one that was made at open.
proof fn lemma_home_made(
    d: DeploymentData,
    r: Run,
    k: nat,
    h: RunAllocationRanges,
    c: FactCell,
    n: int,
)
    requires
        records_placed(d.den(), r, h.session_places),
        record_ranges_from_open(d, r, h),
        c.wf(d),
        0 <= n <= k && n < r.invocations.len(),
        same_buffer(d, c.plan, r.invocations[n].plan as int, c.buffer(d)),
    ensures
        ({
            let i = h.allocation_homes@[c.plan][d.plans@[c.plan].frame.buffers@[c.buffer(
                d,
            ) as int].alloc as int] as int;
            &&& 0 <= i < (h.session_places.invocation_homes)(n).len() && i < h.made.len() && (
            h.session_places.invocation_homes)(n)[i] == h.made[i]
            &&& !host_row(d, h.made[i].device)
            &&& h.allocation_homes@[r.invocations[n].plan as int][d.plans@[c.plan].frame.buffers@[c.buffer(
            d) as int].alloc as int] == i
        }),
{
    let (q, b, p) = (c.plan, c.buffer(d), r.invocations[n].plan as int);
    let (f, g, hs) = (d.plans@[q].frame, d.plans@[p].frame, (h.session_places.invocation_homes)(n));
    let al = f.buffers@[b as int].alloc as int;
    lemma_record_homes(d, r, k, h, n);
    assert(kept_allocation_ranges_ok(d, h.allocation_homes)) by {
        reveal(record_ranges_from_open);
    }
    lemma_cell_home(d, h.allocation_homes, c);
    let i = h.allocation_homes@[q][al] as int;
    assert(h.allocation_homes@[p][al] == h.allocation_homes@[q][al]) by {
        reveal(kept_allocation_range_ok);
    }
    assert(allocation_fits_range(g, hs, h.allocation_homes@[p], al)) by {
        reveal(allocation_ranges_ok);
    }
    assert(g.allocs@[al].device == f.allocs@[al].device) by {
        assert(g.allocs@[al].den() == f.allocs@[al].den());
    }
    assert(!host_row(d, hs[i].device));
}

/// **The cell's buffer has the same bytes, from the same address, in every record** whose plan has
/// it.
pub proof fn lemma_cell_stays(
    d: DeploymentData,
    r: Run,
    k: nat,
    h: RunAllocationRanges,
    c: FactCell,
    n: int,
    m: int,
)
    requires
        records_placed(d.den(), r, h.session_places),
        record_ranges_from_open(d, r, h),
        c.wf(d),
        0 <= n <= k && n < r.invocations.len() && 0 <= m <= k && m < r.invocations.len(),
        same_buffer(d, c.plan, r.invocations[n].plan as int, c.buffer(d)) && same_buffer(
            d,
            c.plan,
            r.invocations[m].plan as int,
            c.buffer(d),
        ),
    ensures
        ({
            let (sn, sm, b) = (r.invocations[n], r.invocations[m], BufferId(c.buffer(d) as nat));
            &&& sn.args.base.contains_key(b) && sm.args.base.contains_key(b) && sn.args.base[b]
                == sm.args.base[b]
            &&& buffer_bytes(sn.args, d.plans@[sn.plan as int].frame.den(), b) == buffer_bytes(
                sm.args,
                d.plans@[sm.plan as int].frame.den(),
                b,
            )
        }),
{
    let (sn, sm, b) = (r.invocations[n], r.invocations[m], c.buffer(d));
    let (pn, pm) = (sn.plan as int, sm.plan as int);
    let (hn, hm) = ((h.session_places.invocation_homes)(n), (h.session_places.invocation_homes)(m));
    lemma_record_homes(d, r, k, h, n);
    lemma_record_homes(d, r, k, h, m);
    lemma_home_made(d, r, k, h, c, n);
    lemma_home_made(d, r, k, h, c, m);
    assert(kept_allocation_ranges_ok(d, h.allocation_homes)) by {
        reveal(record_ranges_from_open);
    }
    lemma_cell_home(d, h.allocation_homes, c);
    lemma_kept_bytes(d, h.allocation_homes, c.plan, b, (pn, sn.args, hn), (pm, sm.args, hm));
    reveal(placed);
    assert(super::homes::buffer_placed(
        d.plans@[pn].frame,
        hn,
        h.allocation_homes@[pn],
        sn.args,
        b as int,
    ));
    assert(super::homes::buffer_placed(
        d.plans@[pm].frame,
        hm,
        h.allocation_homes@[pm],
        sm.args,
        b as int,
    ));
    reveal(super::homes::buffer_placed);
}

// ---------------------------------------------------------------- A record that leaves it alone
/// **No other allocation of a record's plan shares a byte with the cell's buffer**, not even a
/// staged one: its home is on a host, or is another of the homes made at open.
proof fn lemma_other_apart(
    d: DeploymentData,
    r: Run,
    k: nat,
    h: RunAllocationRanges,
    c: FactCell,
    m: int,
    b2: u64,
)
    requires
        records_placed(d.den(), r, h.session_places),
        record_ranges_from_open(d, r, h),
        c.wf(d),
        0 <= m <= k && m < r.invocations.len(),
        same_buffer(d, c.plan, r.invocations[m].plan as int, c.buffer(d)),
        b2 < d.plans@[r.invocations[m].plan as int].frame.buffers@.len(),
        d.plans@[r.invocations[m].plan as int].frame.buffers@[b2 as int].alloc
            != d.plans@[r.invocations[m].plan as int].frame.buffers@[c.buffer(d) as int].alloc,
    ensures
        buffer_bytes(
            r.invocations[m].args,
            d.plans@[r.invocations[m].plan as int].frame.den(),
            BufferId(c.buffer(d) as nat),
        ).disjoint(
            buffer_bytes(
                r.invocations[m].args,
                d.plans@[r.invocations[m].plan as int].frame.den(),
                BufferId(b2 as nat),
            ),
        ),
{
    let (st, b) = (r.invocations[m], c.buffer(d));
    let p = st.plan as int;
    let (g, hs, at) = (
        d.plans@[p].frame,
        (h.session_places.invocation_homes)(m),
        h.allocation_homes@[p],
    );
    lemma_record_homes(d, r, k, h, m);
    lemma_home_made(d, r, k, h, c, m);
    let (al, al2) = (g.buffers@[b as int].alloc as int, g.buffers@[b2 as int].alloc as int);
    assert(super::homes::buffer_placed(g, hs, at, st.args, b2 as int)
        && super::homes::buffer_placed(g, hs, at, st.args, b as int)) by {
        reveal(placed);
    }
    assert(0 <= al < g.allocs@.len() && 0 <= al2 < g.allocs@.len()) by {
        reveal(super::homes::buffer_placed);
    }
    let (i, i2) = (at[al] as int, at[al2] as int);
    assert(i != i2 && allocation_fits_range(g, hs, at, al2)) by {
        reveal(allocation_ranges_ok);
        assert(at[al] != at[al2]);
    }
    lemma_in_home(g, hs, at, st.args, b as int);
    lemma_in_home(g, hs, at, st.args, b2 as int);
    assert(allocation_bytes(hs[i]).disjoint(allocation_bytes(hs[i2]))) by {
        if !host_row(d, hs[i2].device) {
            assert(hs[i2] == h.made[i2]);
            reveal(one_memory_apart);
            if i < i2 {
                assert(h.made[i].first + h.made[i].size <= h.made[i2].first || h.made[i2].first
                    + h.made[i2].size <= h.made[i].first);
            } else {
                assert(h.made[i2].first + h.made[i2].size <= h.made[i].first || h.made[i].first
                    + h.made[i].size <= h.made[i2].first);
            }
        }
    }
    let (s1, s2) = (
        buffer_bytes(st.args, g.den(), BufferId(b as nat)),
        buffer_bytes(st.args, g.den(), BufferId(b2 as nat)),
    );
    assert forall|x: Addr| s1.contains(x) implies !s2.contains(x) by {
        assert(allocation_bytes(hs[i]).contains(x));
    }
}

/// If event `at` of a record of plan `p` may store address `y`, then `y` lies in a buffer of the
/// plan that the event writes.
proof fn lemma_write_buffer(
    d: DeploymentData,
    p: int,
    at: (int, int),
    m: Mem,
    args: Args,
    y: Addr,
) -> (w: (int, int, int, int))
    requires
        contracts_safe(d.den()),
        0 <= p < d.plans@.len(),
        plan_event(d.den(), p as nat, at.0, at.1),
        args_ok(d.den(), p as nat, args),
        ints_hold(contract_of(d.den(), p as nat, at.0).events[at.1].int_pre, m, args),
        views_write_bytes(
            m,
            args,
            contract_of(d.den(), p as nat, at.0).events[at.1].writes,
        ).contains(y),
    ensures
        is_write(d, p, w),
        written_buffer(d, p, w) < d.plans@[p].frame.buffers@.len(),
        buffer_bytes(
            args,
            d.plans@[p].frame.den(),
            BufferId(written_buffer(d, p, w) as nat),
        ).contains(y),
{
    let (dd, (u, j)) = (d.den(), at);
    let pl = d.plans@[p];
    let f = pl.frame.den();
    lemma_plan_den(pl);
    assert(dd.plans[p] == pl.den());
    let e = contract_of(dd, p as nat, u).events[j];
    reveal(contracts_safe);
    assert(contract_safe(dd, p as nat, u as nat));
    reveal(contract_safe);
    assert(event_safe(m, args, f, e));
    let ci = pl.units@[u].contract.0;
    assert(ci < d.contracts@.len()) by {
        assert(pl.den().units[u] == pl.units@[u].den());
    }
    lemma_unit_contract(d, p, u);
    let kd = d.contracts@[ci as int];
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[j]);
    assert(e == kd.events@[j].den());
    let i = choose|i: int|
        0 <= i < e.writes.len() && #[trigger] view_write_bytes(m, args, e.writes[i]).contains(y);
    let v = e.writes[i];
    let vd = kd.events@[j].writes@[i];
    assert(v == vd.den());
    reveal(ViewData::den);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(y);
    let c = choose|c: int|
        0 <= c < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[c],
        ).contains(y);
    assert(view_own(m, args, f, v)) by {
        reveal(views_safe);
    }
    assert(cell_own(m, args, f, pt, v.write_units[c])) by {
        reveal(view_own);
        assert(in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards));
    }
    let w = (u, j, i, c);
    assert(v.write_units[c].buffer == BufferId(vd.write_units@[c].buffer.0 as nat));
    assert(written_buffer(d, p, w) == vd.write_units@[c].buffer.0);
    reveal(FrameData::den);
    w
}

/// **If a plan leaves the fact's allocations alone, none of its events may store a byte of the
/// cell's buffer**, by its write views, from any memory `mem` in which its integer facts hold.
/// `ev`: the unit and the event of record `m`'s plan.
pub(crate) proof fn lemma_event_leaves(
    d: DeploymentData,
    r: Run,
    h: RunAllocationRanges,
    c: FactCell,
    m: int,
    ev: (int, int),
    mem: Mem,
)
    requires
        contracts_safe(d.den()),
        records_placed(d.den(), r, h.session_places),
        record_ranges_from_open(d, r, h),
        c.wf(d),
        0 <= m < r.invocations.len(),
        same_buffer(d, c.plan, r.invocations[m].plan as int, c.buffer(d)),
        leaves(d, r.invocations[m].plan as int, d.plans@[c.plan].entry@[c.fact]),
        plan_event(d.den(), r.invocations[m].plan, ev.0, ev.1) && args_ok(
            d.den(),
            r.invocations[m].plan,
            r.invocations[m].args,
        ),
        ints_hold(
            contract_of(d.den(), r.invocations[m].plan, ev.0).events[ev.1].int_pre,
            mem,
            r.invocations[m].args,
        ),
    ensures
        views_write_bytes(
            mem,
            r.invocations[m].args,
            contract_of(d.den(), r.invocations[m].plan, ev.0).events[ev.1].writes,
        ).disjoint(
            buffer_bytes(
                r.invocations[m].args,
                d.plans@[r.invocations[m].plan as int].frame.den(),
                BufferId(c.buffer(d) as nat),
            ),
        ),
{
    let (st, b) = (r.invocations[m], c.buffer(d));
    let p = st.plan as int;
    lemma_record_homes(d, r, m as nat, h, m);
    let al = d.plans@[p].frame.buffers@[b as int].alloc;
    assert(!writes_in(d, p, al)) by {
        reveal(leaves);
        assert(d.plans@[c.plan].entry@[c.fact]->Stores_view.cells@[c.cell].buffer.0 == b);
    }
    let written = views_write_bytes(
        mem,
        st.args,
        contract_of(d.den(), st.plan, ev.0).events[ev.1].writes,
    );
    let bytes = buffer_bytes(st.args, d.plans@[p].frame.den(), BufferId(b as nat));
    assert forall|y: Addr| !(written.contains(y) && bytes.contains(y)) by {
        if written.contains(y) && bytes.contains(y) {
            let w = lemma_write_buffer(d, p, ev, mem, st.args, y);
            let b2 = written_buffer(d, p, w);
            assert(d.plans@[p].frame.buffers@[b2 as int].alloc != al) by {
                reveal(writes_in);
            }
            lemma_other_apart(d, r, m as nat, h, c, m, b2);
        }
    }
}

/// **A record whose plan leaves the fact's allocations alone stores nothing into the cell's
/// buffer.**
pub(crate) proof fn lemma_record_leaves(
    d: DeploymentData,
    r: Run,
    k: nat,
    h: RunAllocationRanges,
    c: FactCell,
    m: int,
    ev: (int, int),
)
    requires
        contracts_safe(d.den()),
        records_placed(d.den(), r, h.session_places),
        record_ranges_from_open(d, r, h),
        c.wf(d),
        0 <= m <= k && m < r.invocations.len(),
        invocation_physical(d.den(), r.invocations[m]),
        same_buffer(d, c.plan, r.invocations[m].plan as int, c.buffer(d)),
        leaves(d, r.invocations[m].plan as int, d.plans@[c.plan].entry@[c.fact]),
        0 <= ev.0 < r.invocations[m].units.len() && 0 <= ev.1
            < r.invocations[m].units[ev.0].events.len(),
    ensures
        r.invocations[m].units[ev.0].events[ev.1].stores.disjoint(
            buffer_bytes(
                r.invocations[m].args,
                d.plans@[r.invocations[m].plan as int].frame.den(),
                BufferId(c.buffer(d) as nat),
            ),
        ),
{
    let (dd, st) = (d.den(), r.invocations[m]);
    let se = st.units[ev.0].events[ev.1];
    let e = contract_of(dd, st.plan, ev.0).events[ev.1];
    lemma_record_homes(d, r, k, h, m);
    lemma_plan_den(d.plans@[st.plan as int]);
    assert(plan_event(dd, st.plan, ev.0, ev.1) && args_ok(dd, st.plan, st.args) && ints_hold(
        e.int_pre,
        se.m0,
        st.args,
    ) && event_ok(e, st.args, se)) by {
        reveal(invocation_physical);
        assert(st.units[ev.0].args == st.args);
    }
    lemma_event_leaves(d, r, h, c, m, ev, se.m0);
}

// ---------------------------------------------------------------- The source
/// What the lemmas below ask of the session, for records 0 to `k`.
#[verifier::opaque]
pub open spec fn weights_ready(d: DeploymentData, w: RunUpToInvocation) -> bool {
    &&& unfinished_physical(d.den(), w.r, w.last_record)
    &&& contracts_safe(d.den()) && lasting_checked(d, w.r.invocations[0].plan as int)
        && lasting_off_host(d, w.r.invocations[0].plan as int)
    &&& loads_first(w.r, w.r.invocations[0].plan as int)
    &&& load_named(d.den(), w.r, w.last_record, w.load_step)
    &&& records_placed(d.den(), w.r, w.homes.session_places) && record_ranges_from_open(
        d,
        w.r,
        w.homes,
    )
}

/// **The buffers of an entry fact that is not in host memory have the same bytes, from the same
/// address, in every finished record**, whatever plan the record runs: every plan has them, and
/// each has one home, which no staging slot takes.
pub proof fn lemma_fact_stays(
    d: DeploymentData,
    w: RunUpToInvocation,
    at: (int, int),
    n: int,
    m: int,
)
    requires
        weights_ready(d, w),
        0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len(),
        off_host(d, at.0, d.plans@[at.0].entry@[at.1]),
        0 <= n <= w.last_record && 0 <= m <= w.last_record,
    ensures
        w.last_record < w.r.invocations.len() && w.r.invocations[n].plan < d.plans@.len()
            && w.r.invocations[m].plan < d.plans@.len(),
        d.plans@[at.0].entry@[at.1] matches AssertData::Stores { view, .. } && forall|c: int|
            0 <= c < view.cells@.len() ==> {
                let (sn, sm, b) = (
                    w.r.invocations[n],
                    w.r.invocations[m],
                    BufferId((#[trigger] view.cells@[c]).buffer.0 as nat),
                );
                &&& sn.args.base.contains_key(b) && sm.args.base.contains_key(b) && sn.args.base[b]
                    == sm.args.base[b]
                &&& buffer_bytes(sn.args, d.den().plans[sn.plan as int].frame, b) == buffer_bytes(
                    sm.args,
                    d.den().plans[sm.plan as int].frame,
                    b,
                )
            },
{
    let RunUpToInvocation { r, last_record: k, homes: h, .. } = w;
    let (q, x) = at;
    reveal(weights_ready);
    assert(k < r.invocations.len()) by {
        reveal(unfinished_physical);
    }
    lemma_record_homes(d, r, k, h, n);
    lemma_record_homes(d, r, k, h, m);
    let (pn, pm) = (r.invocations[n].plan as int, r.invocations[m].plan as int);
    lemma_off_host_kept(d, at, pn);
    lemma_off_host_kept(d, at, pm);
    lemma_entry_data(d, pn, 0);
    lemma_entry_data(d, pm, 0);
    let a = d.plans@[q].entry@[x];
    assert(a is Stores) by {
        reveal(off_host);
    }
    if let AssertData::Stores { view, .. } = a {
        assert forall|c: int| 0 <= c < view.cells@.len() implies {
            let (sn, sm, b) = (
                r.invocations[n],
                r.invocations[m],
                BufferId((#[trigger] view.cells@[c]).buffer.0 as nat),
            );
            &&& sn.args.base.contains_key(b) && sm.args.base.contains_key(b) && sn.args.base[b]
                == sm.args.base[b]
            &&& buffer_bytes(sn.args, d.den().plans[sn.plan as int].frame, b) == buffer_bytes(
                sm.args,
                d.den().plans[sm.plan as int].frame,
                b,
            )
        } by {
            let fc = FactCell { plan: q, fact: x, cell: c };
            assert(view.cells@[c].buffer.0 == fc.buffer(d));
            assert(same_buffer(d, q, pn, fc.buffer(d)) && same_buffer(d, q, pm, fc.buffer(d))) by {
                reveal(same_buffers);
            }
            lemma_cell_stays(d, r, k, h, fc, n, m);
        }
    }
}

/// The bytes of the cell at a point, in the memory and arguments of record `n`, lie in its buffer.
/// In any memory of record `j` they are the same bytes, at the same address.
proof fn lemma_cell_bytes(
    d: DeploymentData,
    w: RunUpToInvocation,
    c: FactCell,
    n: int,
    j: int,
    ms: (Mem, Mem),
    pt: Point,
)
    requires
        records_placed(d.den(), w.r, w.homes.session_places),
        record_ranges_from_open(d, w.r, w.homes),
        lasting_fits(d),
        c.wf(d),
        lasting(d.den(), d.plans@[c.plan].entry@[c.fact].den()),
        0 <= n <= w.last_record && n < w.r.invocations.len() && 0 <= j <= w.last_record && j
            < w.r.invocations.len(),
        w.r.invocations[n].plan == c.plan,
        args_ok(d.den(), w.r.invocations[n].plan, w.r.invocations[n].args) && args_ok(
            d.den(),
            w.r.invocations[j].plan,
            w.r.invocations[j].args,
        ),
        same_buffer(d, c.plan, c.plan, c.buffer(d)) && same_buffer(
            d,
            c.plan,
            w.r.invocations[j].plan as int,
            c.buffer(d),
        ),
        d.plans@[c.plan].entry@[c.fact].den() matches MemAssert::Stores { view, .. } && in_box(
            w.r.invocations[n].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        d.plans@[c.plan].entry@[c.fact].den() matches MemAssert::Stores { view, .. } && {
            let cell = view.cells[c.cell];
            &&& cell_alike(
                cell,
                ms.0,
                (w.r.invocations[n].args, pt),
                ms.1,
                (w.r.invocations[j].args, pt),
            )
            &&& cell_bytes(ms.1, w.r.invocations[j].args, pt, cell) == cell_bytes(
                ms.0,
                w.r.invocations[n].args,
                pt,
                cell,
            )
            &&& cell_bytes(ms.0, w.r.invocations[n].args, pt, cell).subset_of(
                buffer_bytes(
                    w.r.invocations[n].args,
                    d.plans@[c.plan].frame.den(),
                    BufferId(c.buffer(d) as nat),
                ),
            )
        },
{
    let RunUpToInvocation { r, last_record: k, homes: h, .. } = w;
    let (sn, sj) = (r.invocations[n], r.invocations[j]);
    let a = d.plans@[c.plan].entry@[c.fact];
    lemma_entry_data(d, c.plan, c.fact);
    lemma_cell_stays(d, r, k, h, c, n, j);
    assert(view_fits(d.plans@[c.plan].frame, a->Stores_view)) by {
        reveal(lasting_fits);
    }
    lemma_view_in(d.den(), sn.plan, sn.args, ms.0, d.plans@[c.plan].frame, a->Stores_view);
    if let MemAssert::Stores { view, .. } = a.den() {
        let cell = view.cells[c.cell];
        assert(cell.buffer == BufferId(c.buffer(d) as nat));
        lemma_fixed_agree(d.den(), sn.plan, sn.args, sj.plan, sj.args);
        assert(term_of_point(d.den(), cell.offset, pt.len())) by {
            reveal(lasting);
        }
        lemma_term_one(d.den(), cell.offset, (ms.0, sn.args), (ms.1, sj.args), pt);
        lemma_linear_one(d.den(), cell.offset.linear, sn.args, sj.args, pt);
        reveal(cell_alike);
        reveal(view_in);
        reveal(cells_in);
        assert(cells_in(ms.0, sn.args, d.plans@[c.plan].frame.den(), pt, view.cells));
    }
}

/// **Nothing touched the fact's bytes since the last record that states it.**
proof fn lemma_bytes_left(
    d: DeploymentData,
    w: RunUpToInvocation,
    nx: (int, int),
    j: int,
    pt: Point,
)
    requires
        weights_ready(d, w),
        0 <= j < nx.0 <= w.last_record,
        0 <= nx.1 < entry_of(d.den(), w.r, nx.0).len(),
        lasting(d.den(), entry_of(d.den(), w.r, nx.0)[nx.1]),
        off_host(
            d,
            w.r.invocations[nx.0].plan as int,
            d.plans@[w.r.invocations[nx.0].plan as int].entry@[nx.1],
        ),
        forall|m: int|
            j < m < nx.0 ==> !states_whole(
                d,
                (#[trigger] w.r.invocations[m]).plan as int,
                d.plans@[w.r.invocations[nx.0].plan as int].entry@[nx.1],
            ),
        entry_of(d.den(), w.r, nx.0)[nx.1] matches MemAssert::Stores { view, .. } && in_box(
            w.r.invocations[nx.0].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        entry_of(d.den(), w.r, nx.0)[nx.1] matches MemAssert::Stores { view, .. } && {
            let (m1, m0) = (
                invocation_entry(w.r.invocations[nx.0]),
                invocation_exit(w.r.invocations[j]),
            );
            &&& forall|c: int|
                0 <= c < view.cells.len() ==> cell_alike(
                    #[trigger] view.cells[c],
                    m1,
                    (w.r.invocations[nx.0].args, pt),
                    m0,
                    (w.r.invocations[j].args, pt),
                )
            &&& protected(w.r, j, nx.0, cells_bytes(m0, w.r.invocations[j].args, pt, view.cells))
        },
{
    let RunUpToInvocation { r, last_record: k, homes: h, .. } = w;
    reveal(weights_ready);
    let ((n, x), dd) = (nx, d.den());
    let (sn, sj) = (r.invocations[n], r.invocations[j]);
    let (m1, m0) = (invocation_entry(sn), invocation_exit(sj));
    let q = sn.plan as int;
    lemma_finished_invocations(dd, r, k);
    assert(k < r.invocations.len()) by {
        reveal(unfinished_physical);
    }
    lemma_record_homes(d, r, k, h, n);
    lemma_entry_data(d, q, x);
    let a = d.plans@[q].entry@[x];
    assert(invocation_physical(dd, r.invocations[n]));
    assert(invocation_physical(dd, r.invocations[j]));
    assert(args_ok(dd, sn.plan, sn.args) && args_ok(dd, sj.plan, sj.args)) by {
        reveal(invocation_physical);
    }
    if let MemAssert::Stores { view, .. } = a.den() {
        assert forall|c: int, i: int|
            0 <= c < view.cells.len() && j <= i <= n implies #[trigger] same_buffer(
            d,
            q,
            r.invocations[i].plan as int,
            FactCell { plan: q, fact: x, cell: c }.buffer(d),
        ) by {
            lemma_record_homes(d, r, k, h, i);
            lemma_stated_or_left(d, (q, x), r.invocations[i].plan as int);
            reveal(same_buffers);
            assert(a->Stores_view.cells@[c].buffer.0 == FactCell {
                plan: q,
                fact: x,
                cell: c,
            }.buffer(d));
        }
        assert forall|c: int| 0 <= c < view.cells.len() implies cell_alike(
            #[trigger] view.cells[c],
            m1,
            (sn.args, pt),
            m0,
            (sj.args, pt),
        ) by {
            let fc = FactCell { plan: q, fact: x, cell: c };
            assert(same_buffer(d, q, r.invocations[j].plan as int, fc.buffer(d)) && same_buffer(
                d,
                q,
                r.invocations[n].plan as int,
                fc.buffer(d),
            ));
            lemma_cell_bytes(d, w, fc, n, j, (m1, m0), pt);
        }
        let bytes = cells_bytes(m0, sj.args, pt, view.cells);
        assert forall|m: int, u: int, e: int|
            #![trigger r.invocations[m].units[u].events[e]]
            j < m < n && 0 <= u < r.invocations[m].units.len() && 0 <= e
                < r.invocations[m].units[u].events.len() implies r.invocations[m].units[u].events[e].stores.disjoint(
        bytes) by {
            let stores = r.invocations[m].units[u].events[e].stores;
            assert(invocation_physical(dd, r.invocations[m]));
            lemma_record_homes(d, r, k, h, m);
            lemma_stated_or_left(d, (q, x), r.invocations[m].plan as int);
            assert forall|y: Addr| !(stores.contains(y) && bytes.contains(y)) by {
                if stores.contains(y) && bytes.contains(y) {
                    let c = choose|c: int|
                        0 <= c < view.cells.len() && #[trigger] cell_bytes(
                            m0,
                            sj.args,
                            pt,
                            view.cells[c],
                        ).contains(y);
                    let fc = FactCell { plan: q, fact: x, cell: c };
                    assert(same_buffer(d, q, r.invocations[j].plan as int, fc.buffer(d))
                        && same_buffer(d, q, r.invocations[n].plan as int, fc.buffer(d))
                        && same_buffer(d, q, r.invocations[m].plan as int, fc.buffer(d)));
                    lemma_cell_bytes(d, w, fc, n, j, (m1, m0), pt);
                    lemma_cell_stays(d, r, k, h, fc, n, m);
                    lemma_record_leaves(d, r, k, h, fc, m, (u, e));
                }
            }
        }
    }
}

/// Two finished records agree on the fixed parameters.
proof fn lemma_record_agree(d: Deployment, r: Run, k: nat, n: int, j: int)
    requires
        unfinished_physical(d, r, k),
        0 <= n <= k && 0 <= j <= k,
    ensures
        fixed_agree(d, r.invocations[n].args, r.invocations[j].args) && fixed_agree(
            d,
            r.invocations[n].args,
            least_args(d),
        ) && fixed_agree(d, r.invocations[j].args, least_args(d)),
{
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, r.invocations[n]) && invocation_physical(d, r.invocations[j]));
    reveal(invocation_physical);
    lemma_fixed_agree(
        d,
        r.invocations[n].plan,
        r.invocations[n].args,
        r.invocations[j].plan,
        r.invocations[j].args,
    );
}

/// **The guards of a lasting fact have values at every point of its box**, at the arguments of a
/// finished record and in any memory: they read no word, and each parameter in them has one value
/// in every plan.
pub proof fn lemma_lasting_guards(
    d: Deployment,
    r: Run,
    k: nat,
    n: int,
    a: MemAssert,
    m: Mem,
    pt: Point,
)
    requires
        unfinished_physical(d, r, k),
        0 <= n <= k,
        lasting(d, a),
        a matches MemAssert::Stores { view, .. } && in_box(
            r.invocations[n].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        a matches MemAssert::Stores { view, .. } && guards_defined(
            m,
            r.invocations[n].args,
            pt,
            view.guards,
        ),
{
    lemma_record_agree(d, r, k, n, n);
    assert(says_same(d, a, a)) by {
        reveal(says_same);
        reveal(lasting);
        reveal(one_bound);
    }
    let at = (m, r.invocations[n].args);
    lemma_box_one(d, a, a, at, at, pt);
}

/// One point of `lemma_lasting_sourced`: exit fact `y` of record `j`, which says the same, left
/// what the point reads.
proof fn lemma_point_left(
    d: DeploymentData,
    w: RunUpToInvocation,
    nx: (int, int),
    jy: (int, int),
    pt: Point,
)
    requires
        weights_ready(d, w),
        0 <= jy.0 < nx.0 <= w.last_record,
        0 <= nx.1 < entry_of(d.den(), w.r, nx.0).len() && 0 <= jy.1 < exit_of(
            d.den(),
            w.r,
            jy.0,
        ).len(),
        lasting(d.den(), entry_of(d.den(), w.r, nx.0)[nx.1]),
        says_same(d.den(), entry_of(d.den(), w.r, nx.0)[nx.1], exit_of(d.den(), w.r, jy.0)[jy.1]),
        off_host(
            d,
            w.r.invocations[nx.0].plan as int,
            d.plans@[w.r.invocations[nx.0].plan as int].entry@[nx.1],
        ),
        forall|m: int|
            jy.0 < m < nx.0 ==> !states_whole(
                d,
                (#[trigger] w.r.invocations[m]).plan as int,
                d.plans@[w.r.invocations[nx.0].plan as int].entry@[nx.1],
            ),
        entry_of(d.den(), w.r, nx.0)[nx.1] matches MemAssert::Stores { view, .. } && point_ok(
            invocation_entry(w.r.invocations[nx.0]),
            w.r.invocations[nx.0].args,
            view,
            pt,
        ),
    ensures
        entry_of(d.den(), w.r, nx.0)[nx.1] matches MemAssert::Stores { view, target } && {
            let (m1, sn) = (invocation_entry(w.r.invocations[nx.0]), w.r.invocations[nx.0]);
            target_id(m1, sn.args, sn.names, target, pt) is Some && held(
                d.den(),
                w.r,
                nx.0,
                place_of(m1, sn.args, view, pt),
                target_id(m1, sn.args, sn.names, target, pt)->Some_0,
            )
        },
{
    let RunUpToInvocation { r, last_record: k, homes: h, .. } = w;
    reveal(weights_ready);
    let ((n, x), (j, y), dd) = (nx, jy, d.den());
    let (sn, sj) = (r.invocations[n], r.invocations[j]);
    let (m1, m0) = (invocation_entry(sn), invocation_exit(sj));
    let (a1, a0) = (entry_of(dd, r, n)[x], exit_of(dd, r, j)[y]);
    lemma_bytes_left(d, w, nx, j, pt);
    lemma_record_agree(dd, r, k, n, j);
    lemma_box_one(dd, a1, a0, (m1, sn.args), (m0, sj.args), pt);
    lemma_same_lasting(dd, a1, a0);
    let key = ItemKey { group: -1, index: 0 };
    assert(sn.names.contains_key(key) && sj.names.contains_key(key) && sn.names[key]
        == sj.names[key]) by {
        assert(k < r.invocations.len()) by {
            reveal(unfinished_physical);
        }
        reveal(load_named);
        reveal(has_lasting);
        assert(has_lasting(dd, dd.plans[r.invocations[n].plan as int]));
        assert(has_lasting(dd, dd.plans[r.invocations[j].plan as int]));
    }
    lemma_name_one(dd, a1, (m1, sn.args, sn.names), (m0, sj.args, sj.names), pt);
    reveal(says_same);
    if let (
        MemAssert::Stores { view: v1, target: t1 },
        MemAssert::Stores { view: v0, target: t0 },
    ) = (a1, a0) {
        assert(linear_of_point(dd, v1.lane, pt.len())) by {
            reveal(lasting);
        }
        lemma_linear_one(dd, v1.lane, sn.args, sj.args, pt);
        assert(target_id(m0, sj.args, sj.names, t0, pt) == target_id(
            m0,
            sj.args,
            sj.names,
            t1,
            pt,
        ));
        let (reader, writer) = (
            FactPoint { record: n, fact: x, at: pt },
            FactPoint { record: j, fact: y, at: pt },
        );
        assert(came_from(dd, r, reader, writer)) by {
            reveal(came_from);
        }
        lemma_same_place(dd, r, reader, writer);
    }
}

/// **A stored entry fact that says the same thing in every record has its source**: a weight, in
/// every record after the one that loaded it.
pub proof fn lemma_lasting_sourced(d: DeploymentData, w: RunUpToInvocation, nx: (int, int))
    requires
        weights_ready(d, w),
        0 < nx.0 <= w.last_record,
        0 <= nx.1 < entry_of(d.den(), w.r, nx.0).len(),
        lasting(d.den(), entry_of(d.den(), w.r, nx.0)[nx.1]),
    ensures
        entry_sourced(d.den(), w.r, nx.0, nx.1),
{
    let RunUpToInvocation { r, last_record: k, homes: h, .. } = w;
    reveal(weights_ready);
    let ((n, x), dd) = (nx, d.den());
    let sn = r.invocations[n];
    let q = sn.plan as int;
    assert(k < r.invocations.len()) by {
        reveal(unfinished_physical);
    }
    lemma_record_homes(d, r, k, h, n);
    lemma_entry_data(d, q, x);
    let a = d.plans@[q].entry@[x];
    assert(off_host(d, q, a)) by {
        reveal(loads_first);
        reveal(lasting_off_host);
    }
    assert(states_whole(d, r.invocations[0].plan as int, a)) by {
        reveal(load_states);
    }
    lemma_record_agree(dd, r, k, n, n);
    assert(says_same(dd, a.den(), a.den())) by {
        reveal(says_same);
        reveal(lasting);
        reveal(one_bound);
    }
    let j = lemma_last_stated(d, r, n, a);
    let p = r.invocations[j].plan as int;
    lemma_record_homes(d, r, k, h, j);
    lemma_entry_data(d, p, 0);
    reveal(states_whole);
    let y = choose|y: int|
        0 <= y < d.plans@[p].exit@.len() && says_same(
            d.den(),
            a.den(),
            #[trigger] d.plans@[p].exit@[y].den(),
        );
    assert(exit_of(dd, r, j)[y] == d.plans@[p].exit@[y].den());
    assert(points_held(dd, r, n, a.den())) by {
        reveal(points_held);
        if let MemAssert::Stores { view, target } = a.den() {
            let m1 = invocation_entry(sn);
            assert forall|pt: Point| #[trigger]
                in_box(sn.args, pt, view.rank, view.bounds) implies guards_defined(
                m1,
                sn.args,
                pt,
                view.guards,
            ) && (guards_hold(m1, sn.args, pt, view.guards) ==> target_id(
                m1,
                sn.args,
                sn.names,
                target,
                pt,
            ) is Some && held(
                dd,
                r,
                n,
                place_of(m1, sn.args, view, pt),
                target_id(m1, sn.args, sn.names, target, pt)->Some_0,
            )) by {
                lemma_box_one(dd, a.den(), a.den(), (m1, sn.args), (m1, sn.args), pt);
                if guards_hold(m1, sn.args, pt, view.guards) {
                    lemma_point_left(d, w, nx, (j, y), pt);
                }
            }
        } else {
            reveal(lasting);
        }
    }
    lemma_points_held(dd, r, n, x);
}

} // verus!
