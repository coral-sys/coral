//! Which stored values a plan may start from: **every stored entry fact is a word of its record, a
//! value of the load step, or of a kind of state that the library lists.** For Coral's own kinds a
//! session has a source for each; whether it has one for another is verified startup's question
//! (coral-runtime-execution, `VerifiedStartup`).
//!
//! A session runs one plan after another. Each value that a record's entry says is stored has to
//! come from somewhere: it arrives with the record, or an earlier record left it. This check
//! refuses a fact of any kind but these, each with the engine's proof that takes it
//! (coral-runtime-execution, `session/`):
//!
//! - a request's words in host memory (`request_word`), named by a step of the record itself
//!   (`names_own_items`): they arrive with the record;
//! - a value of the load step that says the same in every record (`lasting`): a weight's file in
//!   host memory (`weight_file`), which arrives with the first record, so verified startup lets the
//!   load plan alone read it (`lasting_off_host`); or a value kept on a device (`off_host`), which
//!   the first record loads (`lemma_lasting_sourced`);
//! - a value that some kind of the library's list keeps between records
//!   (`stores::StoreList::knows`): Coral's own are the rows of a page pool, a request's part of a
//!   buffer and an output kept on the GPU (`std_stores`). The kind brings the proof that an earlier
//!   record left it (coral-runtime-table-checks, `stores::StoreSourced`), and no kind is named
//!   here;
//! - a value that an earlier copy left in the host's memory (`host_cache_value`), which no kind of
//!   the list keeps.
//!
//! **Which plan a fact of the last two sorts may stand in.** The record of a plan that only writes
//! tables, loads or copies (`updates_only`) names no step but the load's, so its steps cannot say
//! whose value it reads. Such a plan may start from a kept value only if the fact names the row by
//! a parameter (`page_copies::by_param`): then the record's numbers say whose it is. A fact of that
//! form stands in no other plan, and every other kept value stands in no `updates_only` plan.
//!
//! **And no fact is of two kinds of the list** (`stores::StoreList::alone`): each of the two could
//! leave it to the other, and no check would judge it.
//!
//! **What it does not say**: that the value was written. The checks of each kind do: `load_states`
//! at verified startup for what the load step gives, and a kind's own sentence for what it keeps
//! (`stores::StoreSpec::kept_by_plans`). `kept_stated` alone does not: it lets every plan leave a
//! value alone, so it accepts a plan that reads a value which nobody writes.
//!
//! **A limit**: no check refuses a deployment that reads the rows of a request's input in its
//! buffer part and has no plan that takes an input in. `buffer_parts_followed` asks a plan of that
//! kind to state them, not that there is one, and verified startup judges each plan by itself. A
//! session of such a deployment has no plan for a request's first record.
//!
//! So any other value kept from one step to the next in a buffer of one place is refused, even by a
//! plan that writes it back: nothing in the plan says whose value it is. A plan for one request at
//! a time names a buffer part with one value, and keeps its addresses.
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{host_cache_value, place_plain, request_word, weight_file};
use crate::kept_stated::{
    host_cache_value_x, find_kind_at, check_place_plain, request_word_x, weight_file_x,
};
#[cfg(verus_keep_ghost)]
use crate::kept_whole::{lasting, off_host};
#[cfg(verus_keep_ghost)]
use crate::page_copies::{by_param, page_by_params};
use crate::page_copies::{by_param_x, page_by_params_x};
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::state_by_params;
use crate::recurrent_state_copies::state_by_params_x;
use crate::kept_whole::{lasting_x, off_host_x};
#[cfg(verus_keep_ghost)]
use crate::request_plans::{by_request, computes};
use crate::request_plans::{does_compute, runs_last_step};
use crate::stores::StoreList;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_units::key_forms::check_is_constant;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_const;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Refused: a stored entry fact is no word of its record, no value of the load step and of no kind
/// that the library lists (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_KIND: &'static str =
    "an entry fact stores a value that is no request's word of the record's own steps, no value of the load step, and of no kind of state that the library keeps between records, or its plan runs no step: no session has a source for it";

/// Refused: two kinds of the library's list are about one stored entry fact (`values` = the entry
/// fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_TWO_KINDS: &'static str =
    "two kinds of state that the library keeps are about one entry fact: neither alone has to judge it";

/// Refused: a stored entry fact about a weight is of none of the kinds: not a value of the load
/// step that says the same in every record, all in host memory (its file) or all on devices
/// (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WEIGHT: &'static str =
    "an entry fact about a weight has not one box, guards and name in every record, or lies in host memory and on devices at once";

/// The fact's key is one that the names of its own record's steps have: the record's token rows
/// (group -2) in a plan that computes, or the request's positions (group 0) in a plan that computes
/// nothing and so takes a request's input in. A word of an earlier step does not arrive again, and
/// host memory keeps none; a record that updates a table names no step but the load's.
///
/// It does not ask that the key's index and the fact's box stay inside the record's rows, which are
/// known with the record: the check of the record's client leaves (`check_leaves`) refuses, before
/// the record is sent, one where a point of the fact names no step of it.
// verus-lint: allow(no-new-open-spec): two key forms, which the engine's proof reads with the record's names
pub open spec fn names_own_items(d: DeploymentData, q: int, a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && if computes(d.plans@[q]) {
        is_const(target.group.den(), -2)
    } else {
        is_const(target.group.den(), 0)
    }
}

/// Plan `p` only writes tables, or loads: it computes no value, and names neither a request's input
/// nor the step before.
// verus-lint: allow(no-new-open-spec): two facts of the plan, by which the engine tells its records apart
pub open spec fn updates_only(p: PlanData) -> bool {
    !computes(p) && !by_request(p)
}

/// Entry fact `a` of plan `q` is known. It is one of these:
/// - a request's word of the record's own steps, at a place that no word names;
/// - a value of the load step: a weight's file, or a value on devices;
/// - a value that a kind of `S` keeps between records. Where the fact names its row by a parameter
///   (`page_copies::by_param`), the plan is a copy (`updates_only`), and the value is a page or a
///   state on the card. Where it does not, the plan is not `updates_only`;
/// - a value that an earlier copy left in the host's memory (`host_cache_value`), which no kind of
///   `S` keeps, in a plan that is `updates_only`.
// verus-lint: allow(no-new-open-spec): the four cases, which the engine's proof takes one by one
pub open spec fn kind_known<S: StoreList>(d: DeploymentData, q: int, a: AssertData) -> bool {
    ||| request_word(d, q, a) && names_own_items(d, q, a) && place_plain(a)
    ||| lasting(d.den(), a.den()) && (weight_file(d, q, a) || off_host(d, q, a))
    ||| S::knows(a) && (if by_param(a) {
        updates_only(d.plans@[q]) && (page_by_params(a) || state_by_params(a))
    } else {
        !updates_only(d.plans@[q])
    })
    ||| host_cache_value(d, q, a) && updates_only(d.plans@[q])
}

/// **Every stored entry fact of every plan is known, by the words, the load step or a kind of the
/// library's list**, and of no two kinds of the list.
#[verifier::opaque]
pub open spec fn entry_kinds_known<S: StoreList>(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && (
        #[trigger] d.plans@[q].entry@[x]) is Stores ==> kind_known::<S>(d, q, d.plans@[q].entry@[x])
            && S::alone(d.plans@[q].entry@[x])
}

/// What the kinds ask of a plan itself. It is asked once for all facts of the plan: each answer
/// takes a walk over its units and facts, and a plan that copies pages has thousands of both.
struct OfPlan {
    /// `computes`.
    computes: bool,
    /// `updates_only`.
    updates_only: bool,
}

impl OfPlan {
    /// These are the answers for `p`.
    spec fn is_of(self, p: PlanData) -> bool {
        self.computes == computes(p) && self.updates_only == updates_only(p)
    }

    /// Asks plan `p`.
    fn ask(p: &PlanData, steps: &mut u64) -> (r: OfPlan)
        ensures
            r.is_of(*p),
    {
        count(steps, p.units.len() as u64);
        count(steps, p.entry.len() as u64);
        count(steps, p.exit.len() as u64);
        let computes = does_compute(p);
        let updates_only = !computes && match runs_last_step(p) {
            Some(b) => !b,
            None => false,
        };
        OfPlan { computes, updates_only }
    }
}

/// `names_own_items` of a fact in a plan that computes, or does not.
fn check_own_word(a: &AssertData, computing: bool) -> (r: bool)
    ensures
        r == (a matches AssertData::Stores { target, .. } && if computing {
            is_const(target.group.den(), -2)
        } else {
            is_const(target.group.den(), 0)
        }),
{
    match a {
        AssertData::Stores { target, .. } => if computing {
            check_is_constant(&target.group, -2)
        } else {
            check_is_constant(&target.group, 0)
        },
        _ => false,
    }
}

/// `kind_known`, soundly.
fn check_kind_known<S: StoreList>(
    d: &DeploymentData,
    q: usize,
    a: &AssertData,
    plan: &OfPlan,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        plan.is_of(d.plans@[q as int]),
    ensures
        r ==> kind_known::<S>(*d, q as int, *a),
{
    let lasts = lasting_x(d, a, steps);
    let own = request_word_x(d, q, a, steps) && check_own_word(a, plan.computes)
        && check_place_plain(a);
    if own || (lasts && (weight_file_x(d, q, a, steps) || off_host_x(d, q, a, steps))) {
        return true;
    }
    if !by_param_x(a) {
        return S::knows_x(a, steps) && !plan.updates_only;
    }
    plan.updates_only && (host_cache_value_x(d, q, a, steps) || (S::knows_x(a, steps) && (
    page_by_params_x(a) || state_by_params_x(a))))
}

/// The cause that a stored entry fact of no kind is refused for: a weight's has its own.
fn cause_of(d: &DeploymentData, a: &AssertData) -> (r: &'static str) {
    match a {
        AssertData::Stores {
            target,
            ..
        } if matches!(find_kind_at(d, &target.node), Some(OpKindData::Weight)) => CAUSE_WEIGHT,
        _ => CAUSE_NO_KIND,
    }
}

/// The refusal of entry fact `x` of plan `q`.
fn refuse(q: usize, x: usize, cause: &'static str) -> Refusal {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values: vec![x as i64],
    }
}

/// **Every stored entry fact has a kind, and one alone**: `entry_kinds_known`, or the refusal
/// naming the plan and the fact.
pub fn check_entry_kinds<S: StoreList>(d: &DeploymentData, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> entry_kinds_known::<S>(*d),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() && (
                #[trigger] d.plans@[i].entry@[x]) is Stores ==> kind_known::<S>(
                    *d,
                    i,
                    d.plans@[i].entry@[x],
                ) && S::alone(d.plans@[i].entry@[x]),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let plan = OfPlan::ask(&d.plans[q], steps);
        let mut x: usize = 0;
        while x < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                plan.is_of(d.plans@[q as int]),
                x <= es@.len(),
                forall|i: int|
                    0 <= i < x && (#[trigger] es@[i]) is Stores ==> kind_known::<S>(
                        *d,
                        q as int,
                        es@[i],
                    ) && S::alone(es@[i]),
            decreases es@.len() - x,
        {
            count(steps, 1);
            if matches!(es[x], AssertData::Stores { .. }) {
                if !check_kind_known::<S>(d, q, &es[x], &plan, steps) {
                    return Err(refuse(q, x, cause_of(d, &es[x])));
                }
                if !S::alone_x(&es[x], steps) {
                    return Err(refuse(q, x, CAUSE_TWO_KINDS));
                }
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(entry_kinds_known);
    }
    Ok(())
}

} // verus!
