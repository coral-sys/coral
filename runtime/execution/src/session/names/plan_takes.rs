//! **A plan fits the kind of record that the session runs with it** (`plan_takes`), decided once
//! for each plan when the session opens (`open_kind`). A key of a plan is a group and an index, and
//! a record's names map gives a step to some keys only. Which ones depends on what the record does
//! ([`InvocationKind`]). The plan verifier's `key_forms_ok` says that every key has a known form.
//! This file says that the forms which a plan uses are among those that its records' names map
//! names.
//!
//! What each kind of record names (`frame_names`, `frame_names/last_step.rs`), and so what is
//! refused:
//!
//! `Load`: only `(-1, 0)`. Any other item has no step, and neither has a port of group 0.
//!
//! `Update`: `(-1, 0)`, since its plan states every weight at its start and end. It runs no step,
//! so no unit has an item.
//!
//! `Proposes`: `(-1, 0)`. Its units state no value, so none has an item that computes and none has
//! a port. Each names nothing, and the plan fits whatever its keys are.
//!
//! `Copies`: what `Tokens` names, for the one request from which it copies. Its units may have old
//! positions of that request as items (`key_forms::old_key`).
//!
//! `Tokens`: `(-2, t)` for its batch tokens, `(-1, 0)`, and `(s, j)` for position `j` of batched
//! request `s`. Batched request 0 may be empty, or have fewer positions than the record has batch
//! tokens, so no item and no port may have the constant group 0. `(-3, t)` is the step before batch
//! token `t`, if it has one, so a port with that key counts its members by a flag of the batch
//! token (`backs_fit`).
//!
//! `TakesValue`: `(-2, 0)` for its one batch token, and `(-1, 0)`. A port may read only the weights
//! and the record's own step.
//!
//! `TakesInput`: `(-1, 0)` and `(0, j)` for the steps of the input, at least one. The key of the
//! step after the input has no step. If a unit's items are `(0, i)` for each batch token of the
//! plan, those positions have to exist, so the plan has at most one batch token.
//!
//! `RunsStep`: `(-2, 0)`, `(-1, 0)`, `(0, j)` for the steps of the input, and `(-3, 0)` if there is
//! a step before. Its own step has no position, so no port may read a whole chain, and there is no
//! pick table.
//!
//! In every kind but `Load`, nothing is computed under the load step's key, since the record does
//! not run that step.
//!
//! Each condition serves a clause of the core's `invocation_names_ok`, which its comment names:
//! every item computes at a step of the record, a port's members are the window that the graph
//! reads, every member has a step, and two items have two steps.
//!
//! In every kind, a port that reads the step before counts it as the records of that kind do
//! (`backs_fit`). A separate check shows that the flag by which such a port of a plan for tokens
//! counts is the word of a store that keeps the request's value
//! (`record_open_backs::plan_back_ports_use_words`). A pinned port that has the step before a
//! request's whole piece fits a record of tokens, which names that step too
//! (`pieces::lemma_piece_names_step`), and is refused in every other kind (`ports_named`). Which
//! tables it reads is also checked separately (`pieces_read_by_tables::pieces_read_by_tables`).
//!
//! Two things are not said here. One is that no unit of the load plan reads through the edge to the
//! load step, which has no step before it. Both reads have the key `(-1, 0)` there, so this is a
//! fact of the graph's load stage (`weights_loaded`) and not of the keys. The other is that a
//! record is of its plan's kind: one that takes an input runs a plan of `TakesInput`, and one that
//! runs a step a plan of `RunsStep`. The two are compared when the record is built.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::{computes, names_batched_requests, naming_kind};
use coral_runtime_table_checks::frame_names::kind::{
    does_compute, names_batched_requests_x, naming_kind_x, InvocationKind,
};
use coral_plan_ir::data::{
    AffineData, BindingData, ContractData, DeploymentData, FrameData, PlanData, VarData,
};
use coral_plan_ir::data::AssertData;
use coral_plan_ir::ids::ParamIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::{bytes_only, proposes, states_no_value, units_bytes_only};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::request_plans::{by_request, has_group, has_slot, is_target};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_plans::KeyForms;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_unit_checked, name_facts};
use coral_plan_dataflow::proposals::proposes_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_values::about_value;
use coral_plan_units::{bindings::node_eq, key_forms::value_kind};
use coral_plan_units::key_forms::{
    check_is_constant, check_load_key, check_old_position_key, token_flag_x, batch_token_key_x,
    check_is_variable, KeyParts,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{
    is_const, is_var, load_key, old_key, token_flag, batch_token_key, value_group,
};
use coral_plan_units::key_ranges::check_ranges_live;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{no_ranges, ranges_live};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, plan_unit, ArgFrame, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{Binding, KernelContract};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{lemma_no_pin, lemma_pinned, Affine, DimId, ParamId, Var};
use vstd::prelude::*;

verus! {

/// Why a plan does not fit its records.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KindFault {
    /// A unit names rows from a number on, and they need not be rows of the record: too many for
    /// the plan's least record, not where the GPU's own rows start, or in a plan that is not one of
    /// token rows.
    RowsNotLive,
    /// An item of the load plan is not the load step.
    LoadItem,
    /// A unit of a plan that runs no step has an item.
    UpdateItem,
    /// An item of a plan for tokens is a position of batched request 0.
    PositionItem,
    /// An item of a plan that takes an input is not a position of the input.
    StepItem,
    /// The items are one for each batch token of a plan that takes an input, and that plan may have
    /// more than one.
    InputRows,
    /// An item of a plan that runs one step, or computes a value, is a pick, or is not counted by
    /// the plan's number of batch tokens.
    PickedItem,
    /// Something is computed under the load step's key, and the plan is not the load plan.
    LoadComputed,
    /// A port reads earlier steps that its record does not name: positions of group 0 in the load
    /// plan or a plan for tokens, a kept output in a plan that runs one step, or anything but the
    /// weights and the record's own step in a plan that computes a value.
    ReadsEarlierSteps,
    /// A port of a plan that runs one step reads a whole chain.
    ReadsChain,
    /// A port of a plan that is not for tokens reads the step before if a flag of the batch token
    /// says so, but the one step of its record has a count of its own.
    ReadsFlagged,
    /// A pinned port has the step before its request's whole piece, in a plan that is not for
    /// tokens, whose records run no piece.
    ReadsPiece,
    /// A port reads an auxiliary input in a plan for one request's input or step, whose records
    /// name none.
    ReadsValue,
    /// A port of a plan for tokens reads the step before by one count for all batch tokens, but a
    /// request's first step has none before it.
    ReadsUnflagged,
    /// A unit that computes counts its items by a parameter that its plan does not have, so no
    /// record gives the count a value.
    CountUnknown,
    /// The unit names a contract that is not listed.
    Contract,
}

/// The refusal: the plan's unit, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KindRefused {
    /// The unit.
    pub unit: usize,
    /// Why.
    pub why: KindFault,
}

/// The unit names no step, whatever its key: it has no item, or one that computes nothing and has
/// no port.
// verus-lint: allow(no-new-open-spec): the names proof reads it off each unit
pub open spec fn names_nothing(k: KernelContract) -> bool {
    is_const(k.items, 0) || is_const(k.items, 1) && k.body.len() == 0 && k.inputs.len() == 0
}

/// The plan's count of batch tokens, parameter `rows`, is at most 1. This is a range of the plan's
/// frame, which the core's `args_ok` requires of a record's own parameters.
// verus-lint: allow(no-new-open-spec): the names proof bounds the items with it
pub open spec fn one_row(f: ArgFrame, rows: u64) -> bool {
    f.params.contains_key(ParamId(rows as nat)) && f.params[ParamId(rows as nat)].hi <= 1
}

/// If a count is one parameter, it has a value in every record of the plan: the parameter is one of
/// the frame's (`args_ok`).
#[verifier::opaque]
pub open spec fn count_known(f: ArgFrame, items: Affine) -> bool {
    forall|p: ParamId| #[trigger] is_var(items, Var::Param(p)) ==> f.params.contains_key(p)
}

/// The unit's items have steps in a record of that kind, each its own, and what they compute is of
/// steps that the record runs. If the unit computes, the item count has a value. `f` is the plan's
/// frame.
#[verifier::opaque]
pub open spec fn items_fit(
    f: ArgFrame,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    kind: InvocationKind,
) -> bool {
    let load = load_key(b.item_group, b.item_index) && k.body.len() == 0;
    &&& k.body.len() > 0 ==> count_known(f, k.items)
    &&& match kind {
        InvocationKind::Load => load_key(b.item_group, b.item_index),
        InvocationKind::Update | InvocationKind::Proposes | InvocationKind::Copies => false,
        InvocationKind::Tokens => is_const(b.item_group, -2) || load || old_key(
            b.item_group,
            b.item_index,
        ) && k.body.len() == 0,
        InvocationKind::TakesValue => load || batch_token_key(b.item_group, b.item_index) && is_var(
            k.items,
            Var::Param(ParamId(n.token_count_param as nat)),
        ),
        InvocationKind::TakesInput => load || is_const(b.item_group, 0) && (is_var(
            k.items,
            Var::Param(ParamId(n.token_count_param as nat)),
        ) ==> one_row(f, n.token_count_param)),
        InvocationKind::RunsStep => load || is_const(b.item_group, 0) || batch_token_key(
            b.item_group,
            b.item_index,
        ) && is_var(k.items, Var::Param(ParamId(n.token_count_param as nat))),
    }
}

/// The group is that of the kept values of some kind.
// verus-lint: allow(no-new-open-spec): one lookup, which the names proof reads
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn of_value(g: Affine) -> bool {
    exists|kind: u64| is_const(g, #[trigger] value_group(kind))
}

/// The unit's ports have no key without a step in a record of that kind. With `port_key_ok`: the
/// load plan reads nothing as `PortReach::Back`, neither it nor a plan for tokens reads anything as
/// `PortReach::Past`, and a plan that runs one step reads nothing as `PortReach::Chain` or
/// `PortReach::BeforeRecord`. The load plan needs no condition on group -3, which `port_key_ok`
/// allows only beside the key of a batch token.
///
/// Only a record of tokens reads as `PortReach::Feed` (group -4): its names have those keys
/// (`frame_names::kept_names`), and those of a record with one step have none. It is also the only
/// one that reads an auxiliary input.
#[verifier::opaque]
pub open spec fn ports_fit(b: Binding, kind: InvocationKind) -> bool {
    forall|p: int|
        0 <= p < b.inputs.len() ==> {
            let g = (#[trigger] b.inputs[p]).group;
            match kind {
                InvocationKind::Load => !is_const(g, 0),
                InvocationKind::Tokens => !is_const(g, 0),
                InvocationKind::RunsStep => !is_var(g, Var::Dim(DimId(3))) && !is_const(g, -4)
                    && !of_value(g),
                InvocationKind::TakesInput => !of_value(g),
                InvocationKind::TakesValue => is_const(g, -1) || is_const(g, -2),
                _ => true,
            }
        }
}

/// A port that reads the step before counts it as records of that kind do: by a flag of the batch
/// token in a record of tokens, where a batch token may or may not have a step before it, and by
/// one number for the whole record in any other.
// verus-lint: allow(no-new-open-spec): one comparison, which the names proof reads
pub open spec fn backs_fit(members: Affine, kind: InvocationKind) -> bool {
    token_flag(members) == (kind is Tokens)
}

/// A port that has the step before a request's whole piece, a key of group -3 at a pinned request,
/// is in a plan for tokens. Every other port that reads the step before counts it as the record's
/// kind does (`backs_fit`).
#[verifier::opaque]
pub open spec fn ports_named(k: KernelContract, b: Binding, kind: InvocationKind) -> bool {
    &&& b.inputs.len() == k.inputs.len()
    &&& forall|p: int|
        0 <= p < b.inputs.len() ==> (is_const((#[trigger] b.inputs[p]).group, -3)
            ==> if b.inputs[p].pin.get() is Some {
            kind is Tokens
        } else {
            backs_fit(k.inputs[p].members, kind)
        })
}

/// The rows that the unit names from a number on, as one of several GPUs or a copy of their rows
/// does, are rows of the record: only a plan for token rows has such a unit.
#[verifier::opaque]
pub open spec fn ranges_fit(
    f: ArgFrame,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    kind: InvocationKind,
) -> bool {
    if kind is Tokens {
        ranges_live(f, n, k, b)
    } else {
        no_ranges(n, k, b)
    }
}

/// One unit fits a record of that kind.
// verus-lint: allow(no-new-open-spec): a choice between a unit without names and two opaque facts
pub open spec fn unit_takes(
    f: ArgFrame,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
    kind: InvocationKind,
) -> bool {
    names_nothing(k) || items_fit(f, n, k, b, kind) && ports_fit(b, kind) && ports_named(k, b, kind)
        && ranges_fit(f, n, k, b, kind)
}

/// **Plan `q` fits records of that kind**: every key of its units that needs a step has one. `n` is
/// what the plans' keys count with (`key_forms_ok`). A plan that copies has to fit a record of
/// tokens (`naming_kind`).
#[verifier::opaque]
pub open spec fn plan_takes(d: Deployment, n: KeyParts, q: nat, kind: InvocationKind) -> bool {
    forall|u: int|
        0 <= u < d.plans[q as int].units.len() ==> unit_takes(
            d.plans[q as int].frame,
            n,
            contract_of(d, q, u),
            (#[trigger] plan_unit(d, q, u)).binding,
            naming_kind(kind),
        )
}

/// What the records of a plan that computes nothing do, if it is not the load plan: if the plan
/// names values of its batched requests, they copy what older steps left; otherwise they update the
/// block tables.
// verus-lint: allow(no-new-open-spec): a choice of two, a row of the table below
pub open spec fn idle_kind(p: PlanData) -> InvocationKind {
    if names_batched_requests(p) {
        InvocationKind::Copies
    } else {
        InvocationKind::Update
    }
}

/// What the records of plan `p` do. `load`: it is the load plan. `one_request`: its keys are of one
/// request's steps (`by_request`). Every plan has a kind, so the kind by itself says nothing of the
/// plan; only `plan_takes` with that kind does.
// verus-lint: allow(no-new-open-spec): a table of the four facts that decide it
pub open spec fn kind_of(p: PlanData, load: bool, one_request: bool) -> InvocationKind {
    match (load, one_request, computes(p)) {
        (true, _, _) => InvocationKind::Load,
        (_, true, true) => InvocationKind::RunsStep,
        (_, true, false) => InvocationKind::TakesInput,
        (_, false, true) => InvocationKind::Tokens,
        (_, false, false) => idle_kind(p),
    }
}

/// Exit fact `y` of plan `q` is about a node whose value some plan reads as an auxiliary input of a
/// request, at entry fact `at`.
// verus-lint: allow(no-new-open-spec): the clause of leaves_values
pub open spec fn leaves_for(d: DeploymentData, q: int, y: int, at: (int, int)) -> bool {
    &&& 0 <= y < d.plans@[q].exit@.len() && 0 <= at.0 < d.plans@.len() && 0 <= at.1
        < d.plans@[at.0].entry@.len()
    &&& about_value(d.plans@[at.0].entry@[at.1])
    &&& (d.plans@[q].exit@[y], d.plans@[at.0].entry@[at.1]) matches (
        AssertData::Stores { target: a, .. },
        AssertData::Stores { target: b, .. },
    ) && a.node == b.node
}

/// **Plan `q` leaves the value of an auxiliary input**: one of its exit facts is about a node that
/// some plan reads in the store of kept values. In a deployment without a kind of value no plan
/// does.
#[verifier::opaque]
pub open spec fn leaves_values(d: DeploymentData, q: int) -> bool {
    exists|y: int, at: (int, int)| #[trigger] leaves_for(d, q, y, at)
}

/// `leaves_values`, decided.
fn check_leaves_values(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == leaves_values(*d, q as int),
{
    proof {
        reveal(leaves_values);
    }
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len() && q < d.plans@.len(),
            forall|y: int, at: (int, int)| at.0 < p ==> !#[trigger] leaves_for(*d, q as int, y, at),
        decreases d.plans@.len() - p,
    {
        let mut x: usize = 0;
        while x < d.plans[p].entry.len()
            invariant
                p < d.plans@.len() && q < d.plans@.len() && x <= d.plans@[p as int].entry@.len(),
                forall|y: int, at: (int, int)|
                    at.0 < p || at.0 == p && at.1 < x ==> !#[trigger] leaves_for(
                        *d,
                        q as int,
                        y,
                        at,
                    ),
            decreases d.plans@[p as int].entry@.len() - x,
        {
            if let AssertData::Stores { target: b, .. } = &d.plans[p].entry[x] {
                if value_kind(&b.group).is_some() {
                    let mut y: usize = 0;
                    while y < d.plans[q].exit.len()
                        invariant
                            p < d.plans@.len() && q < d.plans@.len() && x
                                < d.plans@[p as int].entry@.len() && y
                                <= d.plans@[q as int].exit@.len(),
                            about_value(d.plans@[p as int].entry@[x as int]) && (
                            d.plans@[p as int].entry@[x as int] matches AssertData::Stores {
                                target,
                                ..
                            } && target == *b),
                            forall|z: int|
                                0 <= z < y ==> !#[trigger] leaves_for(
                                    *d,
                                    q as int,
                                    z,
                                    (p as int, x as int),
                                ),
                        decreases d.plans@[q as int].exit@.len() - y,
                    {
                        if let AssertData::Stores { target: a, .. } = &d.plans[q].exit[y] {
                            if node_eq(&a.node, &b.node) {
                                proof {
                                    reveal(leaves_values);
                                    assert(leaves_for(
                                        *d,
                                        q as int,
                                        y as int,
                                        (p as int, x as int),
                                    ));
                                }
                                return true;
                            }
                        }
                        y += 1;
                    }
                }
            }
            x += 1;
        }
        p += 1;
    }
    false
}

/// **What the records of plan `q` of `d` do.** They only propose if the plan states no value
/// (`proposes`). They compute the value of an auxiliary input if the plan leaves such a value
/// (`leaves_values`), computes, and is not for a single request. Otherwise the plan's keys decide
/// (`kind_of`). The load plan never counts as either of the first two, since `load` is tested
/// first.
// verus-lint: allow(no-new-open-spec): the kind as verified startup derives it, which the readers of an opened plan take as stated
pub open spec fn opened_kind(
    d: DeploymentData,
    q: int,
    load: bool,
    one_request: bool,
) -> InvocationKind {
    if !load && proposes(d, q) {
        InvocationKind::Proposes
    } else if !load && !one_request && leaves_values(d, q) && computes(d.plans@[q]) {
        InvocationKind::TakesValue
    } else {
        kind_of(d.plans@[q], load, one_request)
    }
}

/// **Plan `q` copies what older steps left**, between the GPU and the host's memory: `Copies` is
/// the kind that verified startup gives it if it is not the load plan.
// verus-lint: allow(no-new-open-spec): the kind above with two of its arguments filled in
pub open spec fn copies_plan(d: DeploymentData, q: int) -> bool {
    opened_kind(d, q, false, by_request(d.plans@[q])) is Copies
}

/// `names_nothing`, decided.
fn check_names_nothing(k: &ContractData) -> (r: bool)
    ensures
        r == names_nothing(k.den()),
{
    proof {
        reveal(ContractData::den);
    }
    check_is_constant(&k.items, 0) || check_is_constant(&k.items, 1) && k.body.is_empty()
        && k.inputs.is_empty()
}

/// `one_row`, decided.
fn check_plan_one_row(f: &FrameData, rows: u64) -> (r: bool)
    ensures
        r == one_row(f.den(), rows),
{
    proof {
        reveal(FrameData::den);
    }
    rows < f.params.len() as u64 && f.params[rows as usize].1 <= 1
}

/// `count_known`, decided.
fn check_count_known(f: &FrameData, items: &AffineData) -> (r: bool)
    ensures
        r == count_known(f.den(), items.den()),
{
    let ghost a = items.den();
    proof {
        reveal(FrameData::den);
        reveal(count_known);
        assert(a.linear.terms.len() == items.linear.terms@.len());
        assert forall|p: ParamId| #[trigger] is_var(a, Var::Param(p)) implies a.linear.terms.len()
            == 1 && a.linear.terms[0] == (1int, Var::Param(p)) by {
            assert(seq![(1int, Var::Param(p))][0] == (1int, Var::Param(p)));
        }
    }
    if items.linear.terms.len() != 1 {
        return true;
    }
    let t = &items.linear.terms[0];
    assert(a.linear.terms[0] == (t.0 as int, t.1.den()));
    match &t.1 {
        VarData::Param(p) => p.0 < f.params.len() as u64 || !check_is_variable(items, &t.1),
        _ => true,
    }
}

/// `items_fit`, decided.
fn check_items(
    f: &FrameData,
    n: &KeyParts,
    k: &ContractData,
    b: &BindingData,
    kind: InvocationKind,
) -> (r: Result<(), KindFault>)
    ensures
        r is Ok <==> items_fit(f.den(), *n, k.den(), b.den(), kind),
{
    proof {
        reveal(items_fit);
        reveal(ContractData::den);
    }
    check_form(f, n, k, b, kind)?;
    if k.body.is_empty() || check_count_known(f, &k.items) {
        Ok(())
    } else {
        Err(KindFault::CountUnknown)
    }
}

/// `items_fit`, decided for a unit whose count has a value if it computes. If the key is refused,
/// the unit does not fit.
fn check_form(
    f: &FrameData,
    n: &KeyParts,
    k: &ContractData,
    b: &BindingData,
    kind: InvocationKind,
) -> (r: Result<(), KindFault>)
    ensures
        r is Err ==> !items_fit(f.den(), *n, k.den(), b.den(), kind),
        r is Ok && (k.den().body.len() > 0 ==> count_known(f.den(), k.den().items)) ==> items_fit(
            f.den(),
            *n,
            k.den(),
            b.den(),
            kind,
        ),
{
    proof {
        reveal(items_fit);
        reveal(ContractData::den);
    }
    let (g, x) = (&b.item_group, &b.item_index);
    let of_load = check_load_key(g, x);
    if let InvocationKind::Load = kind {
        return if of_load {
            Ok(())
        } else {
            Err(KindFault::LoadItem)
        };
    }
    if matches!(kind, InvocationKind::Update | InvocationKind::Proposes | InvocationKind::Copies) {
        return Err(KindFault::UpdateItem);
    }
    if of_load {
        proof {
            assert(g.den().linear.constant == -1);
        }
        return if k.body.is_empty() {
            Ok(())
        } else {
            Err(KindFault::LoadComputed)
        };
    }
    let by_rows = check_is_variable(&k.items, &VarData::Param(ParamIx(n.token_count_param)));
    let position = check_is_constant(g, 0);
    match kind {
        InvocationKind::TakesValue => if batch_token_key_x(g, x) && by_rows {
            Ok(())
        } else {
            Err(KindFault::PickedItem)
        },
        InvocationKind::Tokens => if check_is_constant(g, -2) || check_old_position_key(g, x)
            && k.body.is_empty() {
            Ok(())
        } else {
            Err(KindFault::PositionItem)
        },
        InvocationKind::TakesInput => if !position {
            Err(KindFault::StepItem)
        } else if by_rows && !check_plan_one_row(f, n.token_count_param) {
            Err(KindFault::InputRows)
        } else {
            Ok(())
        },
        _ => if position || batch_token_key_x(g, x) && by_rows {
            Ok(())
        } else {
            Err(KindFault::PickedItem)
        },
    }
}

/// `ports_fit`, decided.
fn check_ports(b: &BindingData, kind: InvocationKind) -> (r: Result<(), KindFault>)
    ensures
        r is Ok <==> ports_fit(b.den(), kind),
{
    proof {
        reveal(ports_fit);
    }
    let ghost db = b.den();
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len(),
            db == b.den(),
            db.inputs.len() == b.inputs@.len(),
            forall|x: int|
                0 <= x < p ==> {
                    let g = (#[trigger] db.inputs[x]).group;
                    match kind {
                        InvocationKind::Load => !is_const(g, 0),
                        InvocationKind::Tokens => !is_const(g, 0),
                        InvocationKind::RunsStep => !is_var(g, Var::Dim(DimId(3))) && !is_const(
                            g,
                            -4,
                        ) && !of_value(g),
                        InvocationKind::TakesInput => !of_value(g),
                        InvocationKind::TakesValue => is_const(g, -1) || is_const(g, -2),
                        _ => true,
                    }
                },
        decreases b.inputs@.len() - p,
    {
        proof {
            reveal(ports_fit);
        }
        let g = &b.inputs[p].group;
        assert(db.inputs[p as int] == b.inputs@[p as int].den());
        match kind {
            InvocationKind::Load if check_is_constant(g, 0) => return Err(
                KindFault::ReadsEarlierSteps,
            ),
            InvocationKind::Tokens if check_is_constant(g, 0) => return Err(
                KindFault::ReadsEarlierSteps,
            ),
            InvocationKind::RunsStep if check_is_variable(g, &VarData::Dim(3)) => return Err(
                KindFault::ReadsChain,
            ),
            InvocationKind::RunsStep if check_is_constant(g, -4) => return Err(
                KindFault::ReadsEarlierSteps,
            ),
            InvocationKind::RunsStep if value_kind(g).is_some() => return Err(
                KindFault::ReadsValue,
            ),
            InvocationKind::TakesInput if value_kind(g).is_some() => return Err(
                KindFault::ReadsValue,
            ),
            InvocationKind::TakesValue if !check_is_constant(g, -1) && !check_is_constant(
                g,
                -2,
            ) => return Err(KindFault::ReadsEarlierSteps),
            _ => {},
        }
        p += 1;
    }
    Ok(())
}

/// If it returns `Ok`, `ports_named` holds.
fn check_named(k: &ContractData, b: &BindingData, kind: InvocationKind) -> (r: Result<
    (),
    KindFault,
>)
    ensures
        r is Ok ==> ports_named(k.den(), b.den(), kind),
{
    proof {
        reveal(ports_named);
        reveal(ContractData::den);
    }
    if b.inputs.len() != k.inputs.len() {
        return Err(KindFault::Contract);
    }
    let ghost (dk, db) = (k.den(), b.den());
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len() == k.inputs@.len(),
            db == b.den() && db.inputs.len() == b.inputs@.len(),
            dk.inputs.len() == k.inputs@.len(),
            forall|x: int|
                0 <= x < k.inputs@.len() ==> #[trigger] dk.inputs[x] == k.inputs@[x].den(),
            forall|x: int|
                0 <= x < p ==> (is_const((#[trigger] db.inputs[x]).group, -3)
                    ==> if db.inputs[x].pin.get() is Some {
                    kind is Tokens
                } else {
                    backs_fit(dk.inputs[x].members, kind)
                }),
        decreases b.inputs@.len() - p,
    {
        let t = &b.inputs[p];
        assert(db.inputs[p as int] == b.inputs@[p as int].den());
        proof {
            lemma_no_pin();
        }
        if check_is_constant(&t.group, -3) {
            proof {
                if t.pin is Some {
                    lemma_pinned(t.pin->Some_0.den());
                }
            }
            let tokens = matches!(kind, InvocationKind::Tokens);
            if t.pin.is_some() {
                if !tokens {
                    return Err(KindFault::ReadsPiece);
                }
            } else if token_flag_x(&k.inputs[p].members) != tokens {
                return Err(
                    if tokens {
                        KindFault::ReadsUnflagged
                    } else {
                        KindFault::ReadsFlagged
                    },
                );
            }
        }
        assert(dk.inputs[p as int] == k.inputs@[p as int].den());
        p += 1;
    }
    Ok(())
}

/// The plan's frame, and its unit's contract and binding, are the data's.
pub proof fn lemma_unit(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
    ensures
        d.den().plans[q].frame == d.plans@[q].frame.den(),
        contract_of(d.den(), q as nat, u)
            == d.contracts@[d.plans@[q].units@[u].contract.0 as int].den(),
        plan_unit(d.den(), q as nat, u).binding == d.plans@[q].units@[u].binding.den(),
{
    reveal(PlanData::den);
    assert(d.den().plans[q].units[u] == d.plans@[q].units@[u].den());
}

/// **If no plan reads an auxiliary input, no plan leaves one**, so none computes one.
pub proof fn lemma_leaves_none(d: DeploymentData, q: int)
    requires
        forall|p: int, x: int|
            0 <= p < d.plans@.len() && 0 <= x < d.plans@[p].entry@.len() ==> !about_value(
                #[trigger] d.plans@[p].entry@[x],
            ),
    ensures
        !leaves_values(d, q),
{
    reveal(leaves_values);
}

/// **A plan that states a value at its start is of the kind that its keys say**, if it leaves the
/// value of no auxiliary input: it is not one that only proposes. `x` is the fact that states the
/// value.
pub proof fn lemma_value_kind(d: DeploymentData, q: int, x: int, load: bool, one_request: bool)
    requires
        0 <= x < d.plans@[q].den().entry.len() && d.plans@[q].den().entry[x] is Stores,
        load || !leaves_values(d, q),
    ensures
        !proposes(d, q) && opened_kind(d, q, load, one_request) == kind_of(
            d.plans@[q],
            load,
            one_request,
        ),
{
    reveal(PlanData::den);
    reveal(AssertData::den);
    reveal(states_no_value);
    assert(d.plans@[q].den().entry[x] == d.plans@[q].entry@[x].den());
}

/// **A plan that only proposes is for no request**: it states no value and none of its units has
/// one, so it names no position and computes nothing.
pub proof fn lemma_proposes_alone(d: DeploymentData, keys: KeyForms, q: int)
    requires
        name_facts(d, keys) && 0 <= q < d.plans@.len() && proposes(d, q),
    ensures
        !by_request(d.plans@[q]) && !computes(d.plans@[q]),
{
    let p = d.plans@[q];
    reveal(states_no_value);
    assert forall|u: int| 0 <= u < p.units@.len() implies (
    #[trigger] p.units@[u]).binding.inputs@.len() == 0 && p.units@[u].binding.outputs@.len() == 0
        && p.units@[u].binding.body_nodes@.len() == 0 by {
        reveal(units_bytes_only);
        reveal(DeploymentData::den);
        reveal(PlanData::den);
        reveal(ContractData::den);
        reveal(coral_plan_units::bindings::shape_ok);
        lemma_unit(d, q, u);
        lemma_unit_checked(d, keys, q as nat, u);
        assert(bytes_only(d.contracts@[p.units@[u].contract.0 as int]));
    }
    assert(!has_group(p, -3) && !has_group(p, 0)) by {
        reveal(has_group);
        reveal(is_target);
    }
    assert(!has_slot(p)) by {
        reveal(has_slot);
    }
    reveal(computes);
}

/// `ranges_fit`, soundly.
fn check_ranges_fit(
    f: &FrameData,
    n: &KeyParts,
    k: &ContractData,
    b: &BindingData,
    kind: InvocationKind,
) -> (r: bool)
    ensures
        r ==> ranges_fit(f.den(), *n, k.den(), b.den(), kind),
{
    proof {
        reveal(ranges_fit);
    }
    match check_ranges_live(f, n, k, b) {
        Some(any) => !any || matches!(kind, InvocationKind::Tokens),
        None => false,
    }
}

/// `unit_takes`, or the first thing that does not fit.
fn check_unit_takes(
    f: &FrameData,
    n: &KeyParts,
    k: &ContractData,
    b: &BindingData,
    kind: InvocationKind,
) -> (r: Result<(), KindFault>)
    ensures
        r is Ok ==> unit_takes(f.den(), *n, k.den(), b.den(), kind),
{
    if check_names_nothing(k) {
        return Ok(());
    }
    check_items(f, n, k, b, kind)?;
    check_ports(b, kind)?;
    check_named(k, b, kind)?;
    if !check_ranges_fit(f, n, k, b, kind) {
        return Err(KindFault::RowsNotLive);
    }
    Ok(())
}

/// **Returns the kind of plan `q`'s records, for which the plan fits.** `n` is what the keys count
/// with (`KeyForms::parts`), `load` the index of the load plan, and `one_request` what
/// `runs_last_step` said of plan `q`. It makes one pass over the plan's ports. `Err`: the first
/// unit that does not fit, and why.
pub fn open_kind(d: &DeploymentData, n: &KeyParts, q: usize, load: usize, one_request: bool) -> (r:
    Result<InvocationKind, KindRefused>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(kind) ==> plan_takes(d.den(), *n, q as nat, kind) && kind == opened_kind(
            *d,
            q as int,
            q == load,
            one_request,
        ),
{
    let p = &d.plans[q];
    let kind = if q != load && proposes_x(d, q, &mut 0) {
        InvocationKind::Proposes
    } else if q != load && !one_request && check_leaves_values(d, q) && does_compute(p) {
        InvocationKind::TakesValue
    } else {
        match (q == load, one_request, does_compute(p)) {
            (true, _, _) => InvocationKind::Load,
            (_, true, true) => InvocationKind::RunsStep,
            (_, true, false) => InvocationKind::TakesInput,
            (_, false, true) => InvocationKind::Tokens,
            (_, false, false) => if names_batched_requests_x(p) {
                InvocationKind::Copies
            } else {
                InvocationKind::Update
            },
        }
    };
    let names = naming_kind_x(kind);
    let ghost dd = d.den();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            dd == d.den() && names == naming_kind(kind),
            forall|x: int|
                0 <= x < u ==> unit_takes(
                    dd.plans[q as int].frame,
                    *n,
                    contract_of(dd, q as nat, x),
                    (#[trigger] plan_unit(dd, q as nat, x)).binding,
                    names,
                ),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return Err(KindRefused { unit: u, why: KindFault::Contract });
        }
        let (k, b) = (&d.contracts[c as usize], &p.units[u].binding);
        if let Err(why) = check_unit_takes(&p.frame, n, k, b, names) {
            return Err(KindRefused { unit: u, why });
        }
        proof {
            lemma_unit(*d, q as int, u as int);
        }
        u += 1;
    }
    proof {
        reveal(plan_takes);
        reveal(PlanData::den);
    }
    Ok(kind)
}

} // verus!
