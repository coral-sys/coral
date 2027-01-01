//! The member windows of a record's names: three clauses of `invocation_names_ok` for one record.
//!
//! - **C2** (`members_exact`): the members of the port that a graph input reads are exactly the
//!   steps of that input's window;
//! - **C3**: every member of every port, read by the graph or only copied, names an instantiated
//!   value;
//! - **C7**: every input of an instantiated value of the record is instantiated.
//!
//! A port's key has one of the forms that `PortReach` lists. Each form has one arm of C3. Each has
//! a lemma for C2 too, except two which no operand reads by itself: the step before a piece, for an
//! operand that continues from the batch token before (`Operand::Carry`, `goes_on`), and the
//! positions from before the record, for one that goes on with the unit's own values
//! (`Operand::Extended`, `stored_port`). The reads of a batch token's group and the name of a batch
//! token by its position are in `group_exact`.
//!
//! The lemmas rest on what the session submitted (`named_as`, `batched_requests_in_step_graph`,
//! `counted`). Everything else that they need is a named fact in this file, whose comment says
//! where it is proved.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
mod earlier_port;
mod in_chain;
mod inputs_held;
mod operand_port;
mod feed_port;
mod rows_port;
mod stored_port;
#[cfg(verus_keep_ghost)]
pub(super) use stored_port::{
    before_record_at, first_in_window, goes_on_counted, lemma_step_named, read_steps,
};
#[cfg(verus_keep_ghost)]
pub(super) use in_chain::lemma_ends_window;
#[cfg(verus_keep_ghost)]
pub(super) use exact::lemma_last_window;
#[cfg(verus_keep_ghost)]
pub(crate) use inputs_held::lemma_inputs_held;
#[cfg(verus_keep_ghost)]
use in_chain::{lemma_block_use, lemma_ends_members, lemma_kept_row, lemma_window_use};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::edges::{earlier_step_edge, key_edges, session_edges, unit_reads};
#[cfg(verus_keep_ghost)]
use super::previous_steps::{previous_step_member_matches, previous_step_ports_held, carries_chain};
#[cfg(verus_keep_ghost)]
use super::feeds::{entry_named, fed_by, feed_at, feeds_held};
#[cfg(verus_keep_ghost)]
use super::goes_on::{lemma_goes_on_exact, lemma_row_start_low};
#[cfg(verus_keep_ghost)]
use super::groups_held::{groups_held, of_group};
#[cfg(verus_keep_ghost)]
use super::pieces::{lemma_piece_member, of_piece, piece_at, pieces_held};
#[cfg(verus_keep_ghost)]
use super::items::{
    items_ok, olds_counted, per_gpu_counts_agree, lemma_const, lemma_from, lemma_items_named,
    lemma_var, record_kind, ItemsAt,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{
    by_number, lemma_range_key, lemma_range_live, per_gpu_counts_hold, most_shard_tokens,
    range_key, range_live, is_range_count, range_port, ranges_live,
};
#[cfg(verus_keep_ghost)]
use super::plan_takes::{
    backs_fit, items_fit, names_nothing, ports_fit, ports_named, ranges_fit, unit_takes,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{
    last_step_names, lemma_last_step_names, OneRequestInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_chain_take, steps_follow, value_stage};
#[cfg(verus_keep_ghost)]
use coral_plan_units::bind_graph::{graph_ok, lemma_graph_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_units::bindings::shape_ok;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{lemma_closed_below, closing_place};
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::{
    before_record_port, counts_before, member_block, port_cut, up_to_token,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::counted_rows::word_said;
#[cfg(verus_keep_ghost)]
use super::extends::names_window;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{
    before_own, block_end, by_blocks, by_place, from_token_word, has_group, is_param,
    lemma_old_key, leaves_own_out, members_of, old_key, place_key, port_step_as, reaches,
    read_before_record, read_window, read_ends, read_alone, read_group, read_value, later_token,
    starts_from, takes_ends, value_group,
};
#[cfg(verus_keep_ghost)]
use super::served::older_serve;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::{last_members, token_first};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_pick::lemma_affine_prefix;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{
    holds, may_follow, output_stage, reaches_back, rule_stage, stages_back, window_held,
    windows_held,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::lemma_member;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::ArgFrame;
use coral_spec::execution::kernel_contract::{Binding, KernelContract};
use coral_spec::model::eval::EvaluationContext;
use coral_spec::execution::memory::{Args, Mem, Names};
use coral_spec::model::graph::StepId;
use coral_spec::execution::run::written::SubmittedInvocation;
use coral_runtime_session_tables::lineage::StepSchema;
use coral_runtime_table_checks::staged_facts::record_params::ParamNames;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::param_is;
use super::SubmittedAs;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;

mod exact;
mod group_exact;
#[cfg(verus_keep_ghost)]
use group_exact::{
    lemma_alone_exact, lemma_alone_use, lemma_group_exact, lemma_group_use, lemma_place_exact,
    lemma_place_use,
};

#[cfg(verus_keep_ghost)]
use exact::{
    lemma_back_exact, lemma_carried_exact, lemma_chain_exact, lemma_end_member, lemma_feed_exact,
    lemma_last_exact, lemma_last_from, lemma_last_member, lemma_last_members, lemma_load_exact,
    lemma_members_exact_at, lemma_past_exact, lemma_same_exact, lemma_taken_ends, lemma_window_now,
};
#[cfg(verus_keep_ghost)]
pub(super) use exact::lemma_window_one;

verus! {

// ---------------------------------------------------------------- One unit of a record
/// One unit of a record as its names read it.
pub ghost struct NamedUnit {
    /// The graph and the run's step graph.
    pub world: EvaluationContext,
    /// The contract that the unit runs.
    pub contract: KernelContract,
    /// Its binding to the graph.
    pub binding: Binding,
    /// The plan's frame.
    pub frame: ArgFrame,
    /// The record's arguments.
    pub args: Args,
    /// The record's names.
    pub names: Names,
    /// The memory at the unit's entry.
    pub memory: Mem,
}

impl NamedUnit {
    /// Unit `u` of record `st`.
    // verus-lint: allow(no-new-open-spec): the fields, which the join reads off the record
    pub open spec fn of(
        w: EvaluationContext,
        d: Deployment,
        st: PlanInvocation,
        u: int,
    ) -> NamedUnit {
        let (k, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
        let f = d.plans[st.plan as int].frame;
        NamedUnit {
            world: w,
            contract: k,
            binding: b,
            frame: f,
            args: st.args,
            names: st.names,
            memory: entry(st.units[u]),
        }
    }

    /// The unit as the clauses on items read it (`items`).
    // verus-lint: allow(no-new-open-spec): five of the fields
    pub open spec fn at(self) -> ItemsAt {
        ItemsAt {
            contract: self.contract,
            binding: self.binding,
            memory: self.memory,
            args: self.args,
            frame: self.frame,
        }
    }

    /// The number of its items.
    // verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
    pub open spec fn items(self) -> int {
        item_count(self.memory, self.args, self.contract)
    }

    /// The step that item `i` names.
    // verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
    pub open spec fn step(self, i: int) -> Option<StepId> {
        item_step(self.memory, self.args, self.names, self.binding, i)
    }
}

/// One invocation as the session submitted it, with the session's graph and the names of its plan's
/// count parameters.
pub ghost struct InvocationWithGraph {
    /// The session's graph.
    pub step_schema: StepSchema,
    /// The count parameters of the record's plan.
    pub param_names: ParamNames,
    /// What the session submitted.
    pub sub: SubmittedInvocation,
    /// Its index among the submitted records.
    pub record: int,
    /// What kind of record it is.
    pub kind: SubmittedAs,
    /// The steps whose outputs the GPU holds when it starts, in the order of their entries.
    pub prev: Seq<StepId>,
}

/// The record is one of tokens.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub open spec fn of_tokens(kind: SubmittedAs) -> bool {
    kind is Tokens
}

/// The record takes one request's input, or runs one step after it.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub open spec fn of_one_request(kind: SubmittedAs) -> bool {
    kind is OneRequest
}

// ---------------------------------------------------------------- What the lemmas ask beside
// named_as, (b) and (c)
/// Every item of a unit that computes or reads names a step, and if the unit computes, that is a
/// step of the record (`items_ok`).
spec fn items_named(x: NamedUnit, steps: Seq<StepId>) -> bool {
    forall|i: int|
        0 <= i < x.items() && (x.contract.body.len() > 0 || x.contract.inputs.len() > 0) ==> (
        #[trigger] x.step(i) matches Some(s) && (x.contract.body.len() > 0 ==> steps.contains(s)))
}

/// The record has batched requests: it is neither the load record nor a table update.
// verus-lint: allow(no-new-open-spec): a choice of two cases
pub open spec fn of_rows(kind: SubmittedAs) -> bool {
    of_tokens(kind) || of_one_request(kind) || kind is Values
}

/// The first batch token of a unit whose items are batch tokens one by one: a number, 0 where the
/// unit has all of them. A GPU with its own tokens of a step has those from this one on.
// verus-lint: allow(no-new-open-spec): one number of a key
pub open spec fn first_token(b: Binding) -> int {
    b.item_index.linear.constant
}

/// **At the item of batch token `i` of batched request `s`, a pinned port has pin `s`, and if it
/// counts positions, as many members as the request's chain has steps up to that batch token.** It
/// follows from the staged tables and the memory where the unit starts (`words_held`).
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
#[verifier::opaque]
pub open spec fn pins_held(x: NamedUnit, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> forall|p: int, s: int, i: int|
        0 <= p < x.contract.inputs.len() && 0 <= s < bt.den().len() && 0 <= i < bt.den()[s].count
            && range_key(x.binding.item_group, x.binding.item_index, 0) && 0 <= first_token_index(
            bt.den(),
            s,
        ) + i - first_token(x.binding) < x.items() ==> #[trigger] batched_request_pinned(
            x,
            bt.den(),
            p,
            s,
            i,
        )
}

/// Port `p`, if it is pinned, reads batched request `s`, up to its batch token `i`, at the item of
/// that batch token.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub open spec fn batched_request_pinned(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    i: int,
) -> bool {
    &&& pin_at(
        x,
        p,
        first_token_index(b, s) + i - first_token(x.binding),
        s,
        b[s].chain.len() - b[s].count + i + 1,
    )
    &&& of_stored(x, p) && batch_token_key(x.binding.item_group, x.binding.item_index)
        ==> stored_counts(x, b, p, s, i)
}

/// Port `p` is pinned and has its request's positions from before the record, all of them or those
/// from the first one on that the batch token reads, one by one or a block of them at a time
/// (`PortReach::BeforeRecord`).
// verus-lint: allow(no-new-open-spec): a form of a port, by which the names proof tells it from a read that ends at the row
pub open spec fn of_stored(x: NamedUnit, p: int) -> bool {
    &&& x.binding.inputs[p].pin.get() is Some && !of_piece(x, p)
    &&& before_record_port(x.contract.inputs[p])
}

/// **At batch token `i` of batched request `s`, the tables of such a port say how the request
/// stands**: the sum that ends the port's positions (`port_cut`) is the number of steps that the
/// request's chain has before the record, and its first two words are the chain's length and the
/// end of the request's batch tokens. The sum up to the batch token (`up_to_token`) is as many
/// steps as the chain has up to there. Where the name counts from a word of the batch token, both
/// have as many fewer as the word says (`first_read`).
///
/// How many members the port has is no part of it: a word of the host may say that, and what this
/// word is the unit's first launch says (`counted_rows::word_said`), whose facts hold here.
#[verifier::opaque]
pub open spec fn stored_counts(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    i: int,
) -> bool {
    let (first, port) = (first_token_index(b, s), x.contract.inputs[p]);
    let (item, old, cut) = (first + i, b[s].chain.len() - b[s].count, port_cut(port.view));
    let pt = pin_point(item, 0, s);
    &&& x.contract.events.len() > 0 && ints_hold(x.contract.events[0].int_pre, x.memory, x.args)
    &&& port.pin.get() matches Some(pin) && linear_dims_below(pin.count, 0) && pinned_at(
        x.memory,
        x.args,
        pin,
        item,
    ) == Some(s)
    &&& word_value(x.memory, x.args, pt, cut.words[0].1) == Some(b[s].chain.len() as int)
    &&& word_value(x.memory, x.args, pt, cut.words[1].1) == Some(first + b[s].count)
    &&& first_read(x, p, item) matches Some(y) ==> {
        &&& eval_affine(x.memory, x.args, pt, cut) == Some(old - y)
        &&& eval_affine(x.memory, x.args, pt, up_to_token(cut)) == Some(old + i + 1 - y)
        &&& affine_pinned(up_to_token(cut), 1)
    }
}

/// The first position of its request that item `i` reads at port `p`: what the word of the batch
/// token says, or 0 where the name counts from the request's first position.
// verus-lint: allow(no-new-open-spec): a choice between a word and 0
pub open spec fn first_read(x: NamedUnit, p: int, i: int) -> Option<int> {
    let t = x.binding.inputs[p];
    if from_token_word(t.index) {
        token_first(x.memory, x.args, t, i)
    } else {
        Some(0)
    }
}

/// Port `p` has the positions from before the record, and `stored_counts` says what its tables are:
/// the guard that ends its members says so (`counts_before`), and not how many words its count has,
/// since a count of one word may be of either kind. Behind a window the sum in that guard has a
/// fourth word.
// verus-lint: allow(no-new-open-spec): one form of a port, which `pin_at` leaves out
pub open spec fn counted_apart(x: NamedUnit, p: int) -> bool {
    let port = x.contract.inputs[p];
    counts_before(port.view, port.members) && (from_token_word(x.binding.inputs[p].index)
        ==> port_cut(port.view).words.len() == 4)
}

/// Port `p`, if it is pinned, has pin `s` at item `i`, and its members are among the first `n`
/// positions of the request. A port that counts from a word of the batch token has as many fewer as
/// the word says, and one that reads a value kept once a block has one member for each closed
/// block. One whose count leaves the batch token's own position out (`before_own`) has the
/// positions before it. Of one with the positions from before the record only the pin is said here
/// (`counted_apart`).
/// Two forms are left out. A port that has the step before the request's piece counts no positions
/// (`pieces_held` gives its pin and members), and one that reads the batch token's group ends after
/// the batch token (`groups_held` gives its members).
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub open spec fn pin_at(x: NamedUnit, p: int, i: int, s: int, n: int) -> bool {
    let (t, port) = (x.binding.inputs[p], x.contract.inputs[p]);
    !of_piece(x, p) && !of_group(x, p) ==> (t.pin.get() matches Some(pin) ==> pinned_at(
        x.memory,
        x.args,
        pin,
        i,
    ) == Some(s) && port.pin == t.pin && (counted_apart(x, p) || if from_token_word(t.index) {
        token_first(x.memory, x.args, t, i) matches Some(y) ==> member_count(
            x.memory,
            x.args,
            port,
            i,
        ) == n - y
    } else {
        member_count(x.memory, x.args, port, i) == members_of(
            t.index,
            if before_own(port.members) && !by_blocks(t.index) {
                n - 1
            } else {
                n
            },
        )
    }))
}

/// Every member count of the unit has a value, and a port that counts from a word of the batch
/// token reads the last steps up to it. It follows from the plan verifier's `units_alone_ok`, which
/// needs no name.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub(crate) open spec fn members_counted(x: NamedUnit) -> bool {
    &&& forall|i: int, p: int|
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() ==> #[trigger] members_defined(
            x.memory,
            x.args,
            x.contract.inputs[p],
            i,
        )
    &&& forall|i: int, p: int|
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() ==> #[trigger] last_members(
            x.memory,
            x.args,
            x.contract.inputs[p],
            x.binding.inputs[p],
            i,
        )
}

/// In a record with batched requests, each step has the load step as its parent on the load edge.
/// It follows from lineage (`Lineage::lemma_load`).
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub open spec fn after_load(step_graph: StepGraph, rec: InvocationWithGraph) -> bool {
    of_rows(rec.kind) ==> forall|s: StepId| #[trigger]
        rec.sub.steps.contains(s) ==> parent(
            step_graph,
            s,
            EdgeId(rec.step_schema.load_edge as nat),
        ) == Some(StepId(0))
}

/// What the plan verifier found of the unit alone: its form, its operands and its keys.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub(crate) open spec fn unit_checked(x: NamedUnit, n: KeyParts) -> bool {
    shape_ok(x.contract, x.binding) && graph_ok(
        x.world.operator_graph.nodes,
        x.world.operator_graph.kinds,
        x.contract,
        x.binding,
    ) && unit_keys_ok(x.world.operator_graph.nodes, n, x.contract, x.binding)
}

// ---------------------------------------------------------------- Stages
/// The stage of step `s` serves use `u` of a key, by the plan's `stages`.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub open spec fn serves(w: EvaluationContext, stages: Seq<StageUses>, s: StepId, u: Use) -> bool {
    &&& s.0 < w.step_graph.steps.len()
    &&& w.step_graph.steps[s.0 as int].stage.0 < stages.len()
    &&& stages[w.step_graph.steps[s.0 as int].stage.0 as int].at(u)
}

/// `names_served` for one record: each step that it names has a stage that serves the key's use in
/// the record's plan.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
#[verifier::opaque]
pub(super) open spec fn names_serve(
    w: EvaluationContext,
    stages: Seq<StageUses>,
    names: Names,
) -> bool {
    forall|k: ItemKey| #[trigger]
        names.contains_key(k) && k.group > -4 ==> {
            let s = names[k];
            &&& s.0 < w.step_graph.steps.len() && w.step_graph.steps[s.0 as int].stage.0
                < stages.len()
            &&& serves_key(stages[w.step_graph.steps[s.0 as int].stage.0 as int], k)
        }
}

/// In a plan for tokens, the stage of a step that gives an output serves every read of a kept
/// output, and the stage of a step that computes a value serves every read of a value. It follows
/// from verified startup's check of the plan's stages (`served::stages_serve`).
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub(crate) open spec fn feeds_served(kind: SubmittedAs, l: LinksV, stages: Seq<StageUses>) -> bool {
    kind is Tokens ==> {
        &&& forall|s: StageId| #[trigger]
            output_stage(l, s) ==> s.0 < stages.len() && stages[s.0 as int].at(Use::Feed)
        &&& forall|s: StageId| #[trigger]
            value_stage(l, s) ==> s.0 < stages.len() && stages[s.0 as int].at(Use::Value)
    }
}

/// The batch tokens that the unit's items pick by a word have a stage that serves a pick. It
/// follows from the words of the pick table, which name batch tokens that give an output.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub(crate) open spec fn picks_serve(x: NamedUnit, stages: Seq<StageUses>) -> bool {
    is_const(x.binding.item_group, -2) && !by_number(x.binding.item_group, x.binding.item_index)
        ==> forall|i: int|
        0 <= i < x.items() ==> (#[trigger] x.step(i) matches Some(s) ==> serves(
            x.world,
            stages,
            s,
            Use::Pick,
        ))
}

/// A stage that serves a use has every node that the unit keeps under that use (`key_forms_ok`,
/// `plan_in_stage`).
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub(crate) open spec fn stages_keep(x: NamedUnit, stages: Seq<StageUses>) -> bool {
    forall|s: nat, u: Use|
        s < stages.len() && #[trigger] stages[s as int].at(u) ==> unit_in_stage(
            x.world.operator_graph.stages[StageId(s)],
            x.contract,
            x.binding,
            u,
        )
}

// ---------------------------------------------------------------- C7: the step graph
// ---------------------------------------------------------------- What a key's terms are worth
/// A port with the constant member count `c` has `c` members at each item, pinned or not.
proof fn lemma_count_const(m: Mem, args: Args, p: Port, i: int, c: int)
    requires
        is_const(p.members, c),
        members_defined(m, args, p, i),
    ensures
        member_count(m, args, p, i) == c,
{
    match p.pin.get() {
        None => lemma_const(m, args, seq![i], p.members, c),
        Some(pin) => lemma_const(
            m,
            args,
            pin_point(i, 0, pinned_at(m, args, pin, i)->Some_0),
            p.members,
            c,
        ),
    }
}

/// A port whose member count is parameter `q` has as many members at each item as that parameter
/// says.
proof fn lemma_count_param(m: Mem, args: Args, p: Port, i: int, q: ParamId)
    requires
        is_var(p.members, Var::Param(q)),
        members_defined(m, args, p, i),
    ensures
        args.ints.contains_key(q),
        member_count(m, args, p, i) == args.ints[q],
{
    match p.pin.get() {
        None => lemma_var(m, args, seq![i], p.members, Var::Param(q)),
        Some(pin) => lemma_var(
            m,
            args,
            pin_point(i, 0, pinned_at(m, args, pin, i)->Some_0),
            p.members,
            Var::Param(q),
        ),
    }
}

/// The value that member `(i, j)` of port `p` names.
spec fn member_of(x: NamedUnit, p: int, i: int, j: int) -> Option<ValueId> {
    member_id(x.memory, x.args, x.names, x.binding.inputs[p], i, j)
}

/// The number of members of port `p` at item `i`.
spec fn count_of(x: NamedUnit, p: int, i: int) -> int {
    member_count(x.memory, x.args, x.contract.inputs[p], i)
}

/// Member `(i, j)` of port `p` has the key `k`, which the record names.
spec fn member_key(x: NamedUnit, p: int, i: int, j: int, k: ItemKey) -> bool {
    x.names.contains_key(k) && member_of(x, p, i, j) == Some(
        ValueId { step: x.names[k], node: x.binding.inputs[p].node },
    )
}

/// Item `i` has the key `k`, which the record names.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which the join opens to prove it
pub(super) open spec fn item_key(x: NamedUnit, i: int, k: ItemKey) -> bool {
    x.names.contains_key(k) && x.step(i) == Some(x.names[k]) && eval_affine(
        x.memory,
        x.args,
        seq![i],
        x.binding.item_group,
    ) == Some(k.group) && eval_affine(x.memory, x.args, seq![i], x.binding.item_index) == Some(
        k.index,
    )
}

/// An item that names a step has a key that the record names.
pub(super) proof fn lemma_item_key(x: NamedUnit, i: int) -> (k: ItemKey)
    requires
        x.step(i) is Some,
    ensures
        item_key(x, i, k),
{
    ItemKey {
        group: eval_affine(x.memory, x.args, seq![i], x.binding.item_group)->Some_0,
        index: eval_affine(x.memory, x.args, seq![i], x.binding.item_index)->Some_0,
    }
}

// ---------------------------------------------------------------- The member keys of each form
/// A port that has the item's own key has it at each member.
proof fn lemma_own_key(x: NamedUnit, p: int, i: int, j: int, k: ItemKey)
    requires
        shape_ok(x.contract, x.binding),
        item_key(x, i, k),
        x.binding.inputs[p].group == x.binding.item_group && x.binding.inputs[p].index
            == x.binding.item_index,
        x.binding.inputs[p].pin.get() is None,
    ensures
        member_key(x, p, i, j, k),
{
    assert(eval_affine(x.memory, x.args, seq![i, j], x.binding.item_group) == eval_affine(
        x.memory,
        x.args,
        seq![i],
        x.binding.item_group,
    )) by {
        reveal(shape_ok);
        lemma_affine_prefix(x.memory, x.args, seq![i], seq![i, j], x.binding.item_group, 1);
    }
    assert(eval_affine(x.memory, x.args, seq![i, j], x.binding.item_index) == eval_affine(
        x.memory,
        x.args,
        seq![i],
        x.binding.item_index,
    )) by {
        reveal(shape_ok);
        lemma_affine_prefix(x.memory, x.args, seq![i], seq![i, j], x.binding.item_index, 1);
    }
}

/// The load step's key, at each member of a port that has it.
proof fn lemma_load_member(x: NamedUnit, p: int, i: int, j: int)
    requires
        load_key(x.binding.inputs[p].group, x.binding.inputs[p].index),
        x.binding.inputs[p].pin.get() is None,
        x.names.contains_key(ItemKey { group: -1, index: 0 }),
    ensures
        member_key(x, p, i, j, ItemKey { group: -1, index: 0 }),
{
    lemma_const(x.memory, x.args, seq![i, j], x.binding.inputs[p].group, -1);
    lemma_const(x.memory, x.args, seq![i, j], x.binding.inputs[p].index, 0);
}

/// The value of a term that is the member or the pinned coordinate, at member `at.1` of an item
/// whose pinned value is `at.2`.
proof fn lemma_pinned_val(m: Mem, args: Args, pin: PinRef, a: Affine, at: (int, int, int), v: Var)
    requires
        is_var(a, v),
        v == Var::Dim(DimId(3)) || v == Var::Dim(DimId(1)),
        pin.get() matches Some(p) && pinned_at(m, args, p, at.0) == Some(at.2),
    ensures
        pin_eval(m, args, pin, seq![at.0, at.1], a) == Some(
            if v == Var::Dim(DimId(3)) {
                at.2
            } else {
                at.1
            },
        ),
{
    assert(a.linear.terms.len() == 1 && a.linear.terms[0] == (1int, v));
    assert(affine_pinned(a, 2));
    lemma_var(m, args, pin_point(at.0, at.1, at.2), a, v);
}

/// A pinned port whose key is its batched request and the end of the member's block: member `at.1`
/// of item `at.0` has that position of the pinned request. If a block is one position, that is the
/// member's own number.
proof fn lemma_pinned_member(x: NamedUnit, p: int, block: int, at: (int, int), s: int, n: int)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && block_end(
            x.binding.inputs[p].index,
            block,
        ),
        x.binding.inputs[p].pin.get() is Some,
        pin_at(x, p, at.0, s, n),
        x.names.contains_key(ItemKey { group: s, index: closing_place(block, at.1) }),
    ensures
        member_key(x, p, at.0, at.1, ItemKey { group: s, index: closing_place(block, at.1) }),
{
    let ((i, j), t) = (at, x.binding.inputs[p]);
    lemma_pinned_val(x.memory, x.args, t.pin, t.group, (i, j, s), Var::Dim(DimId(3)));
    lemma_block_val(x.memory, x.args, t.index, block, (i, j, s));
}

/// The value of a term for the end of the member's block, at member `at.1` of item `at.0`.
proof fn lemma_block_val(m: Mem, args: Args, a: Affine, block: int, at: (int, int, int))
    requires
        block_end(a, block),
    ensures
        affine_pinned(a, 2),
        eval_affine(m, args, pin_point(at.0, at.1, at.2), a) == Some(closing_place(block, at.1)),
{
    let pt = pin_point(at.0, at.1, at.2);
    assert(a.linear.terms.len() == 1 && a.linear.terms[0] == (block, Var::Dim(DimId(1))));
    assert(pt.len() == 4 && pt[1] == at.1);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(eval_linear(args, pt, a.linear) == Some(block - 1 + block * at.1));
}

/// Of `n` positions, a port that names a member by the end of a block of `block` positions has
/// `n / block` members, and the end of each block is one of the positions.
proof fn lemma_members_end(a: Affine, block: int, n: int)
    requires
        block_end(a, block) && block >= 1 && n >= 0,
    ensures
        members_of(a, n) == n / block,
        forall|j: int| 0 <= j < n / block ==> 0 <= #[trigger] closing_place(block, j) < n,
{
    assert(a.linear.terms.len() == 1 && a.linear.terms[0] == (block, Var::Dim(DimId(1))));
    vstd::arithmetic::div_mod::lemma_div_basics(n);
    assert forall|j: int| 0 <= j < n / block implies 0 <= #[trigger] closing_place(block, j)
        < n by {
        lemma_closed_below(block, n, j);
        vstd::arithmetic::mul::lemma_mul_nonnegative(block, j);
    }
}

/// A port whose key is the step one before its item's, in a unit whose items are the batch tokens.
proof fn lemma_back_member(x: NamedUnit, p: int, i: int, j: int)
    requires
        is_const(x.binding.inputs[p].group, -3) && x.binding.inputs[p].index == x.binding.item_index
            && batch_token_key(x.binding.item_group, x.binding.item_index),
        x.binding.inputs[p].pin.get() is None,
        x.names.contains_key(ItemKey { group: -3, index: i }),
    ensures
        member_key(x, p, i, j, ItemKey { group: -3, index: i }),
{
    lemma_const(x.memory, x.args, seq![i, j], x.binding.inputs[p].group, -3);
    lemma_var(x.memory, x.args, seq![i, j], x.binding.inputs[p].index, Var::Dim(DimId(0)));
}

/// A port whose key is the positions before the record: member `j` has position `j`.
proof fn lemma_past_member(x: NamedUnit, p: int, i: int, j: int)
    requires
        is_const(x.binding.inputs[p].group, 0) && is_var(
            x.binding.inputs[p].index,
            Var::Dim(DimId(1)),
        ),
        x.binding.inputs[p].pin.get() is None,
        x.names.contains_key(ItemKey { group: 0, index: j }),
    ensures
        member_key(x, p, i, j, ItemKey { group: 0, index: j }),
{
    lemma_const(x.memory, x.args, seq![i, j], x.binding.inputs[p].group, 0);
    lemma_var(x.memory, x.args, seq![i, j], x.binding.inputs[p].index, Var::Dim(DimId(1)));
}

/// A port whose key is one word of the batch token: every member of item `i` has the key of the
/// entry `at` that the word names.
proof fn lemma_feed_member(x: NamedUnit, p: int, i: int, j: int, at: int, q: StepId)
    requires
        is_const(x.binding.inputs[p].group, -4) && token_word(x.binding.inputs[p].index),
        x.binding.inputs[p].pin.get() is None,
        entry_named(x, p, i, at, q),
    ensures
        member_key(x, p, i, j, ItemKey { group: -4, index: at }),
{
    let a = x.binding.inputs[p].index;
    let ix = Affine { linear: a.words[0].1.index, words: Seq::empty() };
    lemma_const(x.memory, x.args, seq![i, j], x.binding.inputs[p].group, -4);
    reveal_with_fuel(sum_words, 2);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(x.args, seq![i, j], ix.linear) == eval_linear(x.args, seq![i], ix.linear));
    assert(word_value(x.memory, x.args, seq![i, j], a.words[0].1) == word_value(
        x.memory,
        x.args,
        seq![i],
        a.words[0].1,
    ));
}

/// In a unit whose items are batch tokens from `first_token` on, item `i` has the key
/// `(-2, first_token + i)`.
proof fn lemma_token_item(x: NamedUnit, i: int, k: ItemKey)
    requires
        range_key(x.binding.item_group, x.binding.item_index, 0),
        item_key(x, i, k),
    ensures
        k == (ItemKey { group: -2, index: first_token(x.binding) + i }),
{
    super::items::lemma_range_item(x.at(), i);
}

/// In a unit whose items are the batch tokens, item `i` has the key `(-2, i)`.
proof fn lemma_row_item(x: NamedUnit, i: int, k: ItemKey)
    requires
        batch_token_key(x.binding.item_group, x.binding.item_index),
        item_key(x, i, k),
    ensures
        k == (ItemKey { group: -2, index: i }),
{
    lemma_const(x.memory, x.args, seq![i], x.binding.item_group, -2);
    lemma_var(x.memory, x.args, seq![i], x.binding.item_index, Var::Dim(DimId(0)));
}

// ---------------------------------------------------------------- Rows
/// Batch token `t` of the first `n` batched requests is batch token `at.1` of some batched request
/// `at.0`.
pub(super) proof fn lemma_token_at(b: Seq<BatchedRequest>, n: int, t: int) -> (at: (int, int))
    requires
        0 <= n <= b.len(),
        0 <= t < batch_steps(b, n).len(),
    ensures
        0 <= at.0 < n,
        0 <= at.1 < b[at.0].count,
        first_token_index(b, at.0) + at.1 == t,
    decreases n,
{
    lemma_batch_len(b, n);
    if n > 0 {
        lemma_batch_len(b, n - 1);
        if t >= first_token_index(b, n - 1) {
            (n - 1, t - first_token_index(b, n - 1))
        } else {
            lemma_token_at(b, n - 1, t)
        }
    } else {
        (0, 0)
    }
}

/// In a unit whose items are batch tokens one by one, all of them or those of one GPU, an item
/// belongs to a batched request and has a position there. Its step is the one at that position of
/// the request's chain. A pinned port of the unit has that batched request as pin, and the chain up
/// to there as members.
proof fn lemma_batch_token_of_item(x: NamedUnit, kind: SubmittedAs, i: int, k: ItemKey) -> (at: (
    int,
    int,
))
    requires
        kind matches SubmittedAs::Tokens(bt) && bt.wf() && rows_named(x.names, bt.den()),
        range_key(x.binding.item_group, x.binding.item_index, 0),
        item_key(x, i, k),
        0 <= i < x.items(),
        pins_held(x, kind),
    ensures
        ({
            let b = kind->Tokens_0.den();
            let t = first_token(x.binding) + i;
            &&& 0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].chain.len() && b[at.0].chain.len() > 0
            &&& x.step(i) == Some(b[at.0].chain[at.1])
            &&& b[at.0].wf() && 0 <= t - first_token_index(b, at.0) < b[at.0].count && at.1
                == b[at.0].chain.len() - b[at.0].count + t - first_token_index(b, at.0)
            &&& forall|p: int|
                #![trigger x.binding.inputs[p]]
                0 <= p < x.contract.inputs.len() ==> pin_at(x, p, i, at.0, at.1 + 1)
        }),
{
    let b = kind->Tokens_0.den();
    let t = first_token(x.binding) + i;
    kind->Tokens_0.lemma_batch();
    lemma_token_item(x, i, k);
    lemma_rows_named(x.names, b, k);
    lemma_batch_token_in(b, StepId(0), t);
    let (s, r) = lemma_token_at(b, b.len() as int, t);
    assert(b[s].wf());
    assert(b[s].count <= b[s].chain.len()) by {
        reveal(BatchedRequest::wf);
    }
    let j = b[s].chain.len() - b[s].count + r;
    lemma_position_names_step(b, StepId(0), s, j);
    reveal(pins_held);
    assert forall|p: int|
        #![trigger x.binding.inputs[p]]
        0 <= p < x.contract.inputs.len() implies pin_at(x, p, i, s, j + 1) by {
        assert(batched_request_pinned(x, b, p, s, r));
    }
    (s, j)
}

// ---------------------------------------------------------------- C2, one lemma a form
/// The members of port `p` at item `i` are the steps that input `gi` reads from step `s`, in order.
spec fn exact_at(x: NamedUnit, i: int, p: int, s: StepId, gi: Input) -> bool {
    let ws = window_steps(x.world.step_graph, s, gi.window);
    &&& count_of(x, p, i) == ws.len()
    &&& forall|j: int|
        0 <= j < ws.len() ==> #[trigger] member_of(x, p, i, j) == Some(
            ValueId { step: ws[j], node: gi.source },
        )
}

/// The first members of port `p` at item `i` are the values of its node at the steps `c`.
#[verifier::opaque]
pub(super) closed spec fn members_are(x: NamedUnit, i: int, p: int, c: Seq<StepId>) -> bool {
    forall|j: int|
        0 <= j < c.len() ==> #[trigger] member_of(x, p, i, j) == Some(
            ValueId { step: c[j], node: x.binding.inputs[p].node },
        )
}

// ---------------------------------------------------------------- What C2 and C3 take of a unit
/// Everything that C2 and C3 need of one unit of a record: what `unit_shown` lists, and that the
/// unit fits the record's kind.
// verus-lint: allow(no-new-open-spec): the premises of the window lemmas, listed
pub(crate) open spec fn unit_given(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts) -> bool {
    unit_takes(x.frame, n, x.contract, x.binding, record_kind(rec.kind)) && unit_shown(x, rec, n)
}

/// What they need besides the kind. `pieces_example` shows that these clauses can hold together,
/// for a unit that has a port with the step before a piece and fits its kind.
// verus-lint: allow(no-new-open-spec): the premises of the window lemmas, listed
pub(crate) open spec fn unit_shown(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts) -> bool {
    &&& unit_checked(x, n)
    &&& unit_reads(
        x.world.operator_graph.nodes,
        session_edges(rec.step_schema),
        x.contract,
        x.binding,
        record_kind(rec.kind),
    )
    &&& items_ok(x.at(), rec.sub.names, rec.sub.steps)
    &&& members_counted(x)
    &&& in_frame(x.frame, x.args.ints) && per_gpu_counts_agree(rec.param_names, n, x.frame)
    &&& pins_held(x, rec.kind) && olds_counted(x.at(), rec.kind)
    &&& feeds_held(x, rec.step_schema, rec.kind) && groups_held(x, rec.step_schema, rec.kind)
    &&& previous_step_ports_held(x, rec.step_schema, rec.kind)
    &&& pieces_held(x, rec.step_schema, rec.kind)
}

/// Everything they need of the record: (a), (b) and (c) of `records_named`, and two facts about its
/// edges and counts.
// verus-lint: allow(no-new-open-spec): the premises of the window lemmas, listed
pub open spec fn record_given(
    step_graph: StepGraph,
    rec: InvocationWithGraph,
    n: KeyParts,
) -> bool {
    // A copy is treated here as the one batched request that it names (`as_token_record`).
    &&& named_as(rec.sub, rec.record, rec.kind, rec.prev) && !(rec.kind is Copies)
    &&& batched_requests_in_step_graph(step_graph, rec.step_schema, rec.kind)
    &&& counted(rec.param_names, rec.sub.args.ints, rec.kind)
    &&& rec.param_names.counts_keys(n)
    &&& after_load(step_graph, rec)
}

/// Unit `x` is one of record `rec`, and what C2 and C3 need of both is given.
spec fn given(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts) -> bool {
    unit_given(x, rec, n) && items_named(x, rec.sub.steps) && record_given(
        x.world.step_graph,
        rec,
        n,
    ) && x.names == rec.sub.names && x.args == rec.sub.args
}

/// `given`, from the premises of a unit and its record as `join` proves them.
proof fn lemma_given(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts)
    requires
        unit_given(x, rec, n),
        record_given(x.world.step_graph, rec, n),
        x.names == rec.sub.names && x.args == rec.sub.args,
    ensures
        given(x, rec, n),
{
    lemma_items_named(x.at(), x.names, rec.sub.steps);
    assert forall|i: int|
        0 <= i < x.items() && (x.contract.body.len() > 0 || x.contract.inputs.len() > 0) implies (
    #[trigger] x.step(i) matches Some(s) && (x.contract.body.len() > 0 ==> rec.sub.steps.contains(
        s,
    ))) by {
        assert(item_step(x.at().memory, x.at().args, x.names, x.at().binding, i) is Some);
    }
}

/// An item of a given unit that computes or reads names a step.
proof fn lemma_given_step(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int)
    requires
        given(x, rec, n),
        0 <= i < x.items() && (x.contract.body.len() > 0 || x.contract.inputs.len() > 0),
    ensures
        x.step(i) is Some,
{
}

/// The plan verifier found a given unit's form, operands and keys.
proof fn lemma_given_checked(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts)
    requires
        given(x, rec, n),
    ensures
        unit_checked(x, n),
{
}

/// What is given about a unit of a record of tokens: its edges, its pieces and its record.
proof fn lemma_given_tokens(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
    ensures
        unit_reads(
            x.world.operator_graph.nodes,
            session_edges(rec.step_schema),
            x.contract,
            x.binding,
            record_kind(rec.kind),
        ),
        pieces_held(x, rec.step_schema, rec.kind),
        batched_requests_in_step_graph(x.world.step_graph, rec.step_schema, rec.kind),
        rec.kind matches SubmittedAs::Tokens(bt) && bt.wf() && rows_named(x.names, bt.den()),
{
    lemma_tokens_named(rec.sub, rec.record, rec.kind->Tokens_0, rec.prev);
}

/// Port `p` names each batch token by its request and its position there, in a unit that reads a
/// group. This is a second name of the batch token's own step.
spec fn by_its_place(x: NamedUnit, p: int) -> bool {
    place_key(x.binding.inputs[p].group, x.binding.inputs[p].index) && batch_token_key(
        x.binding.item_group,
        x.binding.item_index,
    ) && has_group(x.world.operator_graph.nodes, x.binding)
}

/// Port `p` has rows from a number on as its members, in a unit that copies them: the step's own
/// rows, each by its number.
#[verifier::opaque]
spec fn by_its_rows(x: NamedUnit, n: KeyParts, p: int) -> bool {
    range_port(x.binding, p) && is_range_count(n, x.contract.inputs[p].members)
        && x.contract.body.len() == 0
}

/// Port `p` has the key and the member count of reach `r`.
spec fn keyed(x: NamedUnit, n: KeyParts, p: int, r: PortReach) -> bool {
    let (t, port, b) = (x.binding.inputs[p], x.contract.inputs[p], x.binding);
    match r {
        PortReach::Same => by_its_rows(x, n, p) || (t.group == b.item_group && t.index
            == b.item_index || by_its_place(x, p)) && t.pin.get() is None && is_const(
            port.members,
            1,
        ),
        PortReach::Load => load_key(t.group, t.index) && t.pin.get() is None && is_const(
            port.members,
            1,
        ),
        PortReach::Chain { block } => is_var(t.group, Var::Dim(DimId(3))) && block >= 1
            && block_end(t.index, block as int) && !before_own(port.members) && !counts_before(
            port.view,
            port.members,
        ) && t.pin.get() is Some && range_key(b.item_group, b.item_index, 0),
        PortReach::BeforeRecord { window, block } => is_var(t.group, Var::Dim(DimId(3)))
            && before_record_port(port) && word_said(x.contract, p) && t.pin.get() is Some
            && batch_token_key(b.item_group, b.item_index) && names_window(x, p, window, block),
        PortReach::Earlier => is_var(t.group, Var::Dim(DimId(3))) && block_end(t.index, 1)
            && before_own(port.members) && t.pin.get() is Some && batch_token_key(
            b.item_group,
            b.item_index,
        ),
        PortReach::Window { window } => is_var(t.group, Var::Dim(DimId(3))) && from_token_word(
            t.index,
        ) && t.pin.get() is Some && range_key(b.item_group, b.item_index, 0) && window >= 1
            && port.view.bounds.len() >= 2 && port.view.bounds[1] == lin_c(window as int)
            && port.members.words.len() == 3,
        PortReach::Back => is_const(t.group, -3) && t.index == b.item_index && t.pin.get() is None
            && batch_token_key(b.item_group, b.item_index) && (is_var(
            port.members,
            Var::Param(ParamId(n.back.count as nat)),
        ) || token_flag(port.members)),
        PortReach::Past => is_const(t.group, 0) && is_var(t.index, Var::Dim(DimId(1)))
            && t.pin.get() is None && is_var(
            port.members,
            Var::Param(ParamId(n.past.count as nat)),
        ),
        PortReach::Feed => is_const(t.group, -4) && token_word(t.index) && t.pin.get() is None
            && batch_token_key(b.item_group, b.item_index) && token_word(port.members),
        PortReach::Piece => is_const(t.group, -3) && pinned_word(t.index) && t.pin.get() is Some
            && batch_token_key(b.item_group, b.item_index) && pinned_flag(port.members),
        PortReach::Group { .. } => is_var(t.group, Var::Dim(DimId(3))) && from_token_word(t.index)
            && t.pin.get() is Some && batch_token_key(b.item_group, b.item_index)
            && port.members.words.len() == 2,
        PortReach::Alone { window } => is_var(t.group, Var::Dim(DimId(3))) && t.pin.get() is Some
            && batch_token_key(b.item_group, b.item_index) && !by_place(b) && match window {
            None => block_end(t.index, 1) && !before_own(port.members) && !counts_before(
                port.view,
                port.members,
            ),
            Some(w) => from_token_word(t.index) && w >= 1 && port.view.bounds.len() >= 2
                && port.view.bounds[1] == lin_c(w as int) && port.members.words.len() == 3,
        },
        PortReach::Value { kind } => is_const(t.group, value_group(kind)) && t.pin.get() is None
            && batch_token_key(b.item_group, b.item_index) && (token_word(t.index) && token_flag(
            port.members,
        ) || is_const(t.index, 0) && is_const(port.members, 0)),
    }
}

/// Port `p` has a known form, and every operand that reads it does so with that form's reach.
proof fn lemma_keyed(x: NamedUnit, n: KeyParts, kind: InvocationKind, p: int) -> (r: PortReach)
    requires
        unit_keys_ok(x.world.operator_graph.nodes, n, x.contract, x.binding),
        ports_named(x.contract, x.binding, kind),
        0 <= p < x.contract.inputs.len(),
    ensures
        x.binding.inputs.len() == x.contract.inputs.len(),
        keyed(x, n, p, r),
        read_with(x.world.operator_graph.nodes, n, x.contract, x.binding, p, r),
{
    reveal(unit_keys_ok);
    let ns = x.world.operator_graph.nodes;
    assert(port_key_ok(ns, n, x.contract, x.binding, p));
    reveal(port_key_ok);
    reveal(by_its_rows);
    if keyed(x, n, p, PortReach::Same) && read_with(
        ns,
        n,
        x.contract,
        x.binding,
        p,
        PortReach::Same,
    ) {
        PortReach::Same
    } else if keyed(x, n, p, PortReach::Load) && read_with(
        ns,
        n,
        x.contract,
        x.binding,
        p,
        PortReach::Load,
    ) {
        PortReach::Load
    } else if exists|k: u64| #[trigger]
        read_ends(ns, n, x.contract, x.binding, p, k) && keyed(
            x,
            n,
            p,
            PortReach::Chain { block: k },
        ) {
        let k = choose|k: u64| #[trigger]
            read_ends(ns, n, x.contract, x.binding, p, k) && keyed(
                x,
                n,
                p,
                PortReach::Chain { block: k },
            );
        PortReach::Chain { block: k }
    } else if keyed(x, n, p, PortReach::Back) && read_with(
        ns,
        n,
        x.contract,
        x.binding,
        p,
        PortReach::Back,
    ) {
        PortReach::Back
    } else if keyed(x, n, p, PortReach::Feed) && read_with(
        ns,
        n,
        x.contract,
        x.binding,
        p,
        PortReach::Feed,
    ) {
        PortReach::Feed
    } else if exists|w: u64| #[trigger]
        read_window(ns, n, x.contract, x.binding, p, w) && keyed(
            x,
            n,
            p,
            PortReach::Window { window: w },
        ) {
        let w = choose|w: u64| #[trigger]
            read_window(ns, n, x.contract, x.binding, p, w) && keyed(
                x,
                n,
                p,
                PortReach::Window { window: w },
            );
        PortReach::Window { window: w }
    } else if keyed(x, n, p, PortReach::Piece) && read_with(
        ns,
        n,
        x.contract,
        x.binding,
        p,
        PortReach::Piece,
    ) {
        PortReach::Piece
    } else if exists|w: Option<u64>| #[trigger]
        read_group(ns, n, x.contract, x.binding, p, w) && keyed(
            x,
            n,
            p,
            PortReach::Group { window: w },
        ) {
        let w = choose|w: Option<u64>| #[trigger]
            read_group(ns, n, x.contract, x.binding, p, w) && keyed(
                x,
                n,
                p,
                PortReach::Group { window: w },
            );
        PortReach::Group { window: w }
    } else if exists|w: Option<u64>| #[trigger]
        read_alone(ns, n, x.contract, x.binding, p, w) && keyed(
            x,
            n,
            p,
            PortReach::Alone { window: w },
        ) {
        let w = choose|w: Option<u64>| #[trigger]
            read_alone(ns, n, x.contract, x.binding, p, w) && keyed(
                x,
                n,
                p,
                PortReach::Alone { window: w },
            );
        PortReach::Alone { window: w }
    } else if exists|kind: u64| #[trigger]
        read_value(ns, n, x.contract, x.binding, p, kind) && keyed(
            x,
            n,
            p,
            PortReach::Value { kind },
        ) {
        let kind = choose|kind: u64| #[trigger]
            read_value(ns, n, x.contract, x.binding, p, kind) && keyed(
                x,
                n,
                p,
                PortReach::Value { kind },
            );
        PortReach::Value { kind }
    } else if keyed(x, n, p, PortReach::Earlier) && read_with(
        ns,
        n,
        x.contract,
        x.binding,
        p,
        PortReach::Earlier,
    ) {
        PortReach::Earlier
    } else if exists|of: (Option<u64>, u64)| #[trigger]
        read_before_record(ns, n, x.contract, x.binding, p, of) && keyed(
            x,
            n,
            p,
            PortReach::BeforeRecord { window: of.0, block: of.1 },
        ) {
        let of = choose|of: (Option<u64>, u64)| #[trigger]
            read_before_record(ns, n, x.contract, x.binding, p, of) && keyed(
                x,
                n,
                p,
                PortReach::BeforeRecord { window: of.0, block: of.1 },
            );
        PortReach::BeforeRecord { window: of.0, block: of.1 }
    } else {
        PortReach::Past
    }
}

/// The ports of a unit with an item have only keys that the record names.
proof fn lemma_ports_named(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int, p: int)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
    ensures
        ports_named(x.contract, x.binding, record_kind(rec.kind)),
{
    if is_const(x.contract.items, 0) {
        lemma_const(x.memory, x.args, Seq::empty(), x.contract.items, 0);
    }
}

/// In a record of one request, a unit whose items are the batch tokens has only item 0, which names
/// the record's one step.
proof fn lemma_one_item(x: NamedUnit, r: OneRequestInvocation, i: int, k: ItemKey)
    requires
        x.names == last_step_names(r, StepId(0)),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        item_key(x, i, k),
    ensures
        i == 0,
        r.last == x.step(i),
{
    lemma_row_item(x, i, k);
    lemma_last_step_names(r, StepId(0));
}

/// In a record of one request, an item that computes a step of the record computes its one step.
proof fn lemma_one_step(x: NamedUnit, n: KeyParts, r: OneRequestInvocation, i: int, k: ItemKey)
    requires
        x.names == last_step_names(r, StepId(0)),
        r.wf(StepId(0)),
        item_key_ok(n, x.contract, x.binding),
        x.contract.body.len() > 0,
        item_key(x, i, k),
        r.steps().contains(x.names[k]),
    ensures
        r.last == Some(x.names[k]),
{
    reveal(item_key_ok);
    lemma_last_step_names(r, StepId(0));
    if is_const(x.binding.item_group, -2) {
        lemma_const(x.memory, x.args, seq![i], x.binding.item_group, -2);
    } else {
        lemma_const(x.memory, x.args, seq![i], x.binding.item_group, -1);
        lemma_last_step_past_load(r);
        let y = choose|y: int| 0 <= y < r.steps().len() && r.steps()[y] == x.names[k];
        assert(r.steps()[y].0 > 0);
    }
}

/// Position `j` of the request's input has a name.
proof fn lemma_input_named(r: OneRequestInvocation, j: int)
    requires
        0 <= j < r.input.len(),
    ensures
        last_step_names(r, StepId(0)).contains_key(ItemKey { group: 0, index: j }),
        last_step_names(r, StepId(0))[(ItemKey { group: 0, index: j })] == r.input[j],
{
    lemma_last_step_names(r, StepId(0));
}

/// The steps of a record of one request have higher numbers than the load step.
proof fn lemma_last_step_past_load(r: OneRequestInvocation)
    requires
        r.wf(StepId(0)),
    ensures
        forall|y: int| 0 <= y < r.steps().len() ==> (#[trigger] r.steps()[y]).0 > 0,
{
    reveal(OneRequestInvocation::wf);
    assert(r.input[0].0 > 0);
    assert forall|y: int| 0 <= y < r.input.len() implies (#[trigger] r.input[y]).0 > 0 by {
        if y > 0 {
            assert(r.input[0].0 < r.input[y].0);
        }
    }
}

// ---------------------------------------------------------------- C2
/// A record with batched requests names the load step under the load key.
proof fn lemma_load_named(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts)
    requires
        given(x, rec, n),
        of_rows(rec.kind),
    ensures
        x.names.contains_key(ItemKey { group: -1, index: 0 }),
        x.names[(ItemKey { group: -1, index: 0 })] == StepId(0),
{
    match rec.kind {
        SubmittedAs::Tokens(bt) => {
            lemma_load_name(bt.den(), StepId(0));
            lemma_tokens_named(rec.sub, rec.record, bt, rec.prev);
            lemma_rows_named(x.names, bt.den(), ItemKey { group: -1, index: 0 });
        },
        SubmittedAs::Values(bt) => lemma_load_name(bt.den(), StepId(0)),
        SubmittedAs::OneRequest { last_step: r, .. } => lemma_last_step_names(r, StepId(0)),
        _ => {},
    }
}

/// C2 where the graph reads the port one step back or before the record, in a record of one
/// request.
proof fn lemma_earlier_step_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    gi: Input,
)
    requires
        given(x, rec, n),
        of_one_request(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
        x.contract.body.len() > 0,
        gi.source == x.binding.inputs[p].node,
        earlier_step_edge(
            session_edges(rec.step_schema),
            record_kind(rec.kind),
            x.binding.inputs[p].group,
        ) == Some(gi.window.edge),
        (keyed(x, n, p, PortReach::Back) && is_var(
            x.contract.inputs[p].members,
            Var::Param(ParamId(n.back.count as nat)),
        ) && reaches(n, PortReach::Back, gi.window)) || (keyed(x, n, p, PortReach::Past) && reaches(
            n,
            PortReach::Past,
            gi.window,
        )),
    ensures
        x.step(i) matches Some(s) && exact_at(x, i, p, s, gi),
{
    hide(eval_affine);
    reveal(earlier_step_edge);
    let r = rec.kind->last_step;
    assert(x.step(i) is Some);
    let k = lemma_item_key(x, i);
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i));
    assert(item_key_ok(n, x.contract, x.binding)) by {
        reveal(unit_keys_ok);
    }
    lemma_one_step(x, n, r, i, k);
    let s = x.names[k];
    reveal(rows_counted);
    if keyed(x, n, p, PortReach::Back) {
        lemma_one_item(x, r, i, k);
        lemma_count_param(x.memory, x.args, x.contract.inputs[p], i, ParamId(n.back.count as nat));
        lemma_back_exact(x, r, i, p, s, gi);
    } else {
        lemma_count_param(x.memory, x.args, x.contract.inputs[p], i, ParamId(n.past.count as nat));
        lemma_past_exact(x, r, i, p, s, gi);
    }
}

/// C2 where the graph reads the port at every step of the request's chain, at the last ones or at
/// those before the batch token's own, in a record of tokens.
proof fn lemma_kept_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    gi: Input,
    r: PortReach,
)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        gi.source == x.binding.inputs[p].node,
        looks_back(gi) ==> earlier_step_edge(
            session_edges(rec.step_schema),
            record_kind(rec.kind),
            x.binding.inputs[p].group,
        ) == Some(gi.window.edge),
        r is Chain || r is Window || r is Earlier,
        keyed(x, n, p, r) && reaches(n, r, gi.window),
    ensures
        x.step(i) matches Some(s) && exact_at(x, i, p, s, gi),
{
    reveal(earlier_step_edge);
    let b = rec.kind->Tokens_0.den();
    assert(x.step(i) is Some);
    let k = lemma_item_key(x, i);
    lemma_tokens_named(rec.sub, rec.record, rec.kind->Tokens_0, rec.prev);
    lemma_range_key(x.binding.item_group, x.binding.item_index);
    let at = lemma_batch_token_of_item(x, rec.kind, i, k);
    rec.kind->Tokens_0.lemma_batch();
    assert(b[at.0].wf());
    assert(pin_at(x, p, i, at.0, at.1 + 1)) by {
        assert(x.binding.inputs[p] == x.binding.inputs[p]);
    }
    if let PortReach::Chain { block } = r {
        lemma_chain_exact(x, b, i, p, at, gi, block);
    } else if r is Earlier {
        earlier_port::lemma_earlier_exact(x, b, i, p, at, gi);
    } else {
        assert(last_members(x.memory, x.args, x.contract.inputs[p], x.binding.inputs[p], i));
        lemma_last_exact(x, b, i, p, at, gi);
    }
}

/// What the record's words say of one port that reads kept outputs.
proof fn lemma_feed_held(x: NamedUnit, g: StepSchema, kind: SubmittedAs, p: int, i: int)
    requires
        feeds_held(x, g, kind) && of_tokens(kind),
        batch_token_key(x.binding.item_group, x.binding.item_index) && is_const(
            x.binding.inputs[p].group,
            -4,
        ),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len(),
    ensures
        feed_at(x, g, p, i),
{
    reveal(feeds_held);
}

/// `feed_at` of a feed port `p` of a unit of a record of tokens, at item `i`.
proof fn lemma_feed_known(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int, p: int)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
        keyed(x, n, p, PortReach::Feed),
    ensures
        feed_at(x, rec.step_schema, p, i),
{
    lemma_ports_named(x, rec, n, i, p);
    lemma_keyed(x, n, record_kind(rec.kind), p);
    lemma_feed_held(x, rec.step_schema, rec.kind, p, i);
}

/// `previous_step_member_matches` of a port `p` that reads the step before, in a unit of a record
/// of tokens, at item `i`.
proof fn lemma_back_known(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int, p: int)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
        keyed(x, n, p, PortReach::Back),
    ensures
        previous_step_member_matches(x, rec.step_schema, p, i),
{
    reveal(previous_step_ports_held);
    lemma_ports_named(x, rec, n, i, p);
    lemma_keyed(x, n, record_kind(rec.kind), p);
}

/// The port that an operand of the form `Operand::Carry` starts from, by the plan's check. The
/// graph reads it one step back, on the edge between records. It is the port of a piece, and its
/// index names the piece's first batch token (`read_with`). So the record is one of tokens.
proof fn lemma_carry_port(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, at: (int, int, int))
    requires
        given(x, rec, n),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
        0 <= at.2 < x.contract.body[at.1].args.len(),
        x.contract.body[at.1].args[at.2] is Carry,
    ensures
        ({
            let (o, gi) = (
                x.contract.body[at.1].args[at.2],
                x.world.operator_graph.nodes[x.binding.body_nodes[at.1]].inputs[at.2],
            );
            let p = o->Carry_init as int;
            &&& p < x.contract.inputs.len() && x.binding.inputs.len() == x.contract.inputs.len()
            &&& gi.source == x.binding.inputs[p].node && gi.window.lo == 1 && gi.window.hi == Some(
                2nat,
            ) && gi.window.pick is Each
            &&& gi.window.edge == session_edges(rec.step_schema).back
            &&& of_piece(x, p) && pinned_word(x.binding.inputs[p].index) && batch_token_key(
                x.binding.item_group,
                x.binding.item_index,
            )
            &&& o->Carry_cont == later_token(x.binding.inputs[p].index)
            &&& of_tokens(rec.kind)
        }),
{
    reveal(operand_follows);
    let (i, bi, a) = at;
    let (o, gi) = (
        x.contract.body[bi].args[a],
        x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a],
    );
    let p = o->Carry_init as int;
    lemma_given_checked(x, rec, n);
    lemma_graph_ok(x.world.operator_graph, x.contract, x.binding);
    assert(operand_follows(x.world.operator_graph, x.contract, x.binding, bi, a));
    assert(p < x.contract.inputs.len() && gi.source == x.binding.inputs[p].node && gi.window.lo == 1
        && gi.window.hi == Some(2nat) && gi.window.pick is Each) by {
        reveal(coral_spec::execution::kernel_contract::carry_follows);
    }
    lemma_ports_named(x, rec, n, i, p);
    let r = lemma_keyed(x, n, record_kind(rec.kind), p);
    assert(r is Piece && o->Carry_cont == later_token(x.binding.inputs[p].index)) by {
        reveal(read_with);
        assert(starts_from(x.contract.body[bi].args[a], p));
    }
    lemma_kind_of_port(x, rec, n, i, p, r);
    lemma_given_tokens(x, rec, n);
    assert(gi.window.edge == session_edges(rec.step_schema).back) by {
        reveal(unit_reads);
        reveal(earlier_step_edge);
    }
}

/// C2 for an operand that continues from the batch token before (`Operand::Carry`): the item is a
/// batch token of a request's piece (`goes_on`).
proof fn lemma_carry_exact(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, at: (int, int, int))
    requires
        given(x, rec, n),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
        0 <= at.2 < x.contract.body[at.1].args.len(),
        x.contract.body[at.1].args[at.2] is Carry,
    ensures
        members_exact(x.world, x.contract, x.binding, x.args, x.names, x.memory, at.0, at.1, at.2),
{
    let (i, bi, a) = at;
    let gi = x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a];
    let p = x.contract.body[bi].args[a]->Carry_init as int;
    lemma_carry_port(x, rec, n, at);
    lemma_given_step(x, rec, n, i);
    lemma_given_tokens(x, rec, n);
    let bt = rec.kind->Tokens_0;
    let k = lemma_item_key(x, i);
    let row = lemma_piece_row(x, rec.step_schema, rec.kind, i, p, k);
    assert(carries_chain(rec.step_schema)) by {
        reveal(pieces_held);
        assert(of_piece(x, p) && piece_at(x, rec.step_schema, bt.den(), p, row.0, row.1));
    }
    if row.1 > 0 {
        lemma_row_start_low(bt.den(), row.0);
        lemma_given_step(x, rec, n, i - 1);
    }
    lemma_goes_on_exact(x, rec.step_schema, bt, (p, row.0, row.1), gi);
}

/// **C2 for one operand of one item** (`members_exact`): at item `at.0`, the members of the port
/// that operand `at.2` of body node `at.1` reads are exactly the steps of the graph input's window.
proof fn lemma_operand_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int, int),
)
    requires
        given(x, rec, n),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
        0 <= at.2 < x.contract.body[at.1].args.len(),
    ensures
        members_exact(x.world, x.contract, x.binding, x.args, x.names, x.memory, at.0, at.1, at.2),
{
    let (i, bi, a) = at;
    assert(x.step(i) is Some);
    lemma_given_checked(x, rec, n);
    if x.contract.body[bi].args[a] is Carry {
        lemma_carry_exact(x, rec, n, at);
    } else if x.contract.body[bi].args[a] is Extended {
        let read = super::extends::lemma_extended_port(x, rec, n, at);
        let p = x.contract.body[bi].args[a]->Extended_init as int;
        let row = stored_port::lemma_stored_at(x, rec, n, i, p, read);
        super::extends::lemma_extended_operand(x, rec, n, at, row, read);
    } else if let Operand::Input(q) = x.contract.body[bi].args[a] {
        let p = q as int;
        let s = x.step(i)->Some_0;
        let gi = x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a];
        operand_port::lemma_operand_port(x, rec, n, at, p);
        assert forall|j: int|
            0 <= j < window_steps(
                x.world.step_graph,
                s,
                gi.window,
            ).len() implies #[trigger] member_id(
            x.memory,
            x.args,
            x.names,
            x.binding.inputs[p],
            i,
            j,
        ) == Some(
            ValueId { step: window_steps(x.world.step_graph, s, gi.window)[j], node: gi.source },
        ) by {
            assert(member_of(x, p, i, j) is Some);
        }
    }
}

// ---------------------------------------------------------------- C3
/// The graph has the stage of every step.
pub(super) proof fn lemma_stage_known(g: OperatorGraph, step_graph: StepGraph, l: LinksV, s: StepId)
    requires
        links_ok(g, l),
        steps_follow(step_graph, l),
        s.0 < step_graph.steps.len(),
    ensures
        g.stages.contains_key(step_graph.steps[s.0 as int].stage),
{
    reveal(steps_follow);
    reveal(links_ok);
    reveal(stages_ok);
    reveal(weights_loaded);
    reveal(load_stage_ok);
    reveal(coral_spec::serving::aux_inputs::aux_input_kinds_ok);
}

/// If the stage of a step serves a use, the step has the value of every node that the unit keeps
/// under that use.
proof fn lemma_served(x: NamedUnit, stages: Seq<StageUses>, p: int, s: StepId, u: Use)
    requires
        operator_graph_nodes_ok(x.world.operator_graph),
        stages_keep(x, stages),
        serves(x.world, stages, s, u),
        x.world.operator_graph.stages.contains_key(x.world.step_graph.steps[s.0 as int].stage),
        0 <= p < x.binding.inputs.len(),
        port_step_as(x.contract, x.binding, p, u),
    ensures
        instantiated(
            x.world.operator_graph,
            x.world.step_graph,
            ValueId { step: s, node: x.binding.inputs[p].node },
        ),
{
    let st = x.world.step_graph.steps[s.0 as int].stage;
    assert(stages[st.0 as int].at(u));
    assert(unit_in_stage(x.world.operator_graph.stages[StageId(st.0)], x.contract, x.binding, u));
    reveal(unit_in_stage);
    assert(StageId(st.0) == st);
}

/// In a unit that reads, an item that is an old position is one of the record's first batched
/// request.
proof fn lemma_old_group(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int, k: ItemKey)
    requires
        given(x, rec, n) && x.contract.inputs.len() > 0 && 0 <= i < x.items() && item_key(x, i, k),
    ensures
        old_key(x.binding.item_group, x.binding.item_index) ==> k.group == 0,
{
    if old_key(x.binding.item_group, x.binding.item_index) {
        lemma_old_key(x.binding.item_group, x.binding.item_index);
        if names_nothing(x.contract) {
            assert(is_const(x.contract.items, 0));
            lemma_const(x.memory, x.args, Seq::empty(), x.contract.items, 0);
        } else {
            assert(rec.kind is Tokens) by {
                reveal(items_fit);
            }
            reveal(olds_counted);
            assert(eval_affine(x.at().memory, x.at().args, seq![i], x.at().binding.item_group)
                == Some(0int));
        }
    }
}

/// An item's own key has a use, which the stage of its step serves.
pub(super) proof fn lemma_own_use(
    x: NamedUnit,
    n: KeyParts,
    stages: Seq<StageUses>,
    i: int,
    k: ItemKey,
) -> (u: Use)
    requires
        item_key_ok(n, x.contract, x.binding),
        item_key(x, i, k),
        old_key(x.binding.item_group, x.binding.item_index) ==> k.group == 0,
        0 <= i < x.items(),
        names_serve(x.world, stages, x.names),
        picks_serve(x, stages),
    ensures
        names_step_as(x.binding, x.binding.item_group, x.binding.item_index, u),
        serves(x.world, stages, x.names[k], u),
{
    reveal(item_key_ok);
    reveal(names_serve);
    let g = x.binding.item_group;
    lemma_old_key(g, x.binding.item_index);
    if is_const(g, -2) {
        lemma_const(x.memory, x.args, seq![i], g, -2);
        if by_number(g, x.binding.item_index) {
            Use::BatchToken
        } else {
            assert(x.step(i) is Some);
            Use::Pick
        }
    } else if is_const(g, -1) {
        lemma_const(x.memory, x.args, seq![i], g, -1);
        Use::Load
    } else if is_param(g) {
        Use::Kept
    } else {
        lemma_const(x.memory, x.args, seq![i], g, 0);
        Use::Past
    }
}

/// Which records a port of a unit with items allows, by the form of its key (`plan_takes`). A
/// batched request, a kept output or the step before a piece: only a record of tokens. The input
/// before the record: only a record of one request. The step before: either of them. In a record of
/// one request, the member count of such a port is a parameter of the record.
proof fn lemma_kind_of_port(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    r: PortReach,
)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, p, r),
    ensures
        r is Chain || r is Earlier || r is Window || r is Group || r is Alone ==> of_tokens(
            rec.kind,
        ),
        r is Past ==> of_one_request(rec.kind),
        r is Back ==> of_tokens(rec.kind) || of_one_request(rec.kind) && is_var(
            x.contract.inputs[p].members,
            Var::Param(ParamId(n.back.count as nat)),
        ),
        r is Feed ==> of_tokens(rec.kind),
        r is Piece ==> of_tokens(rec.kind),
        r is BeforeRecord ==> of_tokens(rec.kind),
{
    if is_const(x.contract.items, 0) {
        lemma_const(x.memory, x.args, Seq::empty(), x.contract.items, 0);
    }
    reveal(items_fit);
    reveal(ports_fit);
    assert(x.binding.inputs[p].group == x.binding.inputs[p].group);
    assert(is_const(x.binding.inputs[p].group, -3) ==> if x.binding.inputs[p].pin.get() is Some {
        record_kind(rec.kind) is Tokens
    } else {
        backs_fit(x.contract.inputs[p].members, record_kind(rec.kind))
    }) by {
        reveal(ports_named);
    }
}

/// In a record of one request, the key and the use of a member that is earlier than its item.
proof fn lemma_earlier_step_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
) -> (at: (ItemKey, Use))
    requires
        given(x, rec, n),
        of_one_request(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        keyed(x, n, p, PortReach::Back) && is_var(
            x.contract.inputs[p].members,
            Var::Param(ParamId(n.back.count as nat)),
        ) || keyed(x, n, p, PortReach::Past),
    ensures
        member_key(x, p, i, j, at.0),
        names_step_as(x.binding, x.binding.inputs[p].group, x.binding.inputs[p].index, at.1),
        at.0.group == -3 && at.1 is Back || at.0.group == 0 && at.1 is Past,
{
    if keyed(x, n, p, PortReach::Back) {
        lemma_back_step_use(x, rec, n, i, p, j);
        (ItemKey { group: -3, index: i }, Use::Back)
    } else {
        lemma_past_step_use(x, rec, n, i, p, j);
        (ItemKey { group: 0, index: j }, Use::Past)
    }
}

/// The same for a member that is the step before its item.
proof fn lemma_back_step_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
)
    requires
        given(x, rec, n),
        of_one_request(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        keyed(x, n, p, PortReach::Back) && (is_var(
            x.contract.inputs[p].members,
            Var::Param(ParamId(n.back.count as nat)),
        ) || keyed(x, n, p, PortReach::Past)),
    ensures
        member_key(x, p, i, j, ItemKey { group: -3, index: i }),
        names_step_as(x.binding, x.binding.inputs[p].group, x.binding.inputs[p].index, Use::Back),
{
    hide(eval_affine);
    let r = rec.kind->last_step;
    assert(x.step(i) is Some);
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i));
    lemma_last_step_names(r, StepId(0));
    reveal(rows_counted);
    let k = lemma_item_key(x, i);
    lemma_one_item(x, r, i, k);
    lemma_count_param(x.memory, x.args, x.contract.inputs[p], i, ParamId(n.back.count as nat));
    lemma_back_member(x, p, i, j);
}

/// The same for a member that is a step of the request's input.
proof fn lemma_past_step_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
)
    requires
        given(x, rec, n),
        of_one_request(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        keyed(x, n, p, PortReach::Past),
    ensures
        member_key(x, p, i, j, ItemKey { group: 0, index: j }),
        names_step_as(x.binding, x.binding.inputs[p].group, x.binding.inputs[p].index, Use::Past),
{
    let r = rec.kind->last_step;
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i));
    lemma_last_step_names(r, StepId(0));
    reveal(rows_counted);
    lemma_count_param(x.memory, x.args, x.contract.inputs[p], i, ParamId(n.past.count as nat));
    lemma_input_named(r, j);
    lemma_past_member(x, p, i, j);
}

/// Key `k` names a step of a request's chain before its last one, in a record of tokens.
pub(super) open spec fn older_key(x: NamedUnit, kind: SubmittedAs, k: ItemKey) -> bool {
    let b = kind->Tokens_0.den();
    &&& 0 <= k.group < b.len() && 0 <= k.index < b[k.group].chain.len() - 1
    &&& x.names[k] == b[k.group].chain[k.index]
}

/// In a record of tokens, the key of a member that is a position of its request's chain.
proof fn lemma_kept_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
    r: PortReach,
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        r is Chain || r is Window || r is Earlier,
        keyed(x, n, p, r),
    ensures
        member_key(x, p, i, j, k),
        k.group >= 0,
        r is Earlier ==> older_key(x, rec.kind, k),
{
    let at = lemma_kept_row(x, rec, n, i, p, r);
    if r is Window {
        lemma_window_use(x, rec, n, (i, p, j), r, at)
    } else if r is Earlier {
        earlier_port::lemma_earlier_use(x, rec, n, (i, p, j), at)
    } else {
        lemma_block_use(x, rec, n, (i, p, j), r, at)
    }
}

/// In a unit whose items are the batch tokens, item `i` is batch token `at.1` of batched request
/// `at.0`, and port `p` has the step before that request's piece.
proof fn lemma_piece_row(
    x: NamedUnit,
    g: StepSchema,
    kind: SubmittedAs,
    i: int,
    p: int,
    k: ItemKey,
) -> (at: (int, int))
    requires
        kind matches SubmittedAs::Tokens(bt) && rows_named(x.names, bt.den()),
        pieces_held(x, g, kind),
        batch_token_key(x.binding.item_group, x.binding.item_index) && item_key(x, i, k),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len()
            && of_piece(x, p),
    ensures
        0 <= at.0 < kind->Tokens_0.den().len() && 0 <= at.1 < kind->Tokens_0.den()[at.0].count,
        first_token_index(kind->Tokens_0.den(), at.0) + at.1 == i,
        piece_at(x, g, kind->Tokens_0.den(), p, at.0, at.1),
{
    let b = kind->Tokens_0.den();
    lemma_row_item(x, i, k);
    lemma_rows_named(x.names, b, k);
    lemma_batch_token_in(b, StepId(0), i);
    let (s, r) = lemma_token_at(b, b.len() as int, i);
    assert(piece_at(x, g, b, p, s, r)) by {
        reveal(pieces_held);
    }
    (s, r)
}

/// In a record of tokens, the key of a member that is the step before its request's piece.
proof fn lemma_piece_use(
    x: NamedUnit,
    g: StepSchema,
    kind: SubmittedAs,
    own: ItemKey,
    at: (int, int, int),
) -> (k: ItemKey)
    requires
        kind matches SubmittedAs::Tokens(bt) && rows_named(x.names, bt.den()),
        pieces_held(x, g, kind),
        batch_token_key(x.binding.item_group, x.binding.item_index) && item_key(x, at.0, own),
        0 <= at.0 < x.items() && 0 <= at.1 < x.contract.inputs.len() && at.1
            < x.binding.inputs.len() && of_piece(x, at.1),
        0 <= at.2 < count_of(x, at.1, at.0),
    ensures
        member_key(x, at.1, at.0, at.2, k),
        k.group == -3,
{
    let (i, p, j) = at;
    let row = lemma_piece_row(x, g, kind, i, p, own);
    let b = kind->Tokens_0.den();
    lemma_piece_member(x, g, b, p, row, j);
    ItemKey { group: -3, index: first_token_index(b, row.0) }
}

/// The parent of a step on the feed edge gives an output, so its stage serves what a batch token
/// reads there.
proof fn lemma_fed_stage(
    x: NamedUnit,
    rec: InvocationWithGraph,
    stages: Seq<StageUses>,
    l: LinksV,
    s: StepId,
    q: StepId,
)
    requires
        links_ok(x.world.operator_graph, l) && steps_follow(x.world.step_graph, l),
        session_edges(rec.step_schema) == key_edges(l),
        fed_by(x.world.step_graph, rec.step_schema, s) == Some(q),
        rec.kind is Tokens && feeds_served(rec.kind, l, stages),
    ensures
        serves(x.world, stages, q, Use::Feed),
{
    let e = l.feed->Some_0.edge;
    assert(e != l.load_edge) by {
        reveal(links_ok);
        reveal(device_feed_ok);
    }
    super::staged::lemma_rule_edges(x.world.operator_graph, l);
    assert(parent(x.world.step_graph, s, e) == Some(q));
    reveal(steps_follow);
    reveal(may_follow);
    assert(output_stage(l, x.world.step_graph.steps[q.0 as int].stage));
}

/// **C3 for one member**: member `at.2` of port `at.1` at item `at.0` names an instantiated value.
proof fn lemma_member_held(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    stages: Seq<StageUses>,
    l: LinksV,
    at: (int, int, int),
)
    requires
        given(x, rec, n),
        operator_graph_nodes_ok(x.world.operator_graph) && links_ok(x.world.operator_graph, l)
            && steps_follow(x.world.step_graph, l),
        names_serve(x.world, stages, x.names),
        older_serve(x.world.step_graph, stages, rec.kind),
        picks_serve(x, stages),
        stages_keep(x, stages),
        session_edges(rec.step_schema) == key_edges(l) && feeds_served(rec.kind, l, stages),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.inputs.len(),
        0 <= at.2 < count_of(x, at.1, at.0),
    ensures
        member_of(x, at.1, at.0, at.2) matches Some(id) && instantiated(
            x.world.operator_graph,
            x.world.step_graph,
            id,
        ),
{
    hide(eval_affine);
    let (i, p, j) = at;
    assert(x.step(i) is Some);
    let own = lemma_item_key(x, i);
    lemma_ports_named(x, rec, n, i, p);
    let r = lemma_keyed(x, n, record_kind(rec.kind), p);
    lemma_kind_of_port(x, rec, n, i, p, r);
    let (k, u) = match r {
        PortReach::Same if by_its_rows(x, n, p) => (
            rows_port::lemma_rows_use(x, rec, n, i, p, j),
            Use::BatchToken,
        ),
        PortReach::Same if by_its_place(x, p) => (own, lemma_place_use(x, rec, n, stages, at, own)),
        PortReach::Same => {
            lemma_own_key(x, p, i, j, own);
            assert(item_key_ok(n, x.contract, x.binding)) by {
                reveal(unit_keys_ok);
            }
            lemma_old_group(x, rec, n, i, own);
            (own, lemma_own_use(x, n, stages, i, own))
        },
        PortReach::Load => {
            assert(x.names.contains_key(ItemKey { group: -1, index: 0 })) by {
                if of_rows(rec.kind) {
                    lemma_load_named(x, rec, n);
                }
            }
            lemma_load_member(x, p, i, j);
            (ItemKey { group: -1, index: 0 }, Use::Load)
        },
        PortReach::Chain { .. } | PortReach::Window { .. } => (
            lemma_kept_use(x, rec, n, i, p, j, r),
            Use::Kept,
        ),
        PortReach::Earlier => (lemma_kept_use(x, rec, n, i, p, j, r), Use::Older),
        PortReach::BeforeRecord { window, block } => (
            stored_port::lemma_stored_use(x, rec, n, at, (window, block)),
            Use::Kept,
        ),
        PortReach::Feed => {
            lemma_feed_known(x, rec, n, i, p);
            feed_port::lemma_feed_form(x, n, p);
            (feed_port::lemma_feed_served(x, rec, stages, l, at), Use::Feed)
        },
        PortReach::Group { .. } => (lemma_group_use(x, rec, n, i, p, j, r), Use::Kept),
        PortReach::Alone { .. } => (lemma_alone_use(x, rec, n, i, p, j, r), Use::Kept),
        PortReach::Value { .. } => {
            let k = value_ports_proof::lemma_value_use(x, rec, n, stages, l, at, r);
            (k, Use::Value)
        },
        PortReach::Piece => {
            lemma_tokens_named(rec.sub, rec.record, rec.kind->Tokens_0, rec.prev);
            (lemma_piece_use(x, rec.step_schema, rec.kind, own, at), Use::Back)
        },
        PortReach::Back if of_tokens(rec.kind) => {
            lemma_back_known(x, rec, n, i, p);
            lemma_back_member(x, p, i, j);
            (ItemKey { group: -3, index: i }, Use::Back)
        },
        _ => lemma_earlier_step_use(x, rec, n, i, p, j),
    };
    assert(serves(x.world, stages, x.names[k], u)) by {
        reveal(names_serve);
        reveal(older_serve);
    }
    lemma_stage_known(x.world.operator_graph, x.world.step_graph, l, x.names[k]);
    lemma_served(x, stages, p, x.names[k], u);
}

// ---------------------------------------------------------------- The record's clauses
/// Everything that C2 and C3 need of record `st`, whose plan's keys have the forms `n`: the record
/// is the submitted one, and `unit_given` holds for each of its units.
// verus-lint: allow(no-new-open-spec): the premises of the window lemmas, listed
pub(crate) open spec fn units_given(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    n: KeyParts,
) -> bool {
    &&& st.names == rec.sub.names && st.args == rec.sub.args && st.steps == rec.sub.steps && st.plan
        == rec.sub.plan
    &&& record_given(w.step_graph, rec, n)
    &&& forall|u: int|
        0 <= u < st.units.len() ==> #[trigger] unit_given(NamedUnit::of(w, d, st, u), rec, n)
}

/// **C2 of a record**: for every operand of every item, the members of its port are exactly the
/// window of the graph input (`members_exact`).
pub(crate) proof fn lemma_members_exact(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    n: KeyParts,
)
    requires
        units_given(w, d, st, rec, n),
    ensures
        forall|u: int, i: int, bi: int, a: int|
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
                d,
                st.plan,
                u,
            ).body[bi].args.len() ==> #[trigger] members_exact(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
                i,
                bi,
                a,
            ),
{
    assert forall|u: int, i: int, bi: int, a: int|
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() implies #[trigger] members_exact(
        w,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
        i,
        bi,
        a,
    ) by {
        let x = NamedUnit::of(w, d, st, u);
        assert(unit_given(x, rec, n));
        lemma_given(x, rec, n);
        lemma_operand_exact(x, rec, n, (i, bi, a));
    }
}

/// C3 for member `at.3` of port `at.2` at item `at.1` of unit `at.0` of a record.
proof fn lemma_unit_member(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
    at: (int, int, int, int),
)
    requires
        units_given(w, d, st, rec, f.parts),
        w.operator_graph == optimized_graph(d),
        operator_graph_nodes_ok(w.operator_graph) && links_ok(w.operator_graph, l) && steps_follow(
            w.step_graph,
            l,
        ),
        key_forms_ok(d, f),
        st.plan < d.plans.len(),
        st.units.len() <= d.plans[st.plan as int].units.len(),
        names_served(f, w.step_graph, rec.sub),
        older_serve(w.step_graph, f.plans@[st.plan as int].stages@, rec.kind),
        session_edges(rec.step_schema) == key_edges(l) && feeds_served(
            rec.kind,
            l,
            f.plans@[st.plan as int].stages@,
        ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] picks_serve(
                NamedUnit::of(w, d, st, u),
                f.plans@[st.plan as int].stages@,
            ),
        0 <= at.0 < st.units.len(),
        0 <= at.1 < NamedUnit::of(w, d, st, at.0).items(),
        0 <= at.2 < NamedUnit::of(w, d, st, at.0).contract.inputs.len(),
        0 <= at.3 < count_of(NamedUnit::of(w, d, st, at.0), at.2, at.1),
    ensures
        member_of(NamedUnit::of(w, d, st, at.0), at.2, at.1, at.3) matches Some(id) && instantiated(
            w.operator_graph,
            w.step_graph,
            id,
        ),
{
    let x = NamedUnit::of(w, d, st, at.0);
    let stages = f.plans@[st.plan as int].stages@;
    assert(unit_given(x, rec, f.parts));
    lemma_given(x, rec, f.parts);
    assert(picks_serve(x, stages));
    lemma_stages_keep(w, d, st, f, at.0);
    assert(names_serve(w, stages, st.names)) by {
        reveal(names_serve);
    }
    lemma_member_held(x, rec, f.parts, stages, l, (at.1, at.2, at.3));
}

/// **C3 of a record**: every member of every port names an instantiated value, even if only a copy
/// reads the port.
pub(crate) proof fn lemma_members_held(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
)
    requires
        units_given(w, d, st, rec, f.parts),
        w.operator_graph == optimized_graph(d),
        operator_graph_nodes_ok(w.operator_graph) && links_ok(w.operator_graph, l) && steps_follow(
            w.step_graph,
            l,
        ),
        key_forms_ok(d, f),
        st.plan < d.plans.len(),
        st.units.len() <= d.plans[st.plan as int].units.len(),
        names_served(f, w.step_graph, rec.sub),
        older_serve(w.step_graph, f.plans@[st.plan as int].stages@, rec.kind),
        session_edges(rec.step_schema) == key_edges(l) && feeds_served(
            rec.kind,
            l,
            f.plans@[st.plan as int].stages@,
        ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] picks_serve(
                NamedUnit::of(w, d, st, u),
                f.plans@[st.plan as int].stages@,
            ),
    ensures
        forall|u: int, i: int, p: int, j: int|
            #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u).inputs[p],
                i,
            ) ==> match member_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding.inputs[p],
                i,
                j,
            ) {
                Some(id) => instantiated(w.operator_graph, w.step_graph, id),
                None => false,
            },
{
    assert forall|u: int, i: int, p: int, j: int|
        #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) implies match member_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding.inputs[p],
        i,
        j,
    ) {
        Some(id) => instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    } by {
        lemma_unit_member(w, d, st, rec, f, l, (u, i, p, j));
        assert(member_of(NamedUnit::of(w, d, st, u), p, i, j) is Some);
    }
}

/// The stages that the plan verifier found for the record's plan have the nodes of each unit
/// (`key_forms_ok`).
pub(super) proof fn lemma_stages_keep(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    f: KeyForms,
    u: int,
)
    requires
        w.operator_graph == optimized_graph(d),
        key_forms_ok(d, f),
        st.plan < d.plans.len(),
        0 <= u < d.plans[st.plan as int].units.len(),
    ensures
        stages_keep(NamedUnit::of(w, d, st, u), f.plans@[st.plan as int].stages@),
{
    reveal(key_forms_ok);
    let stages = f.plans@[st.plan as int].stages@;
    let b = plan_unit(d, st.plan, u).binding;
    assert forall|s: nat, y: Use|
        s < stages.len() && #[trigger] stages[s as int].at(y) implies unit_in_stage(
        w.operator_graph.stages[StageId(s)],
        contract_of(d, st.plan, u),
        b,
        y,
    ) by {
        assert(plan_in_stage(d, st.plan, s, y));
        reveal(plan_in_stage);
    }
}

} // verus!
mod value_ports_proof;
