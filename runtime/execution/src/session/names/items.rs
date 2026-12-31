//! What `invocation_names_ok` asks of the items of one unit, for a record that is named as the
//! session submitted it (`named_as`): every item names a step, which is one that the record runs if
//! the unit computes something, and two items name two steps.
//!
//! This follows from the form of the item key, which the record's kind allows (`items_fit`, checked
//! when the plan is opened), from the record's counts (`rows_counted`) and, for picked batch
//! tokens, from the words of the staged pick table (`picks_apart`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use coral_spec::execution::plan_verifier::ArgFrame;
use coral_spec::execution::kernel_contract::{Binding, KernelContract};
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{
    last_step_names, lemma_last_step_names, OneRequestInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::{param_is, rows_counted};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::lemma_outputs_in_tokens;
#[cfg(verus_keep_ghost)]
use super::plan_takes::{count_known, items_fit, names_nothing, ranges_fit};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{lemma_old_key, old_key};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{
    from_number, lemma_range_live, lemma_range_key, per_gpu_counts_hold, most_shard_tokens,
    lemma_range_count, range_items, range_key, ranges_live,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::InvocationKind;

verus! {

/// One unit of a record: its contract and binding, the memory at its entry and the record's
/// arguments.
pub ghost struct ItemsAt {
    /// The unit's contract.
    pub contract: KernelContract,
    /// The unit's binding.
    pub binding: Binding,
    /// The memory at the unit's entry.
    pub memory: Mem,
    /// The record's arguments.
    pub args: Args,
    /// The plan's frame.
    pub frame: ArgFrame,
}

/// The kind of plan that a record of one request runs: one that runs a step, or one that only takes
/// the input.
// verus-lint: allow(no-new-open-spec): a choice of two, a row of the table below
pub open spec fn last_kind(last_step: OneRequestInvocation) -> InvocationKind {
    if last_step.last is Some {
        InvocationKind::RunsStep
    } else {
        InvocationKind::TakesInput
    }
}

/// The kind of plan that a record of this kind runs (`plan_takes`).
// verus-lint: allow(no-new-open-spec): a table of the kinds
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn record_kind(kind: SubmittedAs) -> InvocationKind {
    match kind {
        SubmittedAs::Load => InvocationKind::Load,
        SubmittedAs::Update => InvocationKind::Update,
        SubmittedAs::Proposes => InvocationKind::Proposes,
        SubmittedAs::Copies(_) => InvocationKind::Copies,
        SubmittedAs::Values(_) => InvocationKind::TakesValue,
        SubmittedAs::Tokens(_) => InvocationKind::Tokens,
        SubmittedAs::OneRequest { last_step, .. } => last_kind(last_step),
    }
}

/// The record's argument for the number of batch tokens is within the range that the plan's frame
/// gives (`args_ok`).
// verus-lint: allow(no-new-open-spec): one clause of `args_ok`
pub open spec fn rows_in_range(n: KeyParts, u: ItemsAt) -> bool {
    let p = ParamId(n.token_count_param as nat);
    u.frame.params.contains_key(p) ==> u.args.ints.contains_key(p) && u.args.ints[p]
        <= u.frame.params[p].hi
}

/// The record's parameters count each GPU's own rows as the plan's keys do. Giver:
/// `ParamNames::new`, with the plan's own bound, at open.
// verus-lint: allow(no-new-open-spec): two comparisons, which the join shows from the opened plan
pub open spec fn per_gpu_counts_agree(ns: ParamNames, n: KeyParts, f: ArgFrame) -> bool {
    ns.per_gpu_counts == n.per_gpu_counts && ns.each == most_shard_tokens(f, n.per_gpu_counts)
}

/// The unit's item keys fit the record's kind: the unit names nothing, or its items have a form
/// that the kind allows (the item half of `unit_takes`).
// verus-lint: allow(no-new-open-spec): a choice between a unit without names and one opaque fact
pub open spec fn unit_items_fit(n: KeyParts, u: ItemsAt, kind: SubmittedAs) -> bool {
    names_nothing(u.contract) || items_fit(u.frame, n, u.contract, u.binding, record_kind(kind))
        && ranges_fit(u.frame, n, u.contract, u.binding, record_kind(kind))
}

/// The step that item `i` of the unit names (`item_step`). Opaque, so that a proof about counts
/// alone does not unfold it.
#[verifier::opaque]
pub closed spec fn item_of(u: ItemsAt, names: Names, i: int) -> Option<StepId> {
    item_step(u.memory, u.args, names, u.binding, i)
}

/// **The items of one unit are named right**: every item of a unit that computes or reads names a
/// step, which is one that the record runs if the unit computes (has a body), and two items name
/// two steps.
#[verifier::opaque]
pub closed spec fn items_ok(u: ItemsAt, names: Names, steps: Seq<StepId>) -> bool {
    &&& forall|i: int|
        0 <= i < item_count(u.memory, u.args, u.contract) && (u.contract.body.len() > 0
            || u.contract.inputs.len() > 0) ==> (#[trigger] item_of(u, names, i)) is Some
    &&& forall|i: int|
        0 <= i < item_count(u.memory, u.args, u.contract) && u.contract.body.len() > 0
            ==> steps.contains((#[trigger] item_of(u, names, i))->Some_0)
    &&& forall|i1: int, i2: int|
        0 <= i1 < item_count(u.memory, u.args, u.contract) && 0 <= i2 < item_count(
            u.memory,
            u.args,
            u.contract,
        ) && i1 != i2 ==> #[trigger] item_of(u, names, i1) != #[trigger] item_of(u, names, i2)
}

/// **What `items_ok` says, in the core's terms** (`item_step`), for modules outside this file.
pub proof fn lemma_items_named(u: ItemsAt, names: Names, steps: Seq<StepId>)
    requires
        items_ok(u, names, steps),
    ensures
        forall|i: int|
            0 <= i < item_count(u.memory, u.args, u.contract) && (u.contract.body.len() > 0
                || u.contract.inputs.len() > 0) ==> (#[trigger] item_step(
                u.memory,
                u.args,
                names,
                u.binding,
                i,
            )) is Some,
        forall|i: int|
            0 <= i < item_count(u.memory, u.args, u.contract) && u.contract.body.len() > 0
                ==> steps.contains(
                (#[trigger] item_step(u.memory, u.args, names, u.binding, i))->Some_0,
            ),
        forall|i1: int, i2: int|
            0 <= i1 < item_count(u.memory, u.args, u.contract) && 0 <= i2 < item_count(
                u.memory,
                u.args,
                u.contract,
            ) && i1 != i2 ==> #[trigger] item_step(u.memory, u.args, names, u.binding, i1)
                != #[trigger] item_step(u.memory, u.args, names, u.binding, i2),
{
    reveal(items_ok);
    reveal(item_of);
    assert forall|i: int|
        0 <= i < item_count(u.memory, u.args, u.contract) && (u.contract.body.len() > 0
            || u.contract.inputs.len() > 0) implies (#[trigger] item_step(
        u.memory,
        u.args,
        names,
        u.binding,
        i,
    )) is Some by {
        assert(item_of(u, names, i) is Some);
    }
    assert forall|i: int|
        0 <= i < item_count(u.memory, u.args, u.contract) && u.contract.body.len()
            > 0 implies steps.contains(
        (#[trigger] item_step(u.memory, u.args, names, u.binding, i))->Some_0,
    ) by {
        assert(steps.contains(item_of(u, names, i)->Some_0));
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < item_count(u.memory, u.args, u.contract) && 0 <= i2 < item_count(
            u.memory,
            u.args,
            u.contract,
        ) && i1 != i2 implies #[trigger] item_step(u.memory, u.args, names, u.binding, i1)
        != #[trigger] item_step(u.memory, u.args, names, u.binding, i2) by {
        assert(item_of(u, names, i1) != item_of(u, names, i2));
    }
}

/// The step of item 0, if its key evaluates to `key`, a key of `names`.
proof fn lemma_item_zero(u: ItemsAt, names: Names, key: ItemKey)
    requires
        eval_affine(u.memory, u.args, seq![0int], u.binding.item_group) == Some(key.group),
        eval_affine(u.memory, u.args, seq![0int], u.binding.item_index) == Some(key.index),
        names.contains_key(key),
    ensures
        item_of(u, names, 0) == Some(names[key]),
{
    reveal(item_of);
}

/// `items_ok` for a unit of at most one item, if item 0 has a step, and one that the record runs if
/// the unit computes.
proof fn lemma_one_named(u: ItemsAt, names: Names, steps: Seq<StepId>)
    requires
        item_count(u.memory, u.args, u.contract) <= 1,
        item_count(u.memory, u.args, u.contract) == 1 ==> item_of(u, names, 0) is Some,
        item_count(u.memory, u.args, u.contract) == 1 && u.contract.body.len() > 0
            ==> steps.contains(item_of(u, names, 0)->Some_0),
    ensures
        items_ok(u, names, steps),
{
    reveal(items_ok);
}

/// `items_ok` for a unit of at most one item, which computes nothing and has the key `key` of
/// `names`.
proof fn lemma_one_item(u: ItemsAt, names: Names, steps: Seq<StepId>, key: ItemKey)
    requires
        item_count(u.memory, u.args, u.contract) <= 1,
        u.contract.body.len() == 0,
        eval_affine(u.memory, u.args, seq![0int], u.binding.item_group) == Some(key.group),
        eval_affine(u.memory, u.args, seq![0int], u.binding.item_index) == Some(key.index),
        names.contains_key(key),
    ensures
        items_ok(u, names, steps),
{
    lemma_item_zero(u, names, key);
    lemma_one_named(u, names, steps);
}

/// `items_ok` for a unit without items, or with one that computes and reads nothing.
proof fn lemma_few_items(u: ItemsAt, names: Names, steps: Seq<StepId>)
    requires
        item_count(u.memory, u.args, u.contract) == 0 || item_count(u.memory, u.args, u.contract)
            <= 1 && u.contract.body.len() == 0 && u.contract.inputs.len() == 0,
    ensures
        items_ok(u, names, steps),
{
    reveal(items_ok);
}

/// A term without a variable or a word evaluates to its constant.
pub(super) proof fn lemma_const(m: Mem, args: Args, pt: Point, a: Affine, c: int)
    requires
        is_const(a, c),
    ensures
        eval_affine(m, args, pt, a) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// A term that is one variable evaluates to that variable's value.
pub(super) proof fn lemma_var(m: Mem, args: Args, pt: Point, a: Affine, x: Var)
    requires
        is_var(a, x),
    ensures
        eval_affine(m, args, pt, a) == var_val(args, pt, x),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The unit's item count, if its term is one parameter whose argument is `c`.
pub(super) proof fn lemma_count_param(u: ItemsAt, p: u64, c: int)
    requires
        is_var(u.contract.items, Var::Param(ParamId(p as nat))),
        param_is(u.args.ints, p, c),
    ensures
        item_count(u.memory, u.args, u.contract) == c || item_count(u.memory, u.args, u.contract)
            == 0,
        u.args.ints.contains_key(ParamId(p as nat)) ==> item_count(u.memory, u.args, u.contract)
            == c && eval_affine(u.memory, u.args, Seq::empty(), u.contract.items) == Some(c),
{
    lemma_var(u.memory, u.args, Seq::empty(), u.contract.items, Var::Param(ParamId(p as nat)));
}

/// The unit's item count, if its term is a constant.
proof fn lemma_count_const(u: ItemsAt, c: int)
    requires
        is_const(u.contract.items, c),
    ensures
        item_count(u.memory, u.args, u.contract) == c && eval_affine(
            u.memory,
            u.args,
            Seq::empty(),
            u.contract.items,
        ) == Some(c),
{
    lemma_const(u.memory, u.args, Seq::empty(), u.contract.items, c);
}

/// The key of item `i`, if the group is a constant and the index is the item itself.
pub(super) proof fn lemma_key_item(u: ItemsAt, g: int, i: int)
    requires
        is_const(u.binding.item_group, g),
        is_var(u.binding.item_index, Var::Dim(DimId(0))),
    ensures
        eval_affine(u.memory, u.args, seq![i], u.binding.item_group) == Some(g),
        eval_affine(u.memory, u.args, seq![i], u.binding.item_index) == Some(i),
{
    lemma_const(u.memory, u.args, seq![i], u.binding.item_group, g);
    lemma_var(u.memory, u.args, seq![i], u.binding.item_index, Var::Dim(DimId(0)));
}

/// A term that is a number and one variable is their sum.
pub(super) proof fn lemma_from(m: Mem, args: Args, pt: Point, a: Affine, x: Var)
    requires
        from_number(a, x),
    ensures
        var_val(args, pt, x) matches Some(v) ==> eval_affine(m, args, pt, a) == Some(
            a.linear.constant + v,
        ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The key of item `i` of a unit whose items are rows from a number on.
pub(super) proof fn lemma_range_item(u: ItemsAt, i: int)
    requires
        range_key(u.binding.item_group, u.binding.item_index, 0),
    ensures
        eval_affine(u.memory, u.args, seq![i], u.binding.item_group) == Some(-2int),
        eval_affine(u.memory, u.args, seq![i], u.binding.item_index) == Some(
            u.binding.item_index.linear.constant + i,
        ),
{
    lemma_const(u.memory, u.args, seq![i], u.binding.item_group, -2);
    lemma_from(u.memory, u.args, seq![i], u.binding.item_index, Var::Dim(DimId(0)));
}

/// The items of a unit with rows of its own are rows of the record, of `tokens` batch tokens: their
/// count has a value, and the last of them is below `tokens`.
// verus-lint: allow(no-new-open-spec): what the lemmas of the items take of a range
pub(super) open spec fn ranges_in_record(n: KeyParts, u: ItemsAt, tokens: int) -> bool {
    range_items(n, u.contract, u.binding) ==> {
        let c = item_count(u.memory, u.args, u.contract);
        eval_affine(u.memory, u.args, Seq::empty(), u.contract.items) == Some(c) && 0 <= c && (c
            >= 1 ==> u.binding.item_index.linear.constant + c <= tokens)
    }
}

/// So it is, where the plan's ranges are live, the record's parameters are in the plan's ranges,
/// and each GPU's own count is set.
pub(super) proof fn lemma_ranges_in_record(n: KeyParts, u: ItemsAt, tokens: int)
    requires
        ranges_live(u.frame, n, u.contract, u.binding),
        in_frame(u.frame, u.args.ints),
        param_is(u.args.ints, n.token_count_param, tokens),
        per_gpu_counts_hold(
            n.per_gpu_counts,
            most_shard_tokens(u.frame, n.per_gpu_counts),
            u.args.ints,
            tokens,
        ),
    ensures
        ranges_in_record(n, u, tokens),
{
    if range_items(n, u.contract, u.binding) {
        reveal(ranges_live);
        reveal(in_frame);
        let b = u.binding.item_index.linear.constant;
        lemma_range_live(u.frame, n, b, u.contract.items, u.args.ints, tokens);
        if is_const(u.contract.items, u.contract.items.linear.constant) {
            lemma_const(
                u.memory,
                u.args,
                Seq::empty(),
                u.contract.items,
                u.contract.items.linear.constant,
            );
        }
        if !(is_const(u.contract.items, u.contract.items.linear.constant)
            && u.contract.items.linear.constant >= 0 && b + u.contract.items.linear.constant
            <= tokens) {
            let p = choose|p: ParamId| #[trigger]
                is_var(u.contract.items, Var::Param(p)) && u.args.ints.contains_key(p) && 0
                    <= u.args.ints[p] && (u.args.ints[p] >= 1 ==> b + u.args.ints[p] <= tokens);
            lemma_var(u.memory, u.args, Seq::empty(), u.contract.items, Var::Param(p));
        }
    }
}

/// Items that are rows from a number on, all of them rows of the record.
proof fn lemma_range_items(n: KeyParts, u: ItemsAt, b: Seq<BatchedRequest>)
    requires
        range_items(n, u.contract, u.binding),
        ranges_in_record(n, u, batch_steps(b, b.len() as int).len() as int),
        batch_steps(b, b.len() as int).no_duplicates(),
    ensures
        items_ok(u, frame_names(b, StepId(0)), batch_steps(b, b.len() as int)),
{
    reveal(items_ok);
    reveal(item_of);
    let steps = batch_steps(b, b.len() as int);
    let names = frame_names(b, StepId(0));
    let (from, c) = (
        u.binding.item_index.linear.constant,
        item_count(u.memory, u.args, u.contract),
    );
    assert forall|i: int| 0 <= i < c implies #[trigger] item_of(u, names, i) == Some(
        steps[from + i],
    ) by {
        lemma_range_item(u, i);
        lemma_token_names(b, StepId(0), from + i);
    }
    assert forall|i: int| 0 <= i < c && u.contract.body.len() > 0 implies steps.contains(
        (#[trigger] item_of(u, names, i))->Some_0,
    ) by {
        assert(steps[from + i] == item_of(u, names, i)->Some_0);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < c && 0 <= i2 < c && i1 != i2 implies #[trigger] item_of(u, names, i1)
        != #[trigger] item_of(u, names, i2) by {
        assert(steps[from + i1] != steps[from + i2]);
    }
}

/// The picked batch tokens of a unit whose items are picks: for each of the `picks` items the index
/// is a batch token below `tokens`, and no two items pick the same one (the words of the pick
/// table, `lemma_picks_differ`).
// verus-lint: allow(no-new-open-spec): a premise that the join shows from the pick table
pub(crate) open spec fn picks_apart(u: ItemsAt, picks: int, tokens: int) -> bool {
    &&& forall|i: int|
        0 <= i < picks ==> (#[trigger] eval_affine(
            u.memory,
            u.args,
            seq![i],
            u.binding.item_index,
        ) matches Some(t) && 0 <= t < tokens)
    &&& forall|i1: int, i2: int|
        0 <= i1 < picks && 0 <= i2 < picks && i1 != i2 ==> #[trigger] eval_affine(
            u.memory,
            u.args,
            seq![i1],
            u.binding.item_index,
        ) != #[trigger] eval_affine(u.memory, u.args, seq![i2], u.binding.item_index)
}

/// `picks_apart` in a record of tokens, for a unit whose items are picks. Nothing is asked of other
/// records.
// verus-lint: allow(no-new-open-spec): a premise that the join shows from the pick table
pub(crate) open spec fn picks_held(n: KeyParts, u: ItemsAt, kind: SubmittedAs) -> bool {
    match kind {
        SubmittedAs::Tokens(bt) => is_const(u.binding.item_group, -2) && is_var(
            u.contract.items,
            Var::Param(ParamId(n.picks as nat)),
        ) ==> picks_apart(
            u,
            output_count_before(bt, bt.requests@.len() as int),
            batch_steps(bt.den(), bt.den().len() as int).len() as int,
        ),
        _ => true,
    }
}

/// **A unit whose items are old positions of a batched request** (`old_key`), in a record of
/// tokens: each item names a position of the first batched request. The record's parameters give
/// them.
#[verifier::opaque]
pub open spec fn olds_counted(u: ItemsAt, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> old_key(u.binding.item_group, u.binding.item_index)
        ==> {
        &&& bt.den().len() > 0
        &&& forall|i: int| #[trigger]
            eval_affine(u.memory, u.args, seq![i], u.binding.item_group) == Some(0int)
        &&& forall|i: int|
            0 <= i < item_count(u.memory, u.args, u.contract) ==> (#[trigger] eval_affine(
                u.memory,
                u.args,
                seq![i],
                u.binding.item_index,
            ) matches Some(x) && 0 <= x < bt.den()[0].chain.len())
    }
}

/// No batched request of the record has a step twice in its chain.
#[verifier::opaque]
pub(crate) open spec fn chains_once(kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> forall|s: int|
        0 <= s < bt.den().len() ==> (#[trigger] bt.den()[s]).chain.no_duplicates()
}

/// The index of item `i` of such a unit is that of item 0 plus `i`.
proof fn lemma_old_index(m: Mem, args: Args, g: Affine, x: Affine, i: int)
    requires
        old_key(g, x),
    ensures
        eval_affine(m, args, seq![i], x) matches Some(v) ==> eval_affine(m, args, seq![0int], x)
            == Some(v - i),
{
    reveal(old_key);
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// Item `i` of such a unit is the step at its position of batched request 0.
proof fn lemma_old_item(u: ItemsAt, bt: Batch, i: int) -> (at: int)
    requires
        old_key(u.binding.item_group, u.binding.item_index) && olds_counted(
            u,
            SubmittedAs::Tokens(bt),
        ) && bt.wf(),
        0 <= i < item_count(u.memory, u.args, u.contract),
    ensures
        eval_affine(u.memory, u.args, seq![i], u.binding.item_index) == Some(at) && bt.den().len()
            > 0 && 0 <= at < bt.den()[0].chain.len(),
        item_of(u, frame_names(bt.den(), StepId(0)), i) == Some(bt.den()[0].chain[at]),
{
    let b = bt.den();
    let at = eval_affine(u.memory, u.args, seq![i], u.binding.item_index)->0;
    assert(b.len() > 0 && eval_affine(u.memory, u.args, seq![i], u.binding.item_group) == Some(0int)
        && eval_affine(u.memory, u.args, seq![i], u.binding.item_index) == Some(at) && 0 <= at
        < b[0].chain.len()) by {
        reveal(olds_counted);
    }
    assert(b[0].wf()) by {
        bt.lemma_batch();
    }
    lemma_position_names_step(b, StepId(0), 0, at);
    reveal(item_of);
    at
}

/// The positions of two items lie as far apart as the items.
proof fn lemma_old_apart(u: ItemsAt, i1: int, i2: int, a1: int, a2: int)
    requires
        old_key(u.binding.item_group, u.binding.item_index) && i1 != i2,
        eval_affine(u.memory, u.args, seq![i1], u.binding.item_index) == Some(a1) && eval_affine(
            u.memory,
            u.args,
            seq![i2],
            u.binding.item_index,
        ) == Some(a2),
    ensures
        a1 != a2,
{
    lemma_old_index(u.memory, u.args, u.binding.item_group, u.binding.item_index, i1);
    lemma_old_index(u.memory, u.args, u.binding.item_group, u.binding.item_index, i2);
}

/// Two places of a chain that has no step twice hold two steps.
proof fn lemma_two_places(chain: Seq<StepId>, a1: int, a2: int)
    requires
        chain.no_duplicates() && 0 <= a1 < chain.len() && 0 <= a2 < chain.len() && a1 != a2,
    ensures
        Some(chain[a1]) != Some(chain[a2]),
{
}

/// The first batched request has no step twice.
proof fn lemma_first_once(bt: Batch)
    requires
        chains_once(SubmittedAs::Tokens(bt)) && bt.den().len() > 0,
    ensures
        bt.den()[0].chain.no_duplicates(),
{
    reveal(chains_once);
}

/// Two of its items are two steps: their positions differ, and the request has no step twice.
proof fn lemma_old_two(u: ItemsAt, bt: Batch, i1: int, i2: int)
    requires
        old_key(u.binding.item_group, u.binding.item_index) && olds_counted(
            u,
            SubmittedAs::Tokens(bt),
        ) && chains_once(SubmittedAs::Tokens(bt)) && bt.wf(),
        0 <= i1 < item_count(u.memory, u.args, u.contract) && 0 <= i2 < item_count(
            u.memory,
            u.args,
            u.contract,
        ) && i1 != i2,
    ensures
        item_of(u, frame_names(bt.den(), StepId(0)), i1) != item_of(
            u,
            frame_names(bt.den(), StepId(0)),
            i2,
        ),
{
    let (a1, a2) = (lemma_old_item(u, bt, i1), lemma_old_item(u, bt, i2));
    lemma_old_apart(u, i1, i2, a1, a2);
    lemma_first_once(bt);
    lemma_two_places(bt.den()[0].chain, a1, a2);
}

/// `items_ok` for items that are old positions of the first batched request.
proof fn lemma_old_items(u: ItemsAt, bt: Batch)
    requires
        old_key(u.binding.item_group, u.binding.item_index) && u.contract.body.len() == 0
            && olds_counted(u, SubmittedAs::Tokens(bt)) && chains_once(SubmittedAs::Tokens(bt))
            && bt.wf(),
    ensures
        items_ok(u, frame_names(bt.den(), StepId(0)), batch_steps(bt.den(), bt.den().len() as int)),
{
    let (names, n) = (frame_names(bt.den(), StepId(0)), item_count(u.memory, u.args, u.contract));
    assert forall|i: int| 0 <= i < n implies (#[trigger] item_of(u, names, i)) is Some by {
        lemma_old_item(u, bt, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < n && 0 <= i2 < n && i1 != i2 implies #[trigger] item_of(u, names, i1)
        != #[trigger] item_of(u, names, i2) by {
        lemma_old_two(u, bt, i1, i2);
    }
    reveal(items_ok);
}

/// `items_ok` for items that are the batch tokens, one by one.
pub(super) proof fn lemma_batch_token_items(n: KeyParts, u: ItemsAt, b: Seq<BatchedRequest>)
    requires
        batch_token_key(u.binding.item_group, u.binding.item_index),
        is_var(u.contract.items, Var::Param(ParamId(n.token_count_param as nat))),
        param_is(u.args.ints, n.token_count_param, batch_steps(b, b.len() as int).len() as int),
        batch_steps(b, b.len() as int).no_duplicates(),
    ensures
        items_ok(u, frame_names(b, StepId(0)), batch_steps(b, b.len() as int)),
{
    reveal(items_ok);
    reveal(item_of);
    let steps = batch_steps(b, b.len() as int);
    let names = frame_names(b, StepId(0));
    lemma_count_param(u, n.token_count_param, steps.len() as int);
    assert forall|i: int| 0 <= i < steps.len() implies #[trigger] item_of(u, names, i) == Some(
        steps[i],
    ) by {
        lemma_key_item(u, -2, i);
        lemma_token_names(b, StepId(0), i);
    }
    assert forall|i: int| 0 <= i < steps.len() && u.contract.body.len() > 0 implies steps.contains(
        (#[trigger] item_of(u, names, i))->Some_0,
    ) by {
        assert(steps[i] == item_of(u, names, i)->Some_0);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < steps.len() && 0 <= i2 < steps.len() && i1 != i2 implies #[trigger] item_of(
        u,
        names,
        i1,
    ) != #[trigger] item_of(u, names, i2) by {
        assert(steps[i1] != steps[i2]);
    }
}

/// `items_ok` for items that are picked batch tokens.
proof fn lemma_picked_items(n: KeyParts, u: ItemsAt, b: Seq<BatchedRequest>, picks: int)
    requires
        is_const(u.binding.item_group, -2),
        is_var(u.contract.items, Var::Param(ParamId(n.picks as nat))),
        param_is(u.args.ints, n.picks, picks),
        picks_apart(u, picks, batch_steps(b, b.len() as int).len() as int),
        batch_steps(b, b.len() as int).no_duplicates(),
    ensures
        items_ok(u, frame_names(b, StepId(0)), batch_steps(b, b.len() as int)),
{
    reveal(items_ok);
    reveal(item_of);
    let steps = batch_steps(b, b.len() as int);
    let names = frame_names(b, StepId(0));
    lemma_count_param(u, n.picks, picks);
    assert forall|i: int| 0 <= i < picks implies {
        let t = eval_affine(u.memory, u.args, seq![i], u.binding.item_index)->Some_0;
        &&& eval_affine(u.memory, u.args, seq![i], u.binding.item_index) == Some(t) && 0 <= t
            < steps.len()
        &&& #[trigger] item_of(u, names, i) == Some(steps[t])
    } by {
        let t = eval_affine(u.memory, u.args, seq![i], u.binding.item_index)->Some_0;
        assert(eval_affine(u.memory, u.args, seq![i], u.binding.item_index) matches Some(t) && 0
            <= t < steps.len());
        lemma_const(u.memory, u.args, seq![i], u.binding.item_group, -2);
        lemma_token_names(b, StepId(0), t);
    }
    assert forall|i: int| 0 <= i < picks && u.contract.body.len() > 0 implies steps.contains(
        (#[trigger] item_of(u, names, i))->Some_0,
    ) by {
        let t = eval_affine(u.memory, u.args, seq![i], u.binding.item_index)->Some_0;
        assert(steps[t] == item_of(u, names, i)->Some_0);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < picks && 0 <= i2 < picks && i1 != i2 implies #[trigger] item_of(u, names, i1)
        != #[trigger] item_of(u, names, i2) by {
        let t1 = eval_affine(u.memory, u.args, seq![i1], u.binding.item_index)->Some_0;
        let t2 = eval_affine(u.memory, u.args, seq![i2], u.binding.item_index)->Some_0;
        assert(eval_affine(u.memory, u.args, seq![i1], u.binding.item_index) != eval_affine(
            u.memory,
            u.args,
            seq![i2],
            u.binding.item_index,
        ));
        assert(steps[t1] != steps[t2]);
    }
}

/// `items_ok` for the load record: its one item is the load step.
proof fn lemma_load_items(u: ItemsAt)
    requires
        load_key(u.binding.item_group, u.binding.item_index),
        is_const(u.contract.items, 1),
    ensures
        items_ok(u, load_names(), seq![StepId(0)]),
{
    lemma_count_const(u, 1);
    lemma_const(u.memory, u.args, seq![0int], u.binding.item_group, -1);
    lemma_const(u.memory, u.args, seq![0int], u.binding.item_index, 0);
    let k = ItemKey { group: -1, index: 0 };
    assert(load_names().contains_key(k) && load_names()[k] == StepId(0));
    lemma_item_zero(u, load_names(), k);
    assert(seq![StepId(0)][0] == StepId(0));
    lemma_one_named(u, load_names(), seq![StepId(0)]);
}

/// `items_ok` for a unit that names nothing: it has at most one item, and none that computes or
/// reads.
proof fn lemma_nothing_items(u: ItemsAt, names: Names, steps: Seq<StepId>)
    requires
        names_nothing(u.contract),
    ensures
        items_ok(u, names, steps),
{
    if is_const(u.contract.items, 0) {
        lemma_count_const(u, 0);
        reveal(items_ok);
    } else {
        lemma_count_const(u, 1);
        lemma_few_items(u, names, steps);
    }
}

/// If the arguments have parameter `p`, it is at most `x`.
// verus-lint: allow(no-new-open-spec): one entry of a map
pub open spec fn param_le(ints: IMap<ParamId, int>, p: u64, x: int) -> bool {
    ints.contains_key(ParamId(p as nat)) ==> ints[ParamId(p as nat)] <= x
}

/// `items_ok` for a unit of a record of one request whose items are positions of the input: it has
/// at most one item, and position 0 is a key.
proof fn lemma_last_positions(n: KeyParts, u: ItemsAt, r: OneRequestInvocation)
    requires
        is_const(u.binding.item_group, 0),
        u.contract.body.len() == 0,
        is_const(u.binding.item_index, 0) && (is_const(u.contract.items, 0) || is_const(
            u.contract.items,
            1,
        )) || is_var(u.binding.item_index, Var::Dim(DimId(0))) && is_var(
            u.contract.items,
            Var::Param(ParamId(n.token_count_param as nat)),
        ),
        is_var(u.contract.items, Var::Param(ParamId(n.token_count_param as nat))) ==> param_le(
            u.args.ints,
            n.token_count_param,
            1,
        ),
        r.input.len() > 0,
    ensures
        items_ok(u, last_step_names(r, StepId(0)), r.steps()),
{
    lemma_last_step_names(r, StepId(0));
    let key = ItemKey { group: 0, index: 0 };
    assert(last_step_names(r, StepId(0))[key] == r.input[0]);
    if is_const(u.binding.item_index, 0) {
        if is_const(u.contract.items, 0) {
            lemma_count_const(u, 0);
        } else {
            lemma_count_const(u, 1);
        }
        lemma_const(u.memory, u.args, seq![0int], u.binding.item_group, 0);
        lemma_const(u.memory, u.args, seq![0int], u.binding.item_index, 0);
    } else {
        lemma_var(
            u.memory,
            u.args,
            Seq::empty(),
            u.contract.items,
            Var::Param(ParamId(n.token_count_param as nat)),
        );
        lemma_key_item(u, 0, 0);
    }
    lemma_one_item(u, last_step_names(r, StepId(0)), r.steps(), key);
}

/// `items_ok` for a unit of a record of one request that names the record's one step.
proof fn lemma_last_step_item(n: KeyParts, u: ItemsAt, r: OneRequestInvocation)
    requires
        batch_token_key(u.binding.item_group, u.binding.item_index),
        is_var(u.contract.items, Var::Param(ParamId(n.token_count_param as nat))),
        param_is(u.args.ints, n.token_count_param, 1),
        r.last is Some,
    ensures
        items_ok(u, last_step_names(r, StepId(0)), r.steps()),
{
    lemma_last_step_names(r, StepId(0));
    let names = last_step_names(r, StepId(0));
    let key = ItemKey { group: -2, index: 0 };
    lemma_count_param(u, n.token_count_param, 1);
    lemma_key_item(u, -2, 0);
    lemma_item_zero(u, names, key);
    assert(r.steps()[0] == r.last->Some_0);
    assert(r.steps().contains(names[key]));
    lemma_one_named(u, names, r.steps());
}

/// `items_ok` for a unit that names the load step and computes nothing.
proof fn lemma_quiet_load(u: ItemsAt, names: Names, steps: Seq<StepId>)
    requires
        load_key(u.binding.item_group, u.binding.item_index),
        is_const(u.contract.items, 1),
        u.contract.body.len() == 0,
        names.contains_key(ItemKey { group: -1, index: 0 }),
    ensures
        items_ok(u, names, steps),
{
    lemma_count_const(u, 1);
    lemma_const(u.memory, u.args, seq![0int], u.binding.item_group, -1);
    lemma_const(u.memory, u.args, seq![0int], u.binding.item_index, 0);
    lemma_one_item(u, names, steps, ItemKey { group: -1, index: 0 });
}

/// `items_ok` for a record of one request: a unit has at most one item, and one that computes is
/// the record's step.
proof fn lemma_last_items(n: KeyParts, u: ItemsAt, r: OneRequestInvocation, buffer_part: u32)
    requires
        item_key_ok(n, u.contract, u.binding),
        items_fit(
            u.frame,
            n,
            u.contract,
            u.binding,
            record_kind(SubmittedAs::OneRequest { last_step: r, buffer_part }),
        ),
        rows_in_range(n, u),
        r.last is Some ==> param_is(u.args.ints, n.token_count_param, 1),
        r.wf(StepId(0)),
    ensures
        items_ok(u, last_step_names(r, StepId(0)), r.steps()),
{
    lemma_old_key(u.binding.item_group, u.binding.item_index);
    reveal(item_key_ok);
    reveal(items_fit);
    reveal(OneRequestInvocation::wf);
    let (g, x, items) = (u.binding.item_group, u.binding.item_index, u.contract.items);
    if load_key(g, x) {
        lemma_last_step_names(r, StepId(0));
        lemma_quiet_load(u, last_step_names(r, StepId(0)), r.steps());
    } else if is_const(g, 0) {
        lemma_last_positions(n, u, r);
    } else {
        lemma_last_step_item(n, u, r);
    }
}

/// `items_ok` for a record of tokens. The items are the batch tokens one by one, those from an
/// index on, or picked. In a unit that computes nothing they may also be the load step or old
/// positions of the first batched request.
proof fn lemma_token_items(n: KeyParts, u: ItemsAt, bt: Batch)
    requires
        item_key_ok(n, u.contract, u.binding),
        items_fit(u.frame, n, u.contract, u.binding, InvocationKind::Tokens),
        picks_held(n, u, SubmittedAs::Tokens(bt)) && olds_counted(u, SubmittedAs::Tokens(bt))
            && chains_once(SubmittedAs::Tokens(bt)) && bt.wf(),
        param_is(
            u.args.ints,
            n.token_count_param,
            batch_steps(bt.den(), bt.den().len() as int).len() as int,
        ),
        param_is(u.args.ints, n.picks, output_count_before(bt, bt.requests@.len() as int)),
        ranges_in_record(n, u, batch_steps(bt.den(), bt.den().len() as int).len() as int),
        batch_steps(bt.den(), bt.den().len() as int).no_duplicates(),
    ensures
        items_ok(u, frame_names(bt.den(), StepId(0)), batch_steps(bt.den(), bt.den().len() as int)),
{
    lemma_range_count(n, u.contract.items);
    lemma_range_key(u.binding.item_group, u.binding.item_index);
    lemma_old_key(u.binding.item_group, u.binding.item_index);
    reveal(item_key_ok);
    reveal(items_fit);
    let (g, x, items) = (u.binding.item_group, u.binding.item_index, u.contract.items);
    if load_key(g, x) {
        lemma_load_name(bt.den(), StepId(0));
        lemma_quiet_load(
            u,
            frame_names(bt.den(), StepId(0)),
            batch_steps(bt.den(), bt.den().len() as int),
        );
    } else if old_key(g, x) {
        lemma_old_items(u, bt);
    } else if batch_token_key(g, x) && is_var(
        items,
        Var::Param(ParamId(n.token_count_param as nat)),
    ) {
        lemma_batch_token_items(n, u, bt.den());
    } else if range_items(n, u.contract, u.binding) {
        lemma_range_items(n, u, bt.den());
    } else {
        lemma_picked_items(n, u, bt.den(), output_count_before(bt, bt.requests@.len() as int));
    }
}

/// If `names` differs from the names of the batched requests only by kept outputs and kept values,
/// it names the same steps for a unit's items, since no item has such a key.
proof fn lemma_items_kept(
    n: KeyParts,
    u: ItemsAt,
    names: Names,
    b: Seq<BatchedRequest>,
    steps: Seq<StepId>,
)
    requires
        item_key_ok(n, u.contract, u.binding),
        rows_named(names, b),
        items_ok(u, frame_names(b, StepId(0)), steps),
        old_key(u.binding.item_group, u.binding.item_index) ==> forall|i: int| #[trigger]
            eval_affine(u.memory, u.args, seq![i], u.binding.item_group) == Some(0int),
    ensures
        items_ok(u, names, steps),
{
    lemma_old_key(u.binding.item_group, u.binding.item_index);
    let rows = frame_names(b, StepId(0));
    assert forall|i: int| #[trigger] item_of(u, names, i) == item_of(u, rows, i) by {
        reveal(item_of);
        reveal(item_key_ok);
        let g = u.binding.item_group;
        let c = if is_const(g, -2) {
            -2int
        } else if is_const(g, -1) {
            -1
        } else {
            0
        };
        if old_key(g, u.binding.item_index) {
            assert(eval_affine(u.memory, u.args, seq![i], g) == Some(c));
        } else {
            lemma_const(u.memory, u.args, seq![i], g, c);
        }
        if let Some(x) = eval_affine(u.memory, u.args, seq![i], u.binding.item_index) {
            lemma_rows_named(names, b, ItemKey { group: c, index: x });
        }
    }
    reveal(items_ok);
}

/// **The items of one unit are named right in a record that is named as submitted**: from the form
/// of the unit's key (`item_key_ok`), the forms that its kind allows (`unit_items_fit`, from
/// `plan_takes`), its counts and, for picks, the words of the pick table.
pub(crate) proof fn lemma_items_ok(
    n: KeyParts,
    ns: ParamNames,
    u: ItemsAt,
    sub: SubmittedInvocation,
    kind: SubmittedAs,
    q: int,
    prev: Seq<StepId>,
)
    requires
        item_key_ok(n, u.contract, u.binding),
        unit_items_fit(n, u, kind),
        rows_in_range(n, u),
        named_as(sub, q, kind, prev),
        counted(ns, u.args.ints, kind),
        ns.steps == n.token_count_param && ns.picks == n.picks,
        in_frame(u.frame, u.args.ints) && per_gpu_counts_agree(ns, n, u.frame),
        picks_held(n, u, kind) && olds_counted(u, kind) && chains_once(kind),
    ensures
        items_ok(u, sub.names, sub.steps),
{
    reveal(rows_counted);
    if names_nothing(u.contract) {
        lemma_nothing_items(u, sub.names, sub.steps);
    } else {
        match kind {
            SubmittedAs::Load => {
                reveal(item_key_ok);
                reveal(items_fit);
                lemma_old_key(u.binding.item_group, u.binding.item_index);
                lemma_load_items(u);
            },
            SubmittedAs::Update | SubmittedAs::Proposes | SubmittedAs::Copies(_) => {
                reveal(items_fit);
            },
            SubmittedAs::Values(bt) => {
                value_items_proof::lemma_value_items(n, ns, u, sub, bt, q, prev);
            },
            SubmittedAs::Tokens(bt) => {
                bt.lemma_batch();
                let rr = batched_requests_of_kind(kind);
                assert(rr.steps() == batch_steps(bt.den(), bt.den().len() as int));
                lemma_tokens_named(sub, q, bt, prev);
                assert(param_is(u.args.ints, ns.steps, rr.steps().len() as int));
                assert(ranges_live(u.frame, n, u.contract, u.binding)) by {
                    reveal(ranges_fit);
                }
                lemma_ranges_in_record(n, u, rr.steps().len() as int);
                lemma_token_items(n, u, bt);
                reveal(olds_counted);
                lemma_items_kept(n, u, sub.names, bt.den(), sub.steps);
            },
            SubmittedAs::OneRequest { last_step: r, buffer_part } => {
                assert(sub.names == last_step_names(r, StepId(0)) && sub.steps == r.steps());
                assert(r.last is Some ==> param_is(u.args.ints, ns.steps, 1));
                lemma_last_items(n, u, r, buffer_part);
            },
        }
    }
}

/// What a record's steps `steps` and names `names` say of a unit's items, at the memory `u.m`
/// (`unit_items_listed` of the unit). The count has a value, and there are no more items than
/// steps. An item that has a name names one of the steps. Items whose index reads no memory are
/// steps one behind the other, from the one of item 0's index on. An item whose index evaluates to
/// `x` is step `x`, or has no name if there is no such step.
// verus-lint: allow(no-new-open-spec): the core's words of one unit, which `in_session` folds
pub(crate) open spec fn items_listed(u: ItemsAt, names: Names, steps: Seq<StepId>) -> bool {
    eval_affine(u.memory, u.args, Seq::empty(), u.contract.items) matches Some(n) && {
        &&& 0 <= n <= steps.len()
        &&& forall|i: int|
            0 <= i < n ==> {
                &&& #[trigger] item_step(u.memory, u.args, names, u.binding, i) matches Some(s)
                    ==> steps.contains(s)
                &&& u.binding.item_index.words.len() == 0 ==> (eval_affine(
                    u.memory,
                    u.args,
                    seq![0int],
                    u.binding.item_index,
                ) matches Some(x) && 0 <= x + i < steps.len() && item_step(
                    u.memory,
                    u.args,
                    names,
                    u.binding,
                    i,
                ) == Some(steps[x + i]))
                &&& eval_affine(u.memory, u.args, seq![i], u.binding.item_index) matches Some(x)
                    ==> item_step(u.memory, u.args, names, u.binding, i) == (if 0 <= x
                    < steps.len() {
                    Some(steps[x])
                } else {
                    None
                })
            }
    }
}

/// Every parameter of the plan's frame has a value in the record's arguments: a clause of
/// `args_ok`.
// verus-lint: allow(no-new-open-spec): one clause of `args_ok`
pub(crate) open spec fn frame_valued(u: ItemsAt) -> bool {
    forall|p: ParamId| #[trigger] u.frame.params.contains_key(p) ==> u.args.ints.contains_key(p)
}

/// **A unit that computes has only items that its record lists**, at any memory `u.m`. Its count
/// has one of the forms of `item_key_ok`, none of which reads memory: the number of batch tokens,
/// of some of them from an index on, of picks, or a constant. Which batch token a pick names is a
/// word of memory, so this says only what holds for any word: if it is the index of a batch token
/// of the record, the item names that one's step, and otherwise it names nothing.
pub(crate) proof fn lemma_items_listed(
    n: KeyParts,
    ns: ParamNames,
    u: ItemsAt,
    sub: SubmittedInvocation,
    kind: SubmittedAs,
    q: int,
    prev: Seq<StepId>,
)
    requires
        item_key_ok(n, u.contract, u.binding),
        unit_items_fit(n, u, kind),
        rows_in_range(n, u) && frame_valued(u) && in_frame(u.frame, u.args.ints)
            && per_gpu_counts_agree(ns, n, u.frame),
        named_as(sub, q, kind, prev),
        counted(ns, u.args.ints, kind),
        ns.steps == n.token_count_param && ns.picks == n.picks,
        u.contract.body.len() > 0,
    ensures
        items_listed(u, sub.names, sub.steps),
{
    lemma_old_key(u.binding.item_group, u.binding.item_index);
    reveal(rows_counted);
    reveal(item_key_ok);
    if names_nothing(u.contract) {
        lemma_count_const(u, 0);
    } else {
        reveal(items_fit);
        match kind {
            SubmittedAs::Tokens(bt) => {
                assert(ranges_live(u.frame, n, u.contract, u.binding)) by {
                    reveal(ranges_fit);
                }
                lemma_token_items_listed(n, ns, u, sub, bt, q, prev);
            },
            SubmittedAs::Values(bt) => {
                value_items_proof::lemma_value_listed(n, ns, u, sub, bt, q, prev);
            },
            _ => {
                // There is one item and one step, and the item names that step.
                reveal(olds_counted);
                reveal(chains_once);
                lemma_items_ok(n, ns, u, sub, kind, q, prev);
                lemma_items_named(u, sub.names, sub.steps);
                if kind is Load {
                    lemma_count_const(u, 1);
                } else {
                    reveal(count_known);
                    assert(is_var(
                        u.contract.items,
                        Var::Param(ParamId(n.token_count_param as nat)),
                    ));
                    lemma_count_param(u, n.token_count_param, 1);
                }
                assert(sub.steps.len() == 1);
                // Its index is 0, so it names no other batch token.
                if is_const(u.binding.item_index, 0) {
                    lemma_const(u.memory, u.args, seq![0int], u.binding.item_index, 0);
                } else {
                    lemma_key_item(u, -2, 0);
                }
                assert(eval_affine(u.memory, u.args, seq![0int], u.binding.item_index) == Some(
                    0int,
                ));
                assert(item_step(u.memory, u.args, sub.names, u.binding, 0) == Some(sub.steps[0]));
            },
        }
    }
}

/// `lemma_items_listed` for a record of tokens: the batch tokens one by one, or the picked ones.
proof fn lemma_token_items_listed(
    n: KeyParts,
    ns: ParamNames,
    u: ItemsAt,
    sub: SubmittedInvocation,
    bt: Batch,
    q: int,
    prev: Seq<StepId>,
)
    requires
        item_key_ok(n, u.contract, u.binding),
        is_const(u.binding.item_group, -2),
        count_known(u.frame, u.contract.items) && frame_valued(u),
        named_as(sub, q, SubmittedAs::Tokens(bt), prev),
        counted(ns, u.args.ints, SubmittedAs::Tokens(bt)),
        ns.steps == n.token_count_param && ns.picks == n.picks,
        ranges_live(u.frame, n, u.contract, u.binding) && in_frame(u.frame, u.args.ints)
            && per_gpu_counts_agree(ns, n, u.frame),
        u.contract.body.len() > 0,
    ensures
        items_listed(u, sub.names, sub.steps),
{
    lemma_old_key(u.binding.item_group, u.binding.item_index);
    lemma_range_count(n, u.contract.items);
    lemma_range_key(u.binding.item_group, u.binding.item_index);
    let (b, steps, c) = (bt.den(), sub.steps, item_count(u.memory, u.args, u.contract));
    bt.lemma_batch();
    assert(steps == batch_steps(b, b.len() as int)) by {
        assert(batched_requests_of_kind(SubmittedAs::Tokens(bt)).steps() == batch_steps(
            b,
            b.len() as int,
        ));
    }
    lemma_tokens_named(sub, q, bt, prev);
    lemma_batch_len(b, b.len() as int);
    lemma_outputs_in_tokens(bt, bt.requests@.len() as int);
    reveal(rows_counted);
    reveal(item_key_ok);
    reveal(count_known);
    if is_var(u.contract.items, Var::Param(ParamId(n.token_count_param as nat))) {
        lemma_count_param(u, n.token_count_param, steps.len() as int);
    } else if range_items(n, u.contract, u.binding) {
        lemma_ranges_in_record(n, u, steps.len() as int);
    } else {
        lemma_count_param(u, n.picks, output_count_before(bt, bt.requests@.len() as int));
    }
    assert(eval_affine(u.memory, u.args, Seq::empty(), u.contract.items) == Some(c) && 0 <= c
        <= steps.len());
    // An index that reads no word is a batch token from a number on: that number is 0 where the
    // items are all batch tokens.
    let from = u.binding.item_index.linear.constant;
    assert(u.binding.item_index.words.len() == 0 ==> range_key(
        u.binding.item_group,
        u.binding.item_index,
        0,
    ) && (c >= 1 ==> from + c <= steps.len()));
    if u.binding.item_index.words.len() == 0 {
        lemma_range_item(u, 0);
    }
    assert forall|i: int| 0 <= i < c implies {
        &&& #[trigger] item_step(u.memory, u.args, sub.names, u.binding, i) matches Some(s)
            ==> steps.contains(s)
        &&& u.binding.item_index.words.len() == 0 ==> (eval_affine(
            u.memory,
            u.args,
            seq![0int],
            u.binding.item_index,
        ) matches Some(x) && 0 <= x + i < steps.len() && item_step(
            u.memory,
            u.args,
            sub.names,
            u.binding,
            i,
        ) == Some(steps[x + i]))
        &&& eval_affine(u.memory, u.args, seq![i], u.binding.item_index) matches Some(x)
            ==> item_step(u.memory, u.args, sub.names, u.binding, i) == (if 0 <= x < steps.len() {
            Some(steps[x])
        } else {
            None
        })
    } by {
        lemma_const(u.memory, u.args, seq![i], u.binding.item_group, -2);
        if u.binding.item_index.words.len() == 0 {
            lemma_range_item(u, i);
        }
        if let Some(x) = eval_affine(u.memory, u.args, seq![i], u.binding.item_index) {
            lemma_rows_named(sub.names, b, ItemKey { group: -2, index: x });
            if 0 <= x < steps.len() {
                lemma_token_names(b, StepId(0), x);
            } else if sub.names.contains_key(ItemKey { group: -2, index: x }) {
                lemma_batch_token_in(b, StepId(0), x);
            }
        }
    }
}

} // verus!
mod value_items_proof;
