//! **An operand that goes on with values that stand a block apart** (`Operand::Extended` with
//! `OwnItems::every` above 1): a launch that stores one entry for each closed block of 4 steps and
//! reads the entries in the same launch.
//!
//! **The example.** A request has 5 steps, 0 to 4, so one entry is stored, that of step 3. The
//! launch runs its steps 5 to 10 as items 0 to 5, and step 7, item 2, closes the second block.
//! - Item 1 reads one entry, the stored one, and nothing of this launch.
//! - Item 2 reads two, and the second is its own.
//! - Item 5 reads the same two, and the second is that of item 2. **Item 5 is no member itself.**
//!
//! The same behind four rows of another request: item 9 is step 10, and its second entry is that of
//! item 6.
//!
//! **What is refused**: blocks of 4 read one item apart; the last member one item early, one block
//! early, or an item of another request; an entry of this launch that the port shows; and a member
//! before the launch's first item, though its step has the right name. And, for every memory with
//! the contract's facts, a word that names an item behind the reader or before the first.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    item_takes_from, operand_within, operands_within, run_can_call,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{entry_fact, entry_int_pre_holds};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{EvaluationContext, no_codecs};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use super::{lemma_one_apart, lemma_items_between, lemma_up_to_reader};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The example
/// `c + s * coordinate d`.
spec fn term(c: int, s: int, d: nat) -> Affine {
    Affine {
        linear: Linear {
            constant: c,
            terms: seq![(s, Var::Dim(DimId(d)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The number `c`, at every item.
spec fn number(c: int) -> Affine {
    Affine {
        linear: Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// Steps 0 to 10 of one request, each a group of its own, and step 11, which begins another.
spec fn steps() -> StepGraph {
    StepGraph {
        steps: Seq::new(
            12,
            |s: int|
                Step {
                    stage: StageId(0),
                    parents: if s == 0 || s == 11 {
                        IMap::empty()
                    } else {
                        IMap::empty().insert(EdgeId(0), StepId((s - 1) as nat))
                    },
                    last: StepId(s as nat),
                },
        ),
        group: EdgeId(0),
    }
}

/// The attention's edge: the entry, node 1, of each step so far that ends a block of 4.
spec fn entries_read() -> Input {
    Input {
        source: GraphNodeId { base: 1, sub: 0 },
        window: DepWindow { edge: EdgeId(0), lo: 0, hi: None, pick: Pick::Ends(4) },
    }
}

/// The names: group 0 has the request's steps by place. Group 1 has them too, but for place 7,
/// which is the step of the other request: so the third row of a launch that is named by it is that
/// one's. Group 2 is for a launch of ten items: four rows of the other request come first, and the
/// six of this one behind them.
spec fn names() -> Names {
    IMap::new(
        |x: ItemKey|
            0 <= x.index && (0 <= x.group < 2 && x.index < 11 || x.group == 2 && x.index < 15),
        |x: ItemKey|
            if x.group == 1 && x.index == 7 || x.group == 2 && x.index < 9 {
                StepId(11)
            } else if x.group == 2 {
                StepId((x.index - 4) as nat)
            } else {
                StepId(x.index as nat)
            },
    )
}

/// The entries that an item reads: `count` in all, the last of them of item `last`, each `every`
/// items behind the one before it.
spec fn entries(count: int, last: int, every: nat) -> Operand {
    Operand::Extended {
        init: 0,
        body: 0,
        count: number(count),
        own: OwnItems { last: number(last), every },
    }
}

/// The launch's one event, which asks for `facts`.
spec fn event(facts: Seq<MemAssert>) -> AtomicEvent {
    AtomicEvent {
        launches: Seq::empty(),
        preds: Seq::empty(),
        reads: Seq::empty(),
        writes: Seq::empty(),
        int_pre: facts,
        int_post: Seq::empty(),
    }
}

/// `items` items. Body node 0 makes the entry of each; body node 1, the attention, reads `o`, whose
/// port shows `had` stored entries.
spec fn launch(items: int, view: View, had: int, o: Operand) -> KernelContract {
    KernelContract {
        events: seq![event(Seq::empty())],
        items: number(items),
        inputs: seq![port(view, number(had))],
        body: seq![
            BodyNode { op: OpId(0), args: Seq::empty(), len: number(1) },
            BodyNode { op: OpId(1), args: seq![o], len: number(1) },
        ],
        outputs: Seq::empty(),
    }
}

/// Item `i` is place `5 + i` of the request. Entry `j` of the port is that of place `4 * j + 3`.
spec fn bound(rows: int) -> Binding {
    let entry = GraphNodeId { base: 1, sub: 0 };
    Binding {
        body_nodes: seq![entry, GraphNodeId { base: 2, sub: 0 }],
        item_group: number(rows),
        item_index: term(5, 1, 0),
        inputs: seq![
            TargetName {
                node: entry,
                group: number(0),
                index: term(3, 4, 1),
                element: number(0),
                pin: no_pin(),
            },
        ],
        outputs: Seq::empty(),
    }
}

/// `w` with these steps.
spec fn at_steps(w: EvaluationContext) -> EvaluationContext {
    EvaluationContext { step_graph: steps(), ..w }
}

/// Item `i` takes `o` where the port shows `had` entries: its members are the window's. The rows
/// are named by group `rows`.
spec fn taken(
    w: EvaluationContext,
    x: (Mem, Args, View),
    i: int,
    had: int,
    o: Operand,
    rows: int,
) -> bool {
    let (items, place) = if rows == 2 {
        (10int, 1 + i)
    } else {
        (6int, 5 + i)
    };
    extended_members_exact(
        at_steps(w),
        entries_read(),
        launch(items, x.2, had, o),
        bound(rows),
        ItemContext { args: x.1, names: names(), m: x.0, i, s: StepId(place as nat) },
        o,
    )
}

/// What a term is worth.
proof fn lemma_term(m: Mem, args: Args, pt: Point)
    ensures
        forall|c: int, s: int, d: nat|
            d < pt.len() ==> #[trigger] eval_affine(m, args, pt, term(c, s, d)) == Some(
                c + s * pt[d as int],
            ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert forall|c: int, s: int, d: nat| d < pt.len() implies #[trigger] eval_affine(
        m,
        args,
        pt,
        term(c, s, d),
    ) == Some(c + s * pt[d as int]) by {
        let l = term(c, s, d).linear;
        assert(l.terms.len() == 1 && l.terms[0] == (s, Var::Dim(DimId(d))));
        assert(sum_terms(args, pt, l.terms, 1) == Some(0 + s * pt[d as int]));
    }
}

/// The step that a row's or an entry's name has.
spec fn step_named(group: int, index: int) -> Option<StepId> {
    let key = ItemKey { group, index };
    if names().contains_key(key) {
        Some(names()[key])
    } else {
        None
    }
}

/// What the launch, its operand and its names are worth at an item.
proof fn lemma_worth(x: (Mem, Args, View), items: int, had: int, o: Operand, rows: int, i: int)
    ensures
        ({
            let k = launch(items, x.2, had, o);
            &&& item_count(x.0, x.1, k) == items && member_count(x.0, x.1, k.inputs[0], i) == had
            &&& forall|c: int| #[trigger] carry_eval(x.0, x.1, k, 0, number(c), i) == Some(c)
            &&& forall|h: int| #[trigger]
                item_step(x.0, x.1, names(), bound(rows), h) == step_named(rows, 5 + h)
            &&& forall|j: int| #[trigger]
                member_id(x.0, x.1, names(), bound(rows).inputs[0], i, j) == match step_named(
                    0,
                    4 * j + 3,
                ) {
                    Some(s) => Some(ValueId { step: s, node: entries_read().source }),
                    None => None,
                }
        }),
{
    reveal(carry_eval);
    let (m, args) = (x.0, x.1);
    let k = launch(items, x.2, had, o);
    assert(no_pin().get() is None) by {
        lemma_no_pin();
    }
    lemma_number(m, args, Seq::empty());
    lemma_number(m, args, seq![i]);
    assert forall|h: int| #[trigger]
        item_step(m, args, names(), bound(rows), h) == step_named(rows, 5 + h) by {
        lemma_number(m, args, seq![h]);
        lemma_term(m, args, seq![h]);
    }
    assert forall|j: int| #[trigger]
        member_id(m, args, names(), bound(rows).inputs[0], i, j) == match step_named(0, 4 * j + 3) {
            Some(s) => Some(ValueId { step: s, node: entries_read().source }),
            None => None,
        } by {
        lemma_number(m, args, seq![i, j]);
        lemma_term(m, args, seq![i, j]);
    }
}

/// A number is worth itself, also where a point has no coordinate.
proof fn lemma_number(m: Mem, args: Args, pt: Point)
    ensures
        forall|c: int| #[trigger] eval_affine(m, args, pt, number(c)) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// Step `s` of the first request has the `s` steps before it, one after the other.
proof fn lemma_chain(s: int, k: nat)
    requires
        k <= s <= 10,
    ensures
        ancestor(steps(), StepId(s as nat), EdgeId(0), k) == Some(StepId((s - k) as nat)),
        depth(steps(), StepId((s - k) as nat), EdgeId(0)) == s - k,
    decreases s, k,
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 2);
    if k > 0 {
        lemma_chain(s, (k - 1) as nat);
        assert(parent(steps(), StepId((s - k + 1) as nat), EdgeId(0)) == Some(
            StepId((s - k) as nat),
        ));
        lemma_chain(s - k, 0);
    } else if s > 0 {
        lemma_chain(s - 1, 0);
        assert(parent(steps(), StepId(s as nat), EdgeId(0)) == Some(StepId((s - 1) as nat)));
    } else {
        assert(parent(steps(), StepId(0), EdgeId(0)) is None);
    }
}

/// The entries that the graph has for step `s`: those of steps 3 and 7, as far as they are there.
proof fn lemma_entries(s: int)
    requires
        3 <= s <= 10,
    ensures
        ({
            let ws = window_steps(steps(), StepId(s as nat), entries_read().window);
            &&& ws.len() == if s >= 7 {
                2
            } else {
                1int
            }
            &&& ws[0] == StepId(3)
            &&& s >= 7 ==> ws[1] == StepId(7)
        }),
{
    lemma_chain(s, 0);
    let ws = window_steps(steps(), StepId(s as nat), entries_read().window);
    assert(ws == end_steps(steps(), StepId(s as nat), entries_read().window, 4));
    lemma_chain(s, (s - 3) as nat);
    if s >= 7 {
        lemma_chain(s, (s - 7) as nat);
    }
}

/// Before its block closes, item 1 reads the stored entry alone.
proof fn lemma_taken_before(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        taken(w, x, 1, 1, entries(1, -2, 4), 0),
{
    hide(window_steps);
    hide(item_step);
    hide(member_id);
    hide(member_count);
    hide(item_count);
    reveal(extended_members_exact);
    lemma_worth(x, 6, 1, entries(1, -2, 4), 0, 1);
    lemma_entries(6);
}

/// Item 2 closes its block, and the second entry that it reads is its own.
proof fn lemma_taken_closing(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        taken(w, x, 2, 1, entries(2, 2, 4), 0),
{
    hide(window_steps);
    hide(item_step);
    hide(member_id);
    hide(member_count);
    hide(item_count);
    reveal(extended_members_exact);
    lemma_worth(x, 6, 1, entries(2, 2, 4), 0, 2);
    lemma_entries(7);
}

/// Item 5 reads the same two, and is none of them.
proof fn lemma_taken_behind(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        taken(w, x, 5, 1, entries(2, 2, 4), 0),
{
    hide(window_steps);
    hide(item_step);
    hide(member_id);
    hide(member_count);
    hide(item_count);
    reveal(extended_members_exact);
    lemma_worth(x, 6, 1, entries(2, 2, 4), 0, 5);
    lemma_entries(10);
}

/// So does item 9, behind the rows of another request.
proof fn lemma_taken_second(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        taken(w, x, 9, 1, entries(2, 6, 4), 2),
{
    hide(window_steps);
    hide(item_step);
    hide(member_id);
    hide(member_count);
    hide(item_count);
    reveal(extended_members_exact);
    lemma_worth(x, 10, 1, entries(2, 6, 4), 2, 9);
    lemma_entries(10);
}

/// **The right launch is taken**, at an item before the block closes, at the one that closes it, at
/// one behind it, which is no member itself, and behind the rows of another request.
proof fn lemma_blocks_taken(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        taken(w, x, 1, 1, entries(1, -2, 4), 0),
        taken(w, x, 2, 1, entries(2, 2, 4), 0),
        taken(w, x, 5, 1, entries(2, 2, 4), 0),
        taken(w, x, 9, 1, entries(2, 6, 4), 2),
        extended_follows(
            entries_read(),
            launch(6, x.2, 1, entries(2, 2, 4)),
            bound(0),
            1,
            entries(2, 2, 4),
        ),
{
    lemma_taken_before(w, x);
    lemma_taken_closing(w, x);
    lemma_taken_behind(w, x);
    lemma_taken_second(w, x);
    reveal(extended_follows);
    assert(no_pin().get() is None) by {
        lemma_no_pin();
    }
}

// ---------------------------------------------------------------- What is refused
/// **Blocks of 4 read one item apart**, and steps read 4 apart: the edge says the distance.
proof fn lemma_control_apart(x: (Mem, Args, View))
    ensures
        !extended_follows(
            entries_read(),
            launch(6, x.2, 1, entries(2, 2, 1)),
            bound(0),
            1,
            entries(2, 2, 1),
        ),
        !extended_follows(
            Input {
                window: DepWindow { pick: Pick::Each, ..entries_read().window },
                ..entries_read()
            },
            launch(6, x.2, 1, entries(2, 2, 4)),
            bound(0),
            1,
            entries(2, 2, 4),
        ),
{
    reveal(extended_follows);
}

/// **The last member one item early**: item 1 ends no block.
proof fn lemma_control_early(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        !taken(w, x, 5, 1, entries(2, 1, 4), 0),
{
    reveal(extended_members_exact);
    lemma_worth(x, 6, 1, entries(2, 1, 4), 0, 5);
    lemma_entries(10);
}

/// **The last member one block early**: the count is right and so is the distance, and the newest
/// entry, that of item 6, is missing. Item 2 stands in its place, a row of the other request.
proof fn lemma_control_block_early(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        !taken(w, x, 9, 1, entries(2, 2, 4), 2),
{
    reveal(extended_members_exact);
    lemma_worth(x, 10, 1, entries(2, 2, 4), 2, 9);
    lemma_entries(10);
}

/// **An item of another request**: named by group 1, item 2 is the other request's step.
proof fn lemma_control_other_request(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        !taken(w, x, 5, 1, entries(2, 2, 4), 1),
{
    reveal(extended_members_exact);
    lemma_worth(x, 6, 1, entries(2, 2, 4), 1, 5);
    lemma_entries(10);
}

/// **The port shows an entry that this launch computes**: that of step 7, under its right name.
/// When the launch began memory did not hold it. Every other clause holds.
proof fn lemma_control_not_there_yet(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        !taken(w, x, 5, 2, entries(2, 2, 4), 0),
{
    reveal(extended_members_exact);
    lemma_worth(x, 6, 2, entries(2, 2, 4), 0, 5);
    lemma_entries(10);
    let ws = window_steps(steps(), StepId(10), entries_read().window);
    assert(ws[1] == StepId(7));
    assert(item_step(x.0, x.1, names(), bound(0), 2) == Some(ws[1]));
}

/// **A member before the launch's first item**: the port shows nothing, so the first entry would be
/// that of item -2. By its key that is step 3, as it should be, but no item computed it.
proof fn lemma_control_before_the_launch(w: EvaluationContext, x: (Mem, Args, View))
    ensures
        item_step(x.0, x.1, names(), bound(0), -2) == Some(StepId(3)),
        !taken(w, x, 5, 0, entries(2, 2, 4), 0),
{
    reveal(extended_members_exact);
    lemma_worth(x, 6, 0, entries(2, 2, 4), 0, 5);
    lemma_entries(10);
}

// ---------------------------------------------------------------- A word that no fact bounds
/// The word of the reader in an `i32` table, the first words of buffer `table`.
spec fn word_of(table: BufferId) -> Affine {
    let at = Linear {
        constant: 0,
        terms: seq![(1int, Var::Dim(DimId(0)))],
        stride_terms: Seq::empty(),
    };
    Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: seq![(1int, Word { buffer: table, index: at, kind: WordKind::I32 })],
    }
}

/// The entries that an item reads, where a table says which item has the last one.
spec fn entries_by_table(count: int, table: BufferId, every: nat) -> Operand {
    Operand::Extended {
        init: 0,
        body: 0,
        count: number(count),
        own: OwnItems { last: word_of(table), every },
    }
}

/// A plan of `d` runs `k`, and a run of it can call it with memory `x.0`, where the word of item
/// `i` in `table` is `word`.
spec fn called(
    d: Deployment,
    at: (nat, ContractId),
    k: KernelContract,
    x: (Mem, Args),
    i: int,
) -> bool {
    at.0 < d.plans.len() && d.contracts[at.1] == k && run_can_call(d, at, x.1, x.0, i)
}

/// A call of `k` whose operand names an item that is not of the call, or behind the reader: the
/// deployment is refused.
proof fn lemma_call_refused(
    d: Deployment,
    at: (nat, ContractId),
    k: KernelContract,
    x: (Mem, Args),
    i: int,
    o: (int, int),
)
    requires
        called(d, at, k, x, i),
        0 <= o.0 < k.body.len() && 0 <= o.1 < k.body[o.0].args.len(),
        !operand_within(k, x.1, x.0, k.body[o.0].args[o.1], i),
    ensures
        !operands_within(d),
{
    reveal(operands_within);
    assert(run_can_call(d, at, x.1, x.0, i) && d.contracts[at.1].body[o.0].args[o.1]
        == k.body[o.0].args[o.1]);
}

/// The word of `table` by which an operand of the launch has its last item: its own value.
proof fn lemma_word(x: (Mem, Args, View), had: int, o: Operand, table: BufferId, i: int)
    ensures
        carry_eval(x.0, x.1, launch(6, x.2, had, o), 0, word_of(table), i) == eval_affine(
            x.0,
            x.1,
            seq![i],
            word_of(table),
        ),
{
    reveal(carry_eval);
    lemma_no_pin();
}

/// **A word that names an item behind the reader**: item 1 reads one value, and its word says
/// item 5. No fact of the contract is on the table, so this memory has all that a call asks. The
/// deployment is refused, at distance 1 and at 4.
proof fn lemma_control_word_behind(
    d: Deployment,
    at: (nat, ContractId),
    x: (Mem, Args, View),
    table: BufferId,
    every: nat,
)
    requires
        called(d, at, launch(6, x.2, 0, entries_by_table(1, table, every)), (x.0, x.1), 1),
        eval_affine(x.0, x.1, seq![1int], word_of(table)) == Some(5int),
    ensures
        !operands_within(d),
{
    let (o, k) = (
        entries_by_table(1, table, every),
        launch(6, x.2, 0, entries_by_table(1, table, every)),
    );
    lemma_worth(x, 6, 0, o, 0, 1);
    lemma_word(x, 0, o, table, 1);
    assert(!operand_within(k, x.1, x.0, o, 1)) by {
        reveal(operand_within);
    }
    lemma_call_refused(d, at, k, (x.0, x.1), 1, (1, 0));
}

/// **A word by which the first member is item -2**: item 2 reads two entries of blocks of 4 and the
/// port shows none, so the word 2 is right for the second and leaves none for the first.
proof fn lemma_control_word_before(
    d: Deployment,
    at: (nat, ContractId),
    x: (Mem, Args, View),
    table: BufferId,
)
    requires
        called(d, at, launch(6, x.2, 0, entries_by_table(2, table, 4)), (x.0, x.1), 2),
        eval_affine(x.0, x.1, seq![2int], word_of(table)) == Some(2int),
    ensures
        !operands_within(d),
{
    let (o, k) = (entries_by_table(2, table, 4), launch(6, x.2, 0, entries_by_table(2, table, 4)));
    lemma_worth(x, 6, 0, o, 0, 2);
    lemma_word(x, 0, o, table, 2);
    assert(!operand_within(k, x.1, x.0, o, 2)) by {
        reveal(operand_within);
    }
    lemma_call_refused(d, at, k, (x.0, x.1), 2, (1, 0));
}

/// The words of six items in `table` name no item behind the reader: `i - table[i] >= 0`.
spec fn none_behind(table: BufferId) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![Linear { constant: 6, terms: Seq::empty(), stride_terms: Seq::empty() }],
        guards: Seq::empty(),
        conclusion: Affine {
            linear: term(0, 1, 0).linear,
            words: seq![(-1int, word_of(table).words[0].1)],
        },
    }
}

/// And none before the first: `table[i] >= 0`.
spec fn none_before(table: BufferId) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![Linear { constant: 6, terms: Seq::empty(), stride_terms: Seq::empty() }],
        guards: Seq::empty(),
        conclusion: word_of(table),
    }
}

/// **The bound stands in the plan and not in the contract.** The plan's entry facts say that no
/// word names an item behind the reader, so in each run of the plan none does, and its bindings can
/// be right. The contract asks for no such thing, and a call of it from this memory is one that a
/// right kernel is believed to keep apart. The deployment is refused all the same.
proof fn lemma_control_bound_in_the_plan(
    d: Deployment,
    at: (nat, ContractId),
    x: (Mem, Args, View),
    table: BufferId,
)
    requires
        called(d, at, launch(6, x.2, 0, entries_by_table(1, table, 1)), (x.0, x.1), 1),
        d.plans[at.0 as int].entry == seq![none_behind(table), none_before(table)],
        eval_affine(x.0, x.1, seq![1int], word_of(table)) == Some(5int),
    ensures
        !operands_within(d),
{
    lemma_control_word_behind(d, at, x, table, 1);
}

/// A word that is worth 0 or more, and that taken from the item leaves 0 or more, is between them.
proof fn lemma_word_between(m: Mem, args: Args, table: BufferId, i: int)
    requires
        eval_affine(m, args, seq![i], none_behind(table)->AllHold_conclusion) matches Some(c) && c
            >= 0,
        eval_affine(m, args, seq![i], word_of(table)) matches Some(c) && c >= 0,
    ensures
        eval_affine(m, args, seq![i], word_of(table)) matches Some(v) && 0 <= v <= i,
{
    let pt = seq![i];
    let word = word_of(table).words[0].1;
    let behind = none_behind(table)->AllHold_conclusion;
    lemma_term(m, args, pt);
    assert(eval_linear(args, pt, behind.linear) == Some(i)) by {
        assert(eval_affine(m, args, pt, term(0, 1, 0)) == Some(0 + 1 * i));
        reveal_with_fuel(sum_words, 1);
    }
    assert(eval_linear(args, pt, word_of(table).linear) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    reveal_with_fuel(sum_words, 2);
    assert(behind.words.len() == 1 && behind.words[0] == (-1int, word));
    assert(word_of(table).words.len() == 1 && word_of(table).words[0] == (1int, word));
    let v = word_value(m, args, pt, word);
    assert(eval_affine(m, args, pt, behind) matches Some(c) && c >= 0);
    assert(eval_affine(m, args, pt, word_of(table)) matches Some(c) && c >= 0);
    assert(v is Some);
    assert(sum_words(m, args, pt, behind.words, 1) == Some(0 + -1 * v->Some_0));
    assert(sum_words(m, args, pt, word_of(table).words, 1) == Some(0 + 1 * v->Some_0));
}

/// What the two facts say of one item.
proof fn lemma_bounds_hold(x: (Mem, Args, View), table: BufferId, i: int)
    requires
        0 <= i < 6,
        entry_int_pre_holds(asks_for_the_bounds(x.2, table), x.1, x.0),
    ensures
        eval_affine(x.0, x.1, seq![i], word_of(table)) matches Some(v) && 0 <= v <= i,
{
    let (m, args, pt) = (x.0, x.1, seq![i]);
    let k = asks_for_the_bounds(x.2, table);
    let facts = k.events[0].int_pre;
    reveal(entry_int_pre_holds);
    assert(k.events[0].int_pre[0] == none_behind(table) && k.events[0].int_pre[1] == none_before(
        table,
    ));
    assert(entry_fact(k, args, 0, none_behind(table)) && entry_fact(k, args, 0, none_before(table)))
        by {
        reveal(entry_fact);
    }
    assert(holds(no_codecs(), m, args, IMap::empty(), none_behind(table), IMap::empty()));
    assert(holds(no_codecs(), m, args, IMap::empty(), none_before(table), IMap::empty()));
    let six = Linear { constant: 6, terms: Seq::empty(), stride_terms: Seq::empty() };
    assert(eval_linear(args, pt, six) == Some(6int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    let (f, g) = (none_behind(table), none_before(table));
    assert(f->AllHold_bounds[0] == six && g->AllHold_bounds[0] == six);
    assert(in_box(args, pt, f->AllHold_rank, f->AllHold_bounds));
    assert(in_box(args, pt, g->AllHold_rank, g->AllHold_bounds));
    assert(guards_hold(m, args, pt, f->AllHold_guards) && guards_hold(
        m,
        args,
        pt,
        g->AllHold_guards,
    ));
    assert(eval_affine(m, args, pt, f->AllHold_conclusion) matches Some(c) && c >= 0);
    assert(eval_affine(m, args, pt, g->AllHold_conclusion) matches Some(c) && c >= 0);
    lemma_word_between(m, args, table, i);
}

/// **Where the contract itself asks for both bounds, each of its items is right in every such
/// memory.**
proof fn lemma_bound_in_the_contract(x: (Mem, Args, View), table: BufferId, i: int)
    requires
        0 <= i < 6,
        entry_int_pre_holds(asks_for_the_bounds(x.2, table), x.1, x.0),
    ensures
        operand_within(asks_for_the_bounds(x.2, table), x.1, x.0, entries_by_table(1, table, 1), i),
{
    let k = asks_for_the_bounds(x.2, table);
    lemma_bounds_hold(x, table, i);
    lemma_number(x.0, x.1, seq![i]);
    lemma_no_pin();
    assert(k.inputs[0] == port(x.2, number(0)));
    assert(carry_eval(x.0, x.1, k, 0, word_of(table), i) == eval_affine(
        x.0,
        x.1,
        seq![i],
        word_of(table),
    ) && carry_eval(x.0, x.1, k, 0, number(1), i) == Some(1int)) by {
        reveal(carry_eval);
    }
    reveal(operand_within);
}

/// The launch of the control, which asks for the bounds of its table.
spec fn asks_for_the_bounds(view: View, table: BufferId) -> KernelContract {
    KernelContract {
        events: seq![event(seq![none_behind(table), none_before(table)])],
        ..launch(6, view, 0, entries_by_table(1, table, 1))
    }
}

/// **A carry operand by which item 0 goes on**: there is no item before it.
proof fn lemma_control_first_goes_on(d: Deployment, at: (nat, ContractId), x: (Mem, Args, View))
    requires
        called(
            d,
            at,
            launch(6, x.2, 1, Operand::Carry { init: 0, body: 0, cont: number(0) }),
            (x.0, x.1),
            0,
        ),
    ensures
        !operands_within(d),
{
    let o = Operand::Carry { init: 0, body: 0, cont: number(0) };
    let k = launch(6, x.2, 1, o);
    lemma_worth(x, 6, 1, o, 0, 0);
    assert(!operand_within(k, x.1, x.0, o, 0)) by {
        reveal(operand_within);
    }
    lemma_call_refused(d, at, k, (x.0, x.1), 0, (1, 0));
}

/// **What the clause is for**: in each call that the belief on kernels speaks of, an item of which
/// an extended operand takes a value is the reader or one that `item_takes_from` names.
pub proof fn lemma_named_is_taken(
    d: Deployment,
    at: (nat, ContractId),
    x: (Mem, Args),
    i: int,
    o: (int, int),
    j: int,
)
    requires
        operands_within(d) && at.0 < d.plans.len() && run_can_call(d, at, x.1, x.0, i),
        0 <= o.0 < d.contracts[at.1].body.len(),
        0 <= o.1 < d.contracts[at.1].body[o.0].args.len(),
    ensures
        d.contracts[at.1].body[o.0].args[o.1] matches Operand::Extended { init, count, own, .. }
            ==> {
            let c = d.contracts[at.1];
            match (
                carry_eval(x.0, x.1, c, init, count, i),
                carry_eval(x.0, x.1, c, init, own.last, i),
            ) {
                (Some(n), Some(last)) => member_count(x.0, x.1, c.inputs[init as int], i) <= j < n
                    ==> {
                    let h = extended_item(last, own.every, n, j);
                    h == i || item_takes_from(c, x.1, x.0, i, h)
                },
                _ => false,
            }
        },
{
    let c = d.contracts[at.1];
    let a = c.body[o.0].args[o.1];
    assert(operand_within(c, x.1, x.0, a, i)) by {
        reveal(operands_within);
    }
    reveal(operand_within);
    if let Operand::Extended { init, count, own, .. } = a {
        let had = member_count(x.0, x.1, c.inputs[init as int], i);
        let n = carry_eval(x.0, x.1, c, init, count, i)->Some_0;
        let last = carry_eval(x.0, x.1, c, init, own.last, i)->Some_0;
        if had <= j < n {
            lemma_items_between(last, own.every, n, had, j);
            let h = extended_item(last, own.every, n, j);
            if h != i {
                assert(item_takes_from(c, x.1, x.0, i, h)) by {
                    reveal(item_takes_from);
                    assert(c.body[o.0].args[o.1] == a);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- One item apart, up to the reader
/// Every extended operand of `c` does.
#[verifier::opaque]
pub open spec fn all_up_to_reader(c: KernelContract) -> bool {
    forall|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() ==> (
        #[trigger] c.body[b].args[a] matches Operand::Extended { own, .. } ==> own
            == up_to_reader())
}

/// The extended operand `o` names item `h`, as `item_takes_from` has it.
spec fn names_item(c: KernelContract, x: (Args, Mem), o: Operand, i: int, h: int) -> bool {
    o matches Operand::Extended { init, count, own, .. } && carry_eval(
        x.1,
        x.0,
        c,
        init,
        count,
        i,
    ) matches Some(n) && carry_eval(x.1, x.0, c, init, own.last, i) matches Some(last) && exists|
        j: int,
    |
        member_count(x.1, x.0, c.inputs[init as int], i) <= j < n && h == #[trigger] extended_item(
            last,
            own.every,
            n,
            j,
        )
}

/// One operand of the kind: it names the items from its first own one up to the reader.
proof fn lemma_names_up_to_reader(c: KernelContract, x: (Args, Mem), o: Operand, i: int, h: int)
    requires
        0 <= h < i,
        o matches Operand::Extended { own, .. } && own == up_to_reader(),
    ensures
        o matches Operand::Extended { init, count, .. } && names_item(c, x, o, i, h) == (carry_eval(
            x.1,
            x.0,
            c,
            init,
            count,
            i,
        ) matches Some(n) && i + 1 - n + member_count(x.1, x.0, c.inputs[init as int], i) <= h),
{
    if let Operand::Extended { init, count, own, .. } = o {
        lemma_up_to_reader(c, x.0, x.1, init, i);
        if let Some(n) = carry_eval(x.1, x.0, c, init, count, i) {
            assert(carry_eval(x.1, x.0, c, init, own.last, i) == Some(i)) by {
                reveal(carry_eval);
                reveal(pin_eval);
            }
            let last = carry_eval(x.1, x.0, c, init, own.last, i)->Some_0;
            assert(last == i);
            assert forall|j: int| #[trigger]
                extended_item(last, own.every, n, j) == i + 1 - n + j by {
                lemma_one_apart(last, own.every, n, j);
            }
            let had = member_count(x.1, x.0, c.inputs[init as int], i);
            if i + 1 - n + had <= h {
                let j = h - (i + 1 - n);
                assert(h == extended_item(last, own.every, n, j));
                assert(names_item(c, x, o, i, h));
            }
            if names_item(c, x, o, i, h) {
                let j = choose|j: int|
                    had <= j < n && h == #[trigger] extended_item(last, own.every, n, j);
                assert(h == i + 1 - n + j);
            }
        }
    }
}

/// **Where every operand goes on up to the reader, an item takes from the items that it took from
/// before the two terms were there**: those from the first one that the port does not show, up to
/// the reader. So the chain of an item, and with it the claim, is the same for each such contract.
pub proof fn lemma_takes_as_before(c: KernelContract, args: Args, m: Mem, i: int, h: int)
    requires
        all_up_to_reader(c),
    ensures
        item_takes_from(c, args, m, i, h) <==> 0 <= h < i && exists|b: int, a: int|
            0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
                && match #[trigger] c.body[b].args[a] {
                Operand::Carry { init, cont, .. } => (carry_eval(
                    m,
                    args,
                    c,
                    init,
                    cont,
                    i,
                ) matches Some(v) && v >= 0) && h == i - 1,
                Operand::Extended { init, count, .. } => carry_eval(
                    m,
                    args,
                    c,
                    init,
                    count,
                    i,
                ) matches Some(n) && i + 1 - n + member_count(m, args, c.inputs[init as int], i)
                    <= h,
                Operand::Input(_) | Operand::Body(_) => false,
            },
{
    reveal(item_takes_from);
    reveal(all_up_to_reader);
    assert forall|b: int, a: int|
        #![trigger c.body[b].args[a]]
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() && 0 <= h < i implies (
    c.body[b].args[a] matches Operand::Extended { init, count, own, .. } ==> names_item(
        c,
        (args, m),
        c.body[b].args[a],
        i,
        h,
    ) == (carry_eval(m, args, c, init, count, i) matches Some(n) && i + 1 - n + member_count(
        m,
        args,
        c.inputs[init as int],
        i,
    ) <= h)) by {
        if c.body[b].args[a] is Extended {
            lemma_names_up_to_reader(c, (args, m), c.body[b].args[a], i, h);
        }
    }
}

} // verus!
