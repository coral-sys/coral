//! **Each unit met its contract**: a copy stored what it read, the round's kernel computed what the
//! served ops give and stored the block, and the host's read computed nothing. So the rows about
//! values hold: `device_ok` of the GPU's kernels, and the engine's own duty for the rest.
use crate::model::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::ran::*;
#[cfg(verus_keep_ghost)]
use crate::round_values::*;
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::session::untainted::{lemma_no_faults, lemma_right_item, no_item_faulted};
#[cfg(verus_keep_ghost)]
use crate::trace::*;
#[cfg(verus_keep_ghost)]
use crate::unit_met::*;
#[cfg(verus_keep_ghost)]
use crate::values::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A copy
/// Two sides of one value: its bounds and form, and the buffer and part of each side.
pub ghost struct Moves {
    /// Its items, the members of an item, the numbers of a member.
    pub bounds: (Linear, Linear, int),
    /// How its numbers lie.
    pub form: BlockForm,
    /// Where it is.
    pub src: CopyEnd,
    /// Where it goes.
    pub dst: CopyEnd,
    /// The numbers.
    pub numbers: Seq<nat>,
}

/// `k` copies the value `v` and computes nothing.
pub open spec fn copies_value(k: KernelContract, v: Moves) -> bool {
    &&& k.items == plain(v.bounds.0) && k.body.len() == 0
    &&& k.inputs == seq![port(words_view(v.src.0, v.bounds, v.form, v.src.1), plain(v.bounds.1))]
    &&& k.outputs == seq![
        Output {
            view: words_view(v.dst.0, v.bounds, v.form, v.dst.1),
            source: Operand::Input(0),
            live: seq![],
            pin: no_pin(),
        },
    ]
}

/// The value is at its source before `ev` and at its target after it.
pub open spec fn value_moved(ev: UnitEvent, v: Moves) -> bool {
    let (m0, m1, a) = (entry(ev), exit(ev), ev.args);
    &&& view_at(a, v.src.0, v.bounds, 1, v.src.1) && view_at(a, v.dst.0, v.bounds, 1, v.dst.1)
        && v.bounds.2 == v.numbers.len()
    &&& holds_nums(m0, a.base[BufferId(v.src.0)], v.form, v.numbers) && holds_nums(
        m1,
        a.base[BufferId(v.dst.0)],
        v.form,
        v.numbers,
    )
    &&& forall|e: int| 0 <= e < v.numbers.len() ==> #[trigger] v.numbers[e] <= 2
}

/// The one item of a value.
pub proof fn lemma_one_item(m: Mem, a: Args, k: KernelContract, l: Linear)
    requires
        k.items == plain(l) && is_num(a, l, 1),
    ensures
        item_count(m, a, k) == 1,
{
    assert(eval_linear(a, Seq::empty(), l) == Some(1int));
    reveal_with_fuel(sum_words, 1);
}

/// What the one port of a copy reads.
proof fn lemma_copy_port(k: KernelContract, ev: UnitEvent, v: Moves)
    requires
        copies_value(k, v) && value_moved(ev, v),
    ensures
        port_tensors(block_codecs(), entry(ev), ev.args, k.inputs[0], 0) == Some(
            seq![tensor(v.numbers)],
        ),
        item_inputs(block_codecs(), entry(ev), ev.args, k, 0) == Some(
            seq![seq![tensor(v.numbers)]],
        ),
        member_count(entry(ev), ev.args, k.inputs[0], 0) == 1,
        member_tensor(block_codecs(), entry(ev), ev.args, k.inputs[0], 0, 0) == Some(
            tensor(v.numbers),
        ),
{
    let (m0, a, cx) = (entry(ev), ev.args, block_codecs());
    lemma_port(m0, a, v.src.0, v.bounds, 1, v.form, v.src.1, v.numbers);
    assert(port_tensors(cx, m0, a, k.inputs[0], 0) == Some(seq![tensor(v.numbers)]));
    assert(item_inputs(cx, m0, a, k, 0)->0 =~= seq![seq![tensor(v.numbers)]]);
    assert(port_tensors(cx, m0, a, k.inputs[0], 0)->0[0] == tensor(v.numbers));
}

/// The one item of a copy is correct.
proof fn lemma_copy_item(k: KernelContract, ev: UnitEvent, v: Moves)
    requires
        copies_value(k, v) && value_moved(ev, v),
    ensures
        item_ok(block_semantics(), k, ev, 0),
{
    let want = seq![tensor(v.numbers)];
    lemma_copy_port(k, ev, v);
    lemma_stored(exit(ev), ev.args, v.dst.0, v.bounds, v.form, v.dst.1, v.numbers, k.outputs[0]);
    assert(operand_vals(k, ev, seq![want], 0, k.outputs[0].source) == want);
}

/// And it is exact.
proof fn lemma_copy_exact(k: KernelContract, ev: UnitEvent, v: Moves)
    requires
        copies_value(k, v) && value_moved(ev, v),
    ensures
        copies_exact(block_codecs(), k, ev, 0),
{
    lemma_copy_port(k, ev, v);
    lemma_stored(exit(ev), ev.args, v.dst.0, v.bounds, v.form, v.dst.1, v.numbers, k.outputs[0]);
    assert(tensor(v.numbers).len() == v.numbers.len());
}

/// So the item of a copy is right.
pub proof fn lemma_copy_right(k: KernelContract, ev: UnitEvent, v: Moves)
    requires
        copies_value(k, v) && value_moved(ev, v),
    ensures
        one_right(k, block_semantics(), ev),
{
    lemma_one_item(entry(ev), ev.args, k, v.bounds.0);
    lemma_copy_item(k, ev, v);
    lemma_copy_exact(k, ev, v);
    lemma_one_right(k, block_semantics(), ev);
}

/// **A unit that moved the value met the contract of its copy.**
proof fn lemma_copy_met(k: KernelContract, ev: UnitEvent, v: Moves)
    requires
        copies_value(k, v) && value_moved(ev, v),
        ev.events.len() == 1 && k.events.len() == 1 && event_ok(k.events[0], ev.args, ev.events[0]),
    ensures
        meets(k, block_semantics(), ev),
{
    lemma_copy_right(k, ev, v);
    lemma_one_met(k, block_semantics(), ev);
}

// ---------------------------------------------------------------- The copies of the run
/// The value that copy `j` moves.
pub open spec fn moves_at(j: nat) -> Moves {
    let x = copy_at(contract_no(j));
    if j < 2 {
        Moves {
            bounds: (num(1), num(1), 6),
            form: BlockForm::Weight,
            src: x.src,
            dst: x.dst,
            numbers: weight_nums(),
        }
    } else if j < 4 {
        Moves {
            bounds: (par(p_rows()), par(p_words()), 1),
            form: BlockForm::Words,
            src: x.src,
            dst: x.dst,
            numbers: prompt_nums(),
        }
    } else {
        Moves {
            bounds: (par(p_rows()), num(1), 2),
            form: BlockForm::Rows,
            src: x.src,
            dst: x.dst,
            numbers: block_nums(),
        }
    }
}

/// The contract of copy `j` copies that value.
proof fn lemma_moves(j: nat)
    requires
        j < 7 && j != 4 && j != 6,
    ensures
        copies_value(contract_at(contract_no(j)), moves_at(j)),
{
}

/// Its places hold it.
proof fn lemma_moved(j: nat)
    requires
        j < 7 && j != 4 && j != 6,
    ensures
        value_moved(run_unit(event_ref(j).step, event_ref(j).unit), moves_at(j)),
{
    let (k, v) = (event_ref(j).step, moves_at(j));
    let ev = run_unit(k, event_ref(j).unit);
    let a = run_args(k);
    lemma_bases(k);
    lemma_num(a, 1);
    lemma_copy_places(j);
    lemma_place_holds(j, source_place(j));
    lemma_place_holds(j + 1, written_place(j));
    assert(ev.events[0] == run_event(j)) by {
        assert(event_no(k, event_ref(j).unit) == j);
    }
    assert(entry(ev) == run_mem(j) && exit(ev) == run_mem(j + 1) && ev.args == a);
    assert(a.base[BufferId(v.src.0)] == base_at(k, v.src.0) && a.base[BufferId(v.dst.0)] == base_at(
        k,
        v.dst.0,
    ));
}

// ---------------------------------------------------------------- The round
/// What the round's ports hold: the prompt, no block before, the weight.
pub open spec fn round_ins() -> Seq<Seq<Tensor>> {
    seq![seq![tensor(prompt_nums())], seq![], seq![tensor(weight_nums())]]
}

/// The round's contract, part by part.
pub proof fn lemma_round_parts()
    ensures
        round_contract().events.len() == 1 && round_contract().items == plain(par(p_rows()))
            && round_contract().inputs.len() == 3,
        round_contract().inputs[0] == port(
            words_view(
                1,
                (par(p_rows()), par(p_words()), 1),
                BlockForm::Words,
                BlockPart::RequestPart,
            ),
            plain(par(p_words())),
        ),
        round_contract().inputs[1] == port(
            words_view(
                2,
                (par(p_rows()), par(p_before()), 2),
                BlockForm::Rows,
                BlockPart::RequestPart,
            ),
            plain(par(p_before())),
        ),
        round_contract().inputs[2] == port(
            words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
            plain(num(1)),
        ),
        round_contract().body == round_body() && round_contract().outputs.len() == 1,
        round_contract().outputs[0].view == as_written(
            words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
        ),
        round_contract().outputs[0].source == Operand::Body(2),
{
}

/// Port 0 reads the prompt.
proof fn lemma_round_prompt(m: Mem, a: Args)
    requires
        m == run_mem(4) && a == run_args(2),
    ensures
        port_tensors(
            block_codecs(),
            m,
            a,
            port(
                words_view(
                    1,
                    (par(p_rows()), par(p_words()), 1),
                    BlockForm::Words,
                    BlockPart::RequestPart,
                ),
                plain(par(p_words())),
            ),
            0,
        ) == Some(seq![tensor(prompt_nums())]),
{
    lemma_bases(2);
    lemma_place_holds(4, 5);
    assert(a.base[BufferId(1)] == base_at(2, 1));
    lemma_port(
        m,
        a,
        1,
        (par(p_rows()), par(p_words()), 1),
        1,
        BlockForm::Words,
        BlockPart::RequestPart,
        prompt_nums(),
    );
}

/// Port 1 reads nothing: no block is before.
proof fn lemma_round_before(m: Mem, a: Args)
    requires
        a == run_args(2),
    ensures
        port_tensors(
            block_codecs(),
            m,
            a,
            port(
                words_view(
                    2,
                    (par(p_rows()), par(p_before()), 2),
                    BlockForm::Rows,
                    BlockPart::RequestPart,
                ),
                plain(par(p_before())),
            ),
            0,
        ) == Some(Seq::<Tensor>::empty()),
{
    lemma_bases(2);
    lemma_port(
        m,
        a,
        2,
        (par(p_rows()), par(p_before()), 2),
        0,
        BlockForm::Rows,
        BlockPart::RequestPart,
        seq![0nat, 0nat],
    );
}

/// Port 2 reads the weight.
proof fn lemma_round_weight(m: Mem, a: Args)
    requires
        m == run_mem(4) && a == run_args(2),
    ensures
        port_tensors(
            block_codecs(),
            m,
            a,
            port(
                words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
                plain(num(1)),
            ),
            0,
        ) == Some(seq![tensor(weight_nums())]),
{
    lemma_bases(2);
    lemma_num(a, 1);
    lemma_place_holds(4, 2);
    assert(a.base[BufferId(0)] == base_at(2, 0));
    lemma_port(
        m,
        a,
        0,
        (par(p_rows()), num(1), 6),
        1,
        BlockForm::Weight,
        BlockPart::Whole,
        weight_nums(),
    );
}

/// The round has one item: its one row.
proof fn lemma_round_item()
    ensures
        item_count(run_mem(4), run_args(2), round_contract()) == 1,
{
    lemma_bases(2);
    lemma_one_item(run_mem(4), run_args(2), round_contract(), par(p_rows()));
}

/// What the round's ports hold.
proof fn lemma_round_ports()
    ensures
        item_inputs(block_codecs(), run_mem(4), run_args(2), round_contract(), 0) == Some(
            round_ins(),
        ),
        item_count(run_mem(4), run_args(2), round_contract()) == 1,
{
    let (m, a, k) = (run_mem(4), run_args(2), round_contract());
    lemma_round_item();
    lemma_round_parts();
    lemma_round_prompt(m, a);
    lemma_round_before(m, a);
    lemma_round_weight(m, a);
    lemma_three_ports(
        block_codecs(),
        m,
        a,
        k,
        seq![tensor(prompt_nums())],
        seq![],
        seq![tensor(weight_nums())],
    );
}

/// The ids, as the first op gives them.
proof fn lemma_round_did_ids(ev: UnitEvent)
    requires
        ev == run_unit(2, 0),
    ensures
        body_did(block_semantics(), round_contract(), ev, round_ins(), 0),
{
    reveal(block_policy);
    reveal(body_did);
    lemma_round_ids();
    assert(body_ins(round_contract(), ev, round_ins(), 0, 0) =~= seq![
        seq![tensor(prompt_nums())],
        seq![],
    ]);
    assert(tensor(ids_nums()).len() == 3) by {
        reveal(tensor);
    }
    reveal_with_fuel(sum_words, 1);
}

/// The logits, as the second gives them.
proof fn lemma_round_did_logits(ev: UnitEvent)
    requires
        ev == run_unit(2, 0),
    ensures
        body_did(block_semantics(), round_contract(), ev, round_ins(), 1),
{
    reveal(block_policy);
    reveal(body_did);
    lemma_round_logits();
    assert(body_ins(round_contract(), ev, round_ins(), 0, 1) =~= seq![
        seq![tensor(ids_nums())],
        seq![tensor(weight_nums())],
    ]);
    assert(tensor(logit_nums()).len() == 6) by {
        reveal(tensor);
    }
    reveal_with_fuel(sum_words, 1);
}

/// The block, as the third gives it.
proof fn lemma_round_did_block(ev: UnitEvent)
    requires
        ev == run_unit(2, 0),
    ensures
        body_did(block_semantics(), round_contract(), ev, round_ins(), 2),
{
    reveal(block_policy);
    reveal(body_did);
    lemma_round_block();
    assert(body_ins(round_contract(), ev, round_ins(), 0, 2) =~= seq![
        seq![tensor(logit_nums())],
        seq![tensor(ids_nums())],
    ]);
    assert(tensor(block_nums()).len() == 2) by {
        reveal(tensor);
    }
    reveal_with_fuel(sum_words, 1);
}

/// The round stored its block.
proof fn lemma_round_stored(o: Output)
    requires
        o.view == as_written(
            words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
        ),
    ensures
        output_stored(block_codecs(), run_mem(5), run_args(2), o, 0, seq![tensor(block_nums())]),
{
    let a = run_args(2);
    lemma_bases(2);
    lemma_num(a, 1);
    lemma_place_holds(5, 6);
    assert(a.base[BufferId(2)] == base_at(2, 2));
    lemma_stored(
        run_mem(5),
        a,
        2,
        (par(p_rows()), num(1), 2),
        BlockForm::Rows,
        BlockPart::RequestPart,
        block_nums(),
        o,
    );
}

/// The round computed its three values and stored the block.
proof fn lemma_round_did()
    ensures
        body_did(block_semantics(), round_contract(), run_unit(2, 0), round_ins(), 0),
        body_did(block_semantics(), round_contract(), run_unit(2, 0), round_ins(), 1),
        body_did(block_semantics(), round_contract(), run_unit(2, 0), round_ins(), 2),
        output_stored(
            block_codecs(),
            run_mem(5),
            run_args(2),
            round_contract().outputs[0],
            0,
            seq![run_unit(2, 0).body_values[(0int, 2int)]],
        ),
{
    let ev = run_unit(2, 0);
    lemma_round_parts();
    lemma_round_did_ids(ev);
    lemma_round_did_logits(ev);
    lemma_round_did_block(ev);
    lemma_round_stored(round_contract().outputs[0]);
}

/// The round's unit starts from the memory before its event and leaves the one behind it.
proof fn lemma_round_memories()
    ensures
        entry(run_unit(2, 0)) == run_mem(4) && exit(run_unit(2, 0)) == run_mem(5) && run_unit(
            2,
            0,
        ).args == run_args(2),
{
    assert(run_unit(2, 0).events[0] == run_event(4));
}

/// Its body has three nodes, and its one output is the last of them.
proof fn lemma_round_nodes()
    ensures
        round_contract().body.len() == 3 && round_contract().outputs.len() == 1
            && round_contract().outputs[0].source == Operand::Body(2),
{
    lemma_round_parts();
}

/// So its item is right.
proof fn lemma_round_right()
    ensures
        one_right(round_contract(), block_semantics(), run_unit(2, 0)),
{
    lemma_round_memories();
    lemma_round_nodes();
    lemma_round_ports();
    lemma_round_did();
    lemma_computed(round_contract(), block_semantics(), run_unit(2, 0), round_ins());
}

/// **The round's kernel met its contract**, and its item did not fault.
proof fn lemma_round_met()
    ensures
        meets(round_contract(), block_semantics(), run_unit(2, 0)),
        no_item_faulted(block_codecs(), round_contract(), run_unit(2, 0)),
{
    assert(run_unit(2, 0).events[0] == run_event(4));
    lemma_event_met(4);
    lemma_round_parts();
    lemma_round_right();
    lemma_one_met(round_contract(), block_semantics(), run_unit(2, 0));
    let (c, ev) = (round_contract(), run_unit(2, 0));
    assert(item_count(entry(ev), ev.args, c) == 1 && item_ok(block_semantics(), c, ev, 0)) by {
        reveal(one_right);
    }
    lemma_right_item(block_semantics(), c, ev, 0);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, c) implies !#[trigger] item_faulted(
        block_codecs(),
        c,
        ev,
        i,
    ) by {
        assert(i == 0);
    }
}

// ---------------------------------------------------------------- Every unit
/// Event `j` stayed in its contract event.
proof fn lemma_event_met(j: nat)
    requires
        j < 7,
    ensures
        event_ok(contract_at(contract_no(j)).events[0], run_args(event_ref(j).step), run_event(j)),
{
    lemma_op_in_contract(j as int);
    lemma_op(j as int);
    lemma_event(j);
    lemma_unit_contract(j);
}

/// The host's read met its contract: one item of nothing.
proof fn lemma_read_met()
    ensures
        meets(read_contract(), block_semantics(), run_unit(2, 2)),
{
    let (k, ev) = (read_contract(), run_unit(2, 2));
    assert(ev.events[0] == run_event(6));
    lemma_event_met(6);
    assert forall|i: int| 0 <= i < item_count(entry(ev), ev.args, k) implies #[trigger] item_ok(
        block_semantics(),
        k,
        ev,
        i,
    ) && copies_exact(block_codecs(), k, ev, i) by {}
}

/// **The unit of event `j` met its contract**, and no item of it that computes faulted.
pub proof fn lemma_unit_met(j: nat)
    requires
        j < 7,
    ensures
        meets(
            contract_at(contract_no(j)),
            block_semantics(),
            run_unit(event_ref(j).step, event_ref(j).unit),
        ),
        no_item_faulted(
            block_codecs(),
            contract_at(contract_no(j)),
            run_unit(event_ref(j).step, event_ref(j).unit),
        ),
{
    if j == 4 {
        lemma_round_met();
    } else if j == 6 {
        lemma_read_met();
    } else {
        let ev = run_unit(event_ref(j).step, event_ref(j).unit);
        lemma_moves(j);
        lemma_moved(j);
        lemma_event_met(j);
        lemma_contract(contract_no(j));
        assert(ev.events[0] == run_event(j)) by {
            assert(event_no(event_ref(j).step, event_ref(j).unit) == j);
        }
        lemma_copy_met(contract_at(contract_no(j)), ev, moves_at(j));
    }
}

/// **The rows about values**: what the GPU's kernels computed, and what the engine's own units did;
/// and no value of the run faulted.
pub proof fn lemma_all_met()
    ensures
        kernel_units_ok(block_semantics(), block_d(), block_run()),
        host_built_ok(block_semantics(), block_d(), block_run()),
        forall|k: int, u: int|
            0 <= k < block_run().invocations.len() && 0 <= u
                < block_run().invocations[k].units.len() ==> meets(
                contract_of(block_d(), block_run().invocations[k].plan, u),
                block_semantics(),
                #[trigger] block_run().invocations[k].units[u],
            ),
        run_faults(block_codecs(), block_d(), block_run()) == ISet::<ValueId>::empty(),
{
    let (d, r) = (block_d(), block_run());
    lemma_in_events();
    lemma_records();
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets(
        contract_of(d, r.invocations[k].plan, u),
        block_semantics(),
        #[trigger] r.invocations[k].units[u],
    ) && no_item_faulted(
        block_codecs(),
        contract_of(d, r.invocations[k].plan, u),
        r.invocations[k].units[u],
    ) && numbers_stay(
        block_semantics(),
        contract_of(d, r.invocations[k].plan, u),
        r.invocations[k].units[u],
    ) by {
        assert(r.invocations[k] == run_invocation(k as nat));
        assert(run_invocation(k as nat).units[u] == run_unit(k as nat, u as nat));
        let j = lemma_in_run(k, u, 0);
        lemma_unit_contract(j);
        lemma_unit_met(j);
        coral_theorems::execution::run::run_miss::lemma_unfaulted_numbers(
            block_semantics(),
            contract_of(d, r.invocations[k].plan, u),
            r.invocations[k].units[u],
        );
    }
    coral_theorems::execution::run::run_miss::lemma_all_meet_units(block_semantics(), d, r);
    lemma_no_faults(block_codecs(), d, r);
}

} // verus!
