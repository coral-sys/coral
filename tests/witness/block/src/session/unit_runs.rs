//! **Each unit of the run did what its contract says**: the six copies, the two rounds and the two
//! reads, each about its own contract at the run's own memory. `units` ties the contracts to the
//! deployment.
//!
//! | Event | Contract | Value | Its numbers |
//! |---|---|---|---|
//! | 0, 1 | 5, 6 | the weight | 1, 0, 0, 0, 2, 0 |
//! | 2, 3 | 0, 1 | the prompt | 1 |
//! | 4 / 7 | 2 | the round's block, from the prompt, the weight and (record 3) the block before | 2, 1 / 0, 1 |
//! | 5 / 8 | 3 | the block, to the outbox | 2, 1 / 0, 1 |
//! | 6 / 9 | 4 | none: the host's read computes nothing | |
//!
//! What a round computed is `body_of`. That the ops relate it is the premise `kernel_computes`,
//! which `ops` shows of the deployment's op rows.
#[cfg(verus_keep_ghost)]
use {
    crate::bytes::{is_num, lemma_num, lemma_param_term_value, at_first_buffer_part},
    crate::meets::{
        copies_value, lemma_copy_right, lemma_one_item, lemma_round_parts, value_moved, Moves,
    },
    crate::model::{block_codecs, block_semantics},
    crate::plans::*,
    crate::run::{prompt_nums, real_byte, tensor, weight_nums},
    crate::unit_met::*,
    crate::values::*,
    super::run::*,
    super::untainted::*,
    super::world::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The values
/// The numbers of the block that round `k` leaves.
pub open spec fn round_nums(k: nat) -> Seq<nat> {
    if k == 2 {
        seq![2, 1]
    } else {
        seq![0, 1]
    }
}

/// The prompt's word, as the run's client gave it.
pub open spec fn prompt_value() -> Tensor {
    run_ingress()[value_at(1, 0)]
}

/// The weight, as the checkpoint gave it.
pub open spec fn weight_value() -> Tensor {
    run_weights()[node(2)]
}

/// The block that round `k` starts from. The first has none.
pub open spec fn before_of(k: nat) -> Seq<Tensor> {
    if k == 3 {
        seq![block_of(2)]
    } else {
        seq![]
    }
}

/// The numbers are the values.
pub proof fn lemma_values(k: nat)
    ensures
        tensor(prompt_nums()) == prompt_value() && tensor(weight_nums()) == weight_value(),
        k == 2 || k == 3 ==> tensor(round_nums(k)) == block_of(k),
        forall|e: int| 0 <= e < 6 ==> #[trigger] weight_nums()[e] <= 2,
        forall|e: int| 0 <= e < 1 ==> #[trigger] prompt_nums()[e] <= 2,
        forall|e: int| 0 <= e < 2 ==> #[trigger] round_nums(k)[e] <= 2,
{
    assert(tensor(prompt_nums()) =~= prompt_value());
    assert(tensor(weight_nums()) =~= weight_value());
    if k == 2 || k == 3 {
        assert(tensor(round_nums(k)) =~= block_of(k));
    }
}

/// What the three ops say of round `k`'s values.
pub open spec fn ops_relate(sem: Sem, k: nat) -> bool {
    &&& (sem.policy.rel)(OpId(1), seq![seq![prompt_value()], before_of(k)], ids_of(k))
    &&& (sem.policy.rel)(OpId(3), seq![seq![ids_of(k)], seq![weight_value()]], logits_of(k))
    &&& (sem.policy.rel)(OpId(4), seq![seq![logits_of(k)], seq![ids_of(k)]], block_of(k))
}

/// **What the ops say of the kernel's three values, in both rounds**, at the deployment's number
/// formats.
pub open spec fn kernel_computes(sem: Sem) -> bool {
    sem.codecs == block_codecs() && forall|k: nat|
        k == 2 || k == 3 ==> #[trigger] ops_relate(sem, k)
}

// ---------------------------------------------------------------- What the slots hold
/// Slot `s` holds the numbers `ns` before event `i`, byte for byte.
pub open spec fn slot_has(i: nat, s: nat, form: BlockForm, ns: Seq<nat>) -> bool {
    &&& is_slot(s) && slot_size(s) == 4 * ns.len()
    &&& forall|e: int, b: int|
        0 <= e < ns.len() && 0 <= b < 4 ==> #[trigger] number_bytes(form, ns[e])[b] == held_byte(
            i,
            s,
            (4 * e + b) as nat,
        )
}

/// So memory holds them there.
proof fn lemma_slot_holds(i: nat, s: nat, form: BlockForm, ns: Seq<nat>)
    requires
        slot_has(i, s, form, ns),
    ensures
        holds_nums(run_mem(i), slot_addr(s), form, ns),
{
    reveal(holds_nums);
    let (a, m) = (slot_addr(s), run_mem(i));
    assert forall|e: int, b: int| 0 <= e < ns.len() && 0 <= b < 4 implies m.bytes.contains_key(
        #[trigger] addr_plus(addr_plus(a, 4 * e), b),
    ) && m.bytes[addr_plus(addr_plus(a, 4 * e), b)] == number_bytes(form, ns[e])[b] by {
        assert(addr_plus(addr_plus(a, 4 * e), b) == addr_plus(a, 4 * e + b));
        lemma_slot_byte(i, s, (4 * e + b) as nat);
    }
}

/// The weight is in its source, in the staging slot after the fill, and in W after the upload.
proof fn lemma_weight_there(i: nat, s: nat)
    requires
        s == 38 || s == 35 && i > 0 || s == 18 && i > 1,
    ensures
        holds_nums(run_mem(i), slot_addr(s), BlockForm::Weight, weight_nums()),
{
    let ns = weight_nums();
    assert forall|e: int, b: int| 0 <= e < ns.len() && 0 <= b < 4 implies #[trigger] number_bytes(
        BlockForm::Weight,
        ns[e],
    )[b] == held_byte(i, s, (4 * e + b) as nat) by {
        assert(number_bytes(BlockForm::Weight, ns[e])[b] == real_byte(ns[e], b));
        assert(held_byte(i, s, (4 * e + b) as nat) == weight_byte((4 * e + b) as nat));
        assert(e == 0 || e == 1 || e == 2 || e == 3 || e == 4 || e == 5);
    }
    lemma_slot_holds(i, s, BlockForm::Weight, ns);
}

/// The prompt is in the inbox, in the staging slot after the fill, and in P after the upload.
proof fn lemma_prompt_there(i: nat, s: nat)
    requires
        s == 39 || s == 32 && i > 2 || s == 16 && i > 3,
    ensures
        holds_nums(run_mem(i), slot_addr(s), BlockForm::Words, prompt_nums()),
{
    lemma_slot_holds(i, s, BlockForm::Words, prompt_nums());
}

/// The block of round `k` is in B from the round on, until the next round writes its own, and in
/// the round's outbox after the copy.
proof fn lemma_block_there(i: nat, s: nat, k: nat)
    requires
        k == 2 && (s == 17 && 4 < i <= 7 || s == 33 && i > 5) || k == 3 && (s == 17 && i > 7 || s
            == 34 && i > 8),
    ensures
        holds_nums(run_mem(i), slot_addr(s), BlockForm::Rows, round_nums(k)),
{
    let ns = round_nums(k);
    assert forall|e: int, b: int| 0 <= e < ns.len() && 0 <= b < 4 implies #[trigger] number_bytes(
        BlockForm::Rows,
        ns[e],
    )[b] == held_byte(i, s, (4 * e + b) as nat) by {
        assert(held_byte(i, s, (4 * e + b) as nat) == block_byte(k, (4 * e + b) as nat));
        assert(e == 0 || e == 1);
    }
    lemma_slot_holds(i, s, BlockForm::Rows, ns);
}

/// Record `k`'s numbers as the contracts' terms read them, and where its buffers are.
proof fn lemma_args(k: nat)
    requires
        k < 4,
    ensures
        forall|b: nat|
            #![trigger run_args(k).base[BufferId(b)]]
            #![trigger run_args(k).base.contains_key(BufferId(b))]
            b < n_buffers(k) ==> run_args(k).base.contains_key(BufferId(b)) && run_args(
                k,
            ).base[BufferId(b)] == slot_addr(slot_at(k, b)),
        is_num(run_args(k), num(1), 1),
        at_first_buffer_part(run_args(k), BlockPart::Whole),
        k > 0 ==> is_num(run_args(k), par(p_rows()), 1) && is_num(run_args(k), par(p_words()), 1),
        k > 0 ==> is_num(
            run_args(k),
            par(p_before()),
            if k == 3 {
                1
            } else {
                0
            },
        ),
        k > 0 ==> at_first_buffer_part(run_args(k), BlockPart::RequestPart) && at_first_buffer_part(
            run_args(k),
            BlockPart::Moved,
        ),
{
    let a = run_args(k);
    lemma_run_args(k);
    lemma_num(a, 1);
    if k > 0 {
        lemma_param_term_value(a, p_rows());
        lemma_param_term_value(a, p_words());
        lemma_param_term_value(a, p_before());
    }
}

/// Unit `u` of record `k` in the run: one event, from its memory to the next.
pub proof fn lemma_unit_ends(k: nat, u: nat)
    requires
        k < n_records() && u < n_units(k),
    ensures
        event_at(k, u) < n_events() && record_of(event_at(k, u)) == k && unit_of(event_at(k, u))
            == u,
        run_unit(k, u).args == run_args(k) && run_unit(k, u).body_values == body_of(k, u),
        run_unit(k, u).events.len() == 1 && run_unit(k, u).events[0] == step_event(event_at(k, u)),
        entry(run_unit(k, u)) == run_mem(event_at(k, u)) && exit(run_unit(k, u)) == run_mem(
            event_at(k, u) + 1,
        ),
{
    lemma_unit_at(k, u);
    lemma_run_unit(k, u);
}

// ---------------------------------------------------------------- The copies
/// The value that the copy of contract `c` moves, where the block's numbers are `ns`.
pub open spec fn moves_of(c: nat, ns: Seq<nat>) -> Moves {
    let x = copy_at(c);
    if c >= 5 {
        Moves {
            bounds: (num(1), num(1), 6),
            form: BlockForm::Weight,
            src: x.src,
            dst: x.dst,
            numbers: weight_nums(),
        }
    } else if c < 2 {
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
            numbers: ns,
        }
    }
}

/// The one item of a contract without ops is right whatever the ops mean.
proof fn lemma_no_ops(c: KernelContract, s: Sem, t: Sem, ev: UnitEvent)
    requires
        c.body.len() == 0 && s.codecs == t.codecs,
        one_right(c, s, ev),
    ensures
        one_right(c, t, ev),
{
    reveal(one_right);
}

/// Unit `u` of record `k` is the copy of contract `c`.
pub open spec fn is_copy(c: nat, k: nat, u: nat) -> bool {
    k == 0 && u < 2 && c == 5 + u || k == 1 && u < 2 && c == u || (k == 2 || k == 3) && u == 1 && c
        == 3
}

/// The contract copies that value.
proof fn lemma_copies(c: nat, ns: Seq<nat>)
    requires
        c < 7 && c != 2 && c != 4,
    ensures
        copies_value(contract_at(c), moves_of(c, ns)),
{
}

/// The weight is where the load's two copies say.
proof fn lemma_weight_moved(u: nat)
    requires
        u < 2,
    ensures
        value_moved(run_unit(0, u), moves_of(5 + u, round_nums(0))),
{
    lemma_unit_ends(0, u);
    lemma_args(0);
    lemma_values(0);
    lemma_weight_there(u, slot_at(0, (3 + u) as nat));
    lemma_weight_there(
        u + 1,
        if u == 0 {
            35
        } else {
            18
        },
    );
}

/// And so is the prompt.
proof fn lemma_prompt_moved(u: nat)
    requires
        u < 2,
    ensures
        value_moved(run_unit(1, u), moves_of(u, round_nums(1))),
{
    lemma_unit_ends(1, u);
    lemma_args(1);
    lemma_values(1);
    lemma_prompt_there(2 + u, slot_at(1, (3 + u) as nat));
    lemma_prompt_there(
        3 + u,
        if u == 0 {
            32
        } else {
            16
        },
    );
}

/// And a round's block.
proof fn lemma_block_moved(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        value_moved(run_unit(k, 1), moves_of(3, round_nums(k))),
{
    let j = event_at(k, 1);
    lemma_unit_ends(k, 1);
    lemma_args(k);
    lemma_values(k);
    lemma_block_there(j, 17, k);
    lemma_block_there(j + 1, outbox_of(k), k);
}

/// **A copy of the run met its contract.**
pub proof fn lemma_copy(sem: Sem, c: nat, k: nat, u: nat)
    requires
        sem.codecs == block_codecs() && is_copy(c, k, u),
        event_ok(contract_at(c).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(contract_at(c), sem, run_unit(k, u)),
{
    let ev = run_unit(k, u);
    lemma_unit_ends(k, u);
    lemma_copies(c, round_nums(k));
    if k == 0 {
        lemma_weight_moved(u);
    } else if k == 1 {
        lemma_prompt_moved(u);
    } else {
        lemma_block_moved(k);
    }
    lemma_copy_right(contract_at(c), ev, moves_of(c, round_nums(k)));
    lemma_no_ops(contract_at(c), block_semantics(), sem, ev);
    lemma_one_met(contract_at(c), sem, ev);
}

// ---------------------------------------------------------------- The rounds
/// What the ports of round `k` hold: the prompt, the block before if there is one, the weight.
pub open spec fn round_ins(k: nat) -> Seq<Seq<Tensor>> {
    seq![seq![prompt_value()], before_of(k), seq![weight_value()]]
}

/// Port 0 reads the prompt.
proof fn lemma_port_prompt(p: Port, k: nat)
    requires
        k == 2 || k == 3,
        p == port(
            words_view(
                1,
                (par(p_rows()), par(p_words()), 1),
                BlockForm::Words,
                BlockPart::RequestPart,
            ),
            plain(par(p_words())),
        ),
    ensures
        port_tensors(block_codecs(), run_mem(event_at(k, 0)), run_args(k), p, 0) == Some(
            seq![prompt_value()],
        ),
{
    let (j, a) = (event_at(k, 0), run_args(k));
    lemma_args(k);
    lemma_values(k);
    lemma_prompt_there(j, 16);
    lemma_port(
        run_mem(j),
        a,
        1,
        (par(p_rows()), par(p_words()), 1),
        1,
        BlockForm::Words,
        BlockPart::RequestPart,
        prompt_nums(),
    );
}

/// Port 1 reads the block that the first round left, and in the first round nothing.
proof fn lemma_port_before(p: Port, k: nat)
    requires
        k == 2 || k == 3,
        p == port(
            words_view(
                2,
                (par(p_rows()), par(p_before()), 2),
                BlockForm::Rows,
                BlockPart::RequestPart,
            ),
            plain(par(p_before())),
        ),
    ensures
        port_tensors(block_codecs(), run_mem(event_at(k, 0)), run_args(k), p, 0) == Some(
            before_of(k),
        ),
{
    let (j, a) = (event_at(k, 0), run_args(k));
    lemma_args(k);
    lemma_values(2);
    if k == 3 {
        lemma_block_there(j, 17, 2);
    }
    lemma_port(
        run_mem(j),
        a,
        2,
        (par(p_rows()), par(p_before()), 2),
        k - 2,
        BlockForm::Rows,
        BlockPart::RequestPart,
        round_nums(2),
    );
}

/// Port 2's view fits the arguments: one row, one member.
proof fn lemma_weight_view(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        view_at(run_args(k), 0, (par(p_rows()), num(1), 6), 1, BlockPart::Whole),
{
    lemma_args(k);
}

/// The weight is in the buffer that port 2 names.
proof fn lemma_weight_held(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        holds_nums(
            run_mem(event_at(k, 0)),
            run_args(k).base[BufferId(0)],
            BlockForm::Weight,
            weight_nums(),
        ),
{
    lemma_args(k);
    lemma_weight_there(event_at(k, 0), 18);
}

/// A port like port 2 reads the tensor of the six numbers that are there, whatever they are.
proof fn lemma_six_read(m: Mem, a: Args, ns: Seq<nat>)
    requires
        view_at(a, 0, (par(p_rows()), num(1), 6), 1, BlockPart::Whole),
        holds_nums(m, a.base[BufferId(0)], BlockForm::Weight, ns),
        ns.len() == 6,
        forall|e: int| 0 <= e < 6 ==> #[trigger] ns[e] <= 2,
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
        ) == Some(seq![tensor(ns)]),
{
    lemma_port(m, a, 0, (par(p_rows()), num(1), 6), 1, BlockForm::Weight, BlockPart::Whole, ns);
}

/// The weight's six numbers, and the tensor they make.
proof fn lemma_weight_six()
    ensures
        weight_nums().len() == 6,
        forall|e: int| 0 <= e < 6 ==> #[trigger] weight_nums()[e] <= 2,
        tensor(weight_nums()) == weight_value(),
{
    lemma_values(0);
}

/// The weight as port 2 reads it in round `k`.
proof fn lemma_weight_read(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        port_tensors(
            block_codecs(),
            run_mem(event_at(k, 0)),
            run_args(k),
            port(
                words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
                plain(num(1)),
            ),
            0,
        ) == Some(seq![tensor(weight_nums())]),
{
    lemma_weight_view(k);
    lemma_weight_held(k);
    lemma_weight_six();
    lemma_six_read(run_mem(event_at(k, 0)), run_args(k), weight_nums());
}

/// Port 2 reads the weight.
proof fn lemma_port_weight(p: Port, k: nat)
    requires
        k == 2 || k == 3,
        p == port(
            words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
            plain(num(1)),
        ),
    ensures
        port_tensors(block_codecs(), run_mem(event_at(k, 0)), run_args(k), p, 0) == Some(
            seq![weight_value()],
        ),
{
    lemma_weight_read(k);
    lemma_weight_six();
}

/// The round has one item, and reads these.
proof fn lemma_round_ports(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        item_inputs(block_codecs(), run_mem(event_at(k, 0)), run_args(k), round_contract(), 0)
            == Some(round_ins(k)),
        item_count(run_mem(event_at(k, 0)), run_args(k), round_contract()) == 1,
{
    let (m, a, c) = (run_mem(event_at(k, 0)), run_args(k), round_contract());
    lemma_args(k);
    lemma_round_parts();
    lemma_one_item(m, a, c, par(p_rows()));
    lemma_port_prompt(c.inputs[0], k);
    lemma_port_before(c.inputs[1], k);
    lemma_port_weight(c.inputs[2], k);
    lemma_three_ports(
        block_codecs(),
        m,
        a,
        c,
        seq![prompt_value()],
        before_of(k),
        seq![weight_value()],
    );
}

/// Body value `b` is what its op gives for `xs`, and has its `n` numbers.
proof fn lemma_did(
    sem: Sem,
    c: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    b: int,
    n: int,
    xs: Seq<Seq<Tensor>>,
)
    requires
        ev.body_values.contains_key((0int, b)) && ev.body_values[(0int, b)].len() == n
            && c.body[b].len == plain(num(n)),
        body_ins(c, ev, ins, 0, b) == xs && (sem.policy.rel)(
            c.body[b].op,
            xs,
            ev.body_values[(0int, b)],
        ),
    ensures
        body_did(sem, c, ev, ins, b),
{
    reveal(body_did);
    reveal_with_fuel(sum_words, 1);
}

/// The round computed its three values.
proof fn lemma_round_did(sem: Sem, c: KernelContract, k: nat)
    requires
        k == 2 || k == 3,
        c.body == round_body(),
        ops_relate(sem, k),
    ensures
        body_did(sem, c, run_unit(k, 0), round_ins(k), 0),
        body_did(sem, c, run_unit(k, 0), round_ins(k), 1),
        body_did(sem, c, run_unit(k, 0), round_ins(k), 2),
{
    let (ev, ins) = (run_unit(k, 0), round_ins(k));
    lemma_unit_ends(k, 0);
    let (x0, x1, x2) = (
        seq![seq![prompt_value()], before_of(k)],
        seq![seq![ids_of(k)], seq![weight_value()]],
        seq![seq![logits_of(k)], seq![ids_of(k)]],
    );
    assert(body_ins(c, ev, ins, 0, 0) =~= x0);
    assert(body_ins(c, ev, ins, 0, 1) =~= x1);
    assert(body_ins(c, ev, ins, 0, 2) =~= x2);
    lemma_did(sem, c, ev, ins, 0, 3, x0);
    lemma_did(sem, c, ev, ins, 1, 6, x1);
    lemma_did(sem, c, ev, ins, 2, 2, x2);
}

/// It left its block in B.
proof fn lemma_round_stored(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        output_stored(
            block_codecs(),
            run_mem(event_at(k, 0) + 1),
            run_args(k),
            round_contract().outputs[0],
            0,
            seq![block_of(k)],
        ),
{
    let (j, a) = (event_at(k, 0), run_args(k));
    lemma_args(k);
    lemma_values(k);
    lemma_round_parts();
    lemma_block_there(j + 1, 17, k);
    lemma_stored(
        run_mem(j + 1),
        a,
        2,
        (par(p_rows()), num(1), 2),
        BlockForm::Rows,
        BlockPart::RequestPart,
        round_nums(k),
        round_contract().outputs[0],
    );
}

/// **A round of the run met its contract.**
pub proof fn lemma_round(sem: Sem, k: nat)
    requires
        kernel_computes(sem),
        k == 2 || k == 3,
        event_ok(round_contract().events[0], run_args(k), step_event(event_at(k, 0))),
    ensures
        meets(round_contract(), sem, run_unit(k, 0)),
        no_item_faulted(sem.codecs, round_contract(), run_unit(k, 0)),
{
    let (c, ev) = (round_contract(), run_unit(k, 0));
    assert(ops_relate(sem, k));
    lemma_unit_ends(k, 0);
    lemma_round_parts();
    lemma_round_ports(k);
    lemma_round_did(sem, c, k);
    lemma_round_stored(k);
    lemma_computed(c, sem, ev, round_ins(k));
    lemma_one_met(c, sem, ev);
    assert(item_count(entry(ev), ev.args, c) == 1 && item_ok(sem, c, ev, 0)) by {
        reveal(one_right);
    }
    lemma_right_item(sem, c, ev, 0);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, c) implies !#[trigger] item_faulted(
        sem.codecs,
        c,
        ev,
        i,
    ) by {
        assert(i == 0);
    }
}

// ---------------------------------------------------------------- The reads
/// The two reads of the outbox: no port, no output.
pub proof fn lemma_reads(sem: Sem, k: nat)
    requires
        k == 2 || k == 3,
        event_ok(read_contract().events[0], run_args(k), step_event(event_at(k, 2))),
    ensures
        meets(read_contract(), sem, run_unit(k, 2)),
{
    let (c, ev) = (read_contract(), run_unit(k, 2));
    lemma_unit_ends(k, 2);
    assert forall|i: int| 0 <= i < item_count(entry(ev), ev.args, c) implies #[trigger] item_ok(
        sem,
        c,
        ev,
        i,
    ) && copies_exact(sem.codecs, c, ev, i) by {}
}

} // verus!
