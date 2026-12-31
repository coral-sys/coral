//! **When a unit of one item meets its contract**: one that computed three values from three ports
//! and stored the last. About any contract: nothing here names the deployment or the run, since a
//! proof pays for each constant that its file can reach.
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The inputs of an item, from the values of its three ports.
pub proof fn lemma_three_ports(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    k: KernelContract,
    x: Seq<Tensor>,
    y: Seq<Tensor>,
    z: Seq<Tensor>,
)
    requires
        k.inputs.len() == 3,
        port_tensors(cx, m, args, k.inputs[0], 0) == Some(x),
        port_tensors(cx, m, args, k.inputs[1], 0) == Some(y),
        port_tensors(cx, m, args, k.inputs[2], 0) == Some(z),
    ensures
        item_inputs(cx, m, args, k, 0) == Some(seq![x, y, z]),
{
    let ins = seq![x, y, z];
    assert forall|p: int| 0 <= p < 3 implies #[trigger] port_tensors(cx, m, args, k.inputs[p], 0)
        == Some(ins[p]) by {
        assert(p == 0 || p == 1 || p == 2);
    }
    assert(item_inputs(cx, m, args, k, 0)->0 =~= ins);
}

/// **The unit has one item, and it is right**: its outputs are what its inputs give, and what it
/// copies it copies exactly.
#[verifier::opaque]
pub open spec fn one_right(k: KernelContract, sem: Sem, ev: UnitEvent) -> bool {
    item_count(entry(ev), ev.args, k) == 1 && item_ok(sem, k, ev, 0) && copies_exact(
        sem.codecs,
        k,
        ev,
        0,
    )
}

/// It from its three parts.
pub proof fn lemma_one_right(k: KernelContract, sem: Sem, ev: UnitEvent)
    requires
        item_count(entry(ev), ev.args, k) == 1,
        item_ok(sem, k, ev, 0),
        copies_exact(sem.codecs, k, ev, 0),
    ensures
        one_right(k, sem, ev),
{
    reveal(one_right);
}

/// **Such a unit met its contract**, if its one event stayed in its bytes.
pub proof fn lemma_one_met(k: KernelContract, sem: Sem, ev: UnitEvent)
    requires
        ev.events.len() == 1 && k.events.len() == 1 && event_ok(k.events[0], ev.args, ev.events[0]),
        one_right(k, sem, ev),
    ensures
        meets(k, sem, ev),
{
    reveal(one_right);
}

/// Body value `b` of the one item has its declared length, and its op relates it to its operands.
#[verifier::opaque]
pub open spec fn body_did(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    b: int,
) -> bool {
    &&& ev.body_values.contains_key((0int, b)) && body_len(entry(ev), ev.args, k, 0, b) == Some(
        ev.body_values[(0int, b)].len() as int,
    )
    &&& (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, 0, b), ev.body_values[(0int, b)])
}

/// The one item of a unit that computed its three values and stored the last is correct.
proof fn lemma_computed_item(k: KernelContract, sem: Sem, ev: UnitEvent, ins: Seq<Seq<Tensor>>)
    requires
        item_inputs(sem.codecs, entry(ev), ev.args, k, 0) == Some(ins),
        k.body.len() == 3 && body_did(sem, k, ev, ins, 0) && body_did(sem, k, ev, ins, 1)
            && body_did(sem, k, ev, ins, 2),
        k.outputs.len() == 1 && k.outputs[0].source == Operand::Body(2),
        output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            k.outputs[0],
            0,
            seq![ev.body_values[(0int, 2int)]],
        ),
    ensures
        item_ok(sem, k, ev, 0),
{
    assert forall|b: int| 0 <= b < k.body.len() implies #[trigger] ev.body_values.contains_key(
        (0int, b),
    ) && body_len(entry(ev), ev.args, k, 0, b) == Some(ev.body_values[(0int, b)].len() as int) && (
    sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, 0, b), ev.body_values[(0int, b)]) by {
        assert(b == 0 || b == 1 || b == 2);
        assert(body_did(sem, k, ev, ins, b));
        reveal(body_did);
    }
    assert(operand_vals(k, ev, ins, 0, k.outputs[0].source) =~= seq![ev.body_values[(0int, 2int)]]);
}

/// **The item of a unit that computed its three values and stored the last is right.**
pub proof fn lemma_computed(k: KernelContract, sem: Sem, ev: UnitEvent, ins: Seq<Seq<Tensor>>)
    requires
        item_count(entry(ev), ev.args, k) == 1 && item_inputs(sem.codecs, entry(ev), ev.args, k, 0)
            == Some(ins),
        k.body.len() == 3 && body_did(sem, k, ev, ins, 0) && body_did(sem, k, ev, ins, 1)
            && body_did(sem, k, ev, ins, 2),
        k.outputs.len() == 1 && k.outputs[0].source == Operand::Body(2),
        output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            k.outputs[0],
            0,
            seq![ev.body_values[(0int, 2int)]],
        ),
    ensures
        one_right(k, sem, ev),
{
    lemma_computed_item(k, sem, ev, ins);
    assert(copies_exact(sem.codecs, k, ev, 0));
    lemma_one_right(k, sem, ev);
}

} // verus!
