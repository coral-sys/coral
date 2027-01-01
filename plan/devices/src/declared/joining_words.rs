//! **The buffers that a joined contract goes by** ([`lemma_behind_goes_by`]): those of its parts,
//! and those that only a fact names which it asks for. A read that is cut where the step
//! begins is such a case: how many members were there, and in blocks how long a request is, are
//! words of the host that no port of the part has.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_true::{lemma_kept, lemma_rows_sized};
#[cfg(verus_keep_ghost)]
use super::joined::*;
#[cfg(verus_keep_ghost)]
use super::joining_next::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_up_to_reader_form;
use vstd::prelude::*;

verus! {

/// A fact that `k` asks for behind `a` is one that the two ask for: `a` may ask for it too, and
/// then it stands among those of `a`.
pub(super) proof fn lemma_still_loads(
    a: KernelContract,
    k: KernelContract,
    f: MemAssert,
    b: BufferId,
)
    requires
        still_asked(a, k, f) && fact_loads(f, b),
    ensures
        asks(behind(a, k), b),
{
    let (all, own) = (event(behind(a, k)).int_pre, event(a).int_pre);
    assert(all == own + kept_asks(a, k));
    if asks_it(a, f) {
        let i = choose|i: int| 0 <= i < own.len() && #[trigger] own[i] == f;
        assert(fact_loads(all[i], b));
    } else {
        let (asks, keep) = (event(k).int_pre, |g: MemAssert| !leaves_it(a, g) && !asks_it(a, g));
        let j = choose|j: int| 0 <= j < asks.len() && asks[j] == f;
        lemma_kept(asks, keep, asks.len(), j);
        let i = choose|i: int| 0 <= i < kept_asks(a, k).len() && kept_asks(a, k)[i] == f;
        assert(fact_loads(all[own.len() + i], b));
    }
}

/// A word of the conclusion of a fact is one that the fact loads.
pub(super) proof fn lemma_concludes(f: MemAssert, i: int)
    requires
        f is AllHold && 0 <= i < f->AllHold_conclusion.words.len(),
    ensures
        fact_loads(f, f->AllHold_conclusion.words[i].1.buffer),
{
    assert(affine_uses_buffer(f->AllHold_conclusion, f->AllHold_conclusion.words[i].1.buffer));
}

/// Of a read by blocks: the count stands in the port, and the length in a fact about it.
proof fn lemma_blocks_named(a: KernelContract, k: KernelContract, q: Port, x: Rows)
    requires
        x.blocks is Some && q.members == members_of(x) && block_asks(a, k, x),
    ensures
        port_goes_by(q, x.blocks->Some_0.closed.buffer) && asks(behind(a, k), x.len.buffer),
{
    let c = x.blocks->Some_0;
    assert(q.members.words[0].1.buffer == c.closed.buffer);
    assert(affine_uses_buffer(q.members, c.closed.buffer));
    let f = closed_no_more(x);
    assert(f->AllHold_conclusion.words[0].1.buffer == x.len.buffer);
    lemma_concludes(f, 0);
    lemma_still_loads(a, k, f, x.len.buffer);
}

/// Of a read where each position has a row: both stand in the port.
proof fn lemma_text_named(q: Port, x: Rows)
    requires
        x.blocks is None && q.members == members_of(x),
    ensures
        port_goes_by(q, x.len.buffer),
        x.slid matches Some(s) ==> port_goes_by(q, s.low.buffer),
{
    assert(q.members.words[0].1.buffer == x.len.buffer);
    assert(affine_uses_buffer(q.members, x.len.buffer));
    if let Some(s) = x.slid {
        assert(q.members.words[2].1.buffer == s.low.buffer);
        assert(affine_uses_buffer(q.members, s.low.buffer));
    }
}

/// Where the words of a read stand: the first items in its pin, and the length, the word of the
/// count and the one of the blocks in what it reads or in a fact that the two ask for.
pub(super) proof fn lemma_words_named(a: KernelContract, k: KernelContract, o: int, q: Port)
    requires
        goes_on(a, k, o, q),
    ensures
        ({
            let x = rows_of(k, q);
            &&& port_goes_by(q, x.first.buffer)
            &&& port_goes_by(q, x.len.buffer) || asks(behind(a, k), x.len.buffer)
            &&& x.slid matches Some(s) ==> port_goes_by(q, s.low.buffer)
            &&& x.blocks matches Some(c) ==> port_goes_by(q, c.closed.buffer)
            &&& x.had matches Some(w) ==> asks(behind(a, k), w.buffer)
        }),
{
    reveal(goes_on);
    lemma_rows_sized(k, q);
    let x = rows_of(k, q);
    let own = q.pin.get()->Some_0.guards;
    assert(own[0] == from_first(x, 0, 3));
    assert(own[0].words[0].1.buffer == x.first.buffer);
    assert(pin_loads(q.pin, x.first.buffer));
    let (most, held) = choose|most: int, held: Var| #[trigger] read_asks(a, k, x, most, held);
    assert(read_asks(a, k, x, most, held));
    if x.blocks is Some {
        lemma_blocks_named(a, k, q, x);
    } else {
        lemma_text_named(q, x);
    }
    if let Some(w) = x.had {
        let f = no_fewer(x, w);
        assert(x.slid is Some || x.blocks is Some);
        assert(f->AllHold_conclusion.words[0].1.buffer == w.buffer);
        lemma_concludes(f, 0);
        lemma_still_loads(a, k, f, w.buffer);
    }
}

/// The words of what the join makes of such a read are words that it names.
pub(super) proof fn lemma_cut_words(x: Rows, b: BufferId)
    requires
        affine_uses_buffer(had_of(x), b) || affine_uses_buffer(all_there_before(x), b)
            || affine_uses_buffer(own_of(x).last, b),
    ensures
        b == x.first.buffer || b == x.len.buffer || (x.slid matches Some(s) && b == s.low.buffer)
            || (x.blocks matches Some(c) && b == c.closed.buffer) || (x.had matches Some(w) && b
            == w.buffer),
{
    lemma_up_to_reader_form();
    let t = if affine_uses_buffer(had_of(x), b) {
        had_of(x)
    } else if affine_uses_buffer(all_there_before(x), b) {
        all_there_before(x)
    } else {
        own_of(x).last
    };
    let i = choose|i: int| 0 <= i < t.words.len() && (#[trigger] t.words[i]).1.buffer == b;
    assert(t.words[i].1.buffer == b);
}

/// The cut port goes by no buffer that neither the whole one goes by nor a fact that is asked for.
pub(super) proof fn lemma_before_goes_by(
    a: KernelContract,
    k: KernelContract,
    o: int,
    q: Port,
    b: BufferId,
)
    requires
        goes_on(a, k, o, q) && port_goes_by(before(k, q), b),
    ensures
        port_goes_by(q, b) || asks(behind(a, k), b),
{
    let (x, p) = (rows_of(k, q), before(k, q));
    lemma_words_named(a, k, o, q);
    if affine_uses_buffer(had_of(x), b) || affine_uses_buffer(all_there_before(x), b) {
        lemma_cut_words(x, b);
    } else if view_loads(p.view, b) {
        if exists|i: int|
            0 <= i < p.view.guards.len() && affine_uses_buffer(#[trigger] p.view.guards[i], b) {
            let i = choose|i: int|
                0 <= i < p.view.guards.len() && affine_uses_buffer(#[trigger] p.view.guards[i], b);
            if i == 2 {
                reveal(goes_on);
                assert(p.view.guards[2] == all_there_before(x));
            }
            assert(p.view.guards[i] == q.view.guards[i]);
        }
        assert(view_loads(q.view, b));
    }
}

/// The items that an operand goes on with are named by no other word.
pub(super) proof fn lemma_own_goes_by(
    a: KernelContract,
    k: KernelContract,
    o: int,
    q: Port,
    b: BufferId,
)
    requires
        goes_on(a, k, o, q) && affine_uses_buffer(own_of(rows_of(k, q)).last, b),
    ensures
        port_goes_by(q, b) || asks(behind(a, k), b),
{
    lemma_words_named(a, k, o, q);
    lemma_cut_words(rows_of(k, q), b);
}

pub(super) proof fn lemma_behind_node(a: KernelContract, k: KernelContract, n: int, b: BufferId)
    requires
        0 <= n < k.body.len(),
        node_goes_by(behind(a, k).body[a.body.len() + n], b),
        forall|i: int|
            0 <= i < k.body[n].args.len() ==> operand_in(a, k, #[trigger] k.body[n].args[i]),
    ensures
        goes_by(k, b) || asks(behind(a, k), b),
{
    let (x, y) = (k.body[n], behind(a, k).body[a.body.len() + n]);
    assert(y.len == x.len && y.args == x.args.map_values(|z: Operand| operand(a, k, z)));
    if !affine_uses_buffer(y.len, b) {
        let i = choose|i: int| 0 <= i < y.args.len() && operand_loads(#[trigger] y.args[i], b);
        assert(y.args[i] == operand(a, k, x.args[i]));
        assert(operand_in(a, k, x.args[i]));
        // A value that is handed on is a port or a node, and neither goes by a word. A port that
        // goes on has its own count, and the item of its last member.
        if let Operand::Input(p) = x.args[i] {
            let q = k.inputs[p as int];
            lemma_handed_by(a, q, a.outputs.len());
            assert(y.args[i] == taken(a, k, p as int));
            lemma_behind_own(a, k, q);
            if !affine_uses_buffer(q.members, b) {
                lemma_own_goes_by(a, k, behind_own(a, k, q)->Some_0, q, b);
            }
        } else {
            assert(operand_loads(x.args[i], b));
            assert(node_goes_by(x, b));
        }
    }
}

/// The port of `k` that is number `i` of those that still read memory.
pub(super) proof fn lemma_from_memory(a: KernelContract, k: KernelContract, i: int) -> (m: int)
    requires
        0 <= i < from_memory(a, k, k.inputs.len()).len(),
    ensures
        0 <= m < k.inputs.len(),
        from_memory(a, k, k.inputs.len())[i] == as_read(a, k, k.inputs[m]),
{
    let keep = |q: Port| !inside(a, q);
    let kept = sift(k.inputs, keep, k.inputs.len());
    lemma_sift_from(k.inputs, keep, k.inputs.len(), i);
    choose|m: int| 0 <= m < k.inputs.len() && #[trigger] k.inputs[m] == kept[i]
}

/// A port that is read whole goes by the words that it went by in its part.
proof fn lemma_whole_goes_by(a: KernelContract, k: KernelContract, q: Port, b: BufferId)
    ensures
        port_goes_by(read_whole(a, k, q), b) == port_goes_by(q, b),
{
    reveal(read_whole);
}

/// The unit goes by no buffer that none of its parts goes by and none of the facts that it asks for
/// names.
pub(super) proof fn lemma_behind_goes_by(a: KernelContract, k: KernelContract, b: BufferId)
    requires
        may_join(a, k) && goes_by(behind(a, k), b),
    ensures
        goes_by(a, b) || goes_by(k, b) || asks(behind(a, k), b),
{
    let j = behind(a, k);
    let (ea, ek, ej) = (event(a), event(k), event(j));
    let kept = sift(ek.reads, |v: View| !made(a, v), ek.reads.len());
    let ports = from_memory(a, k, k.inputs.len());
    assert(ej.reads == ea.reads + kept && ej.writes == ea.writes + ek.writes);
    assert(j.inputs == a.inputs + ports);
    if call_loads(call(j), b) {
        lemma_behind_call(a, k, b);
    } else if affine_uses_buffer(j.items, b) {
    } else if exists|i: int| 0 <= i < ej.reads.len() && view_loads(#[trigger] ej.reads[i], b) {
        let i = choose|i: int| 0 <= i < ej.reads.len() && view_loads(#[trigger] ej.reads[i], b);
        if i < ea.reads.len() {
            assert(ea.reads[i] == ej.reads[i]);
        } else {
            lemma_sift_from(ek.reads, |v: View| !made(a, v), ek.reads.len(), i - ea.reads.len());
            let m = choose|m: int|
                0 <= m < ek.reads.len() && #[trigger] ek.reads[m] == kept[i - ea.reads.len()];
            assert(view_loads(ek.reads[m], b));
        }
    } else if exists|i: int| 0 <= i < ej.writes.len() && view_loads(#[trigger] ej.writes[i], b) {
        let i = choose|i: int| 0 <= i < ej.writes.len() && view_loads(#[trigger] ej.writes[i], b);
        if i < ea.writes.len() {
            assert(ea.writes[i] == ej.writes[i]);
        } else {
            assert(ek.writes[i - ea.writes.len()] == ej.writes[i]);
        }
    } else if exists|p: int| 0 <= p < j.inputs.len() && port_goes_by(#[trigger] j.inputs[p], b) {
        let p = choose|p: int| 0 <= p < j.inputs.len() && port_goes_by(#[trigger] j.inputs[p], b);
        if p < a.inputs.len() {
            assert(a.inputs[p] == j.inputs[p]);
        } else {
            let m = lemma_from_memory(a, k, p - a.inputs.len());
            let q = k.inputs[m];
            if behind_own(a, k, q) is Some {
                lemma_behind_own(a, k, q);
                lemma_before_goes_by(a, k, behind_own(a, k, q)->Some_0, q, b);
            } else {
                lemma_whole_goes_by(a, k, q, b);
            }
            assert(port_goes_by(q, b) ==> goes_by(k, b));
        }
    } else if exists|n: int| 0 <= n < j.body.len() && node_goes_by(#[trigger] j.body[n], b) {
        let n = choose|n: int| 0 <= n < j.body.len() && node_goes_by(#[trigger] j.body[n], b);
        if n < a.body.len() {
            assert(a.body[n] == j.body[n]);
        } else {
            lemma_behind_node(a, k, n - a.body.len(), b);
        }
    } else {
        let o = choose|o: int|
            0 <= o < j.outputs.len() && (output_loads(#[trigger] j.outputs[o], b) || pin_loads(
                j.outputs[o].pin,
                b,
            ));
        if o < a.outputs.len() {
            assert(a.outputs[o] == j.outputs[o]);
        } else {
            let x = k.outputs[o - a.outputs.len()];
            assert(j.outputs[o].view == x.view && j.outputs[o].live == x.live && j.outputs[o].pin
                == x.pin);
            assert(output_loads(x, b) || pin_loads(x.pin, b));
        }
    }
}

} // verus!
