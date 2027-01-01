//! **The contract of a merged unit, computed from its parts** ([`joined`]): one launch that does
//! what several launches would do one after the other. A value that a part stores and a later part
//! reads is handed on inside.
//!
//! It is a function of contracts and of how many buffers the plan has. A buffer that a part names
//! and the plan has not is inside the unit: nothing of it is in the joined contract.
//!
//! All ports of a contract are read as memory was before the unit. So a contract that stores into a
//! buffer and a later one that reads there have a joined one only if the read is exactly of a value
//! that was stored, whole and by every item ([`handed_on`]), or of the rows from before the unit
//! and, behind them, those that it stores itself (`goes_on`); else there is none ([`may_join`]).
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// The event and the launch of a contract that has one of each.
pub(super) open spec fn event(k: KernelContract) -> AtomicEvent {
    k.events[0]
}

/// See [`event`].
pub(super) open spec fn call(k: KernelContract) -> Launch {
    k.events[0].launches[0]
}

/// Contract `k` is one launch of one kernel: no copy between devices and no collective.
pub(super) open spec fn one_call(k: KernelContract) -> bool {
    &&& k.events.len() == 1 && event(k).launches.len() == 1
    &&& event(k).preds.len() == 0
    &&& call(k).peer is None && call(k).comm is None
}

/// Those of the first `n` elements of `s` that `keep` keeps, in their order.
pub(super) open spec fn sift<A>(s: Seq<A>, keep: spec_fn(A) -> bool, n: nat) -> Seq<A>
    decreases n,
{
    if n == 0 || n > s.len() {
        Seq::empty()
    } else {
        let before = sift(s, keep, (n - 1) as nat);
        if keep(s[n - 1]) {
            before.push(s[n - 1])
        } else {
            before
        }
    }
}

// ---------------------------------------------------------------- What a contract touches
/// A cell or a write unit of `v` lies in `b`.
pub(super) open spec fn lies_in(v: View, b: BufferId) -> bool {
    cells_in(v.cells, b) || cells_in(v.write_units, b)
}

/// `k` writes into `b`.
pub(super) open spec fn writes(k: KernelContract, b: BufferId) -> bool {
    exists|i: int| 0 <= i < event(k).writes.len() && lies_in(#[trigger] event(k).writes[i], b)
}

/// A guard of the pin `p` loads a word of `b`.
pub(super) open spec fn pin_loads(p: PinRef, b: BufferId) -> bool {
    p.get() matches Some(x) && exists|i: int|
        0 <= i < x.guards.len() && affine_uses_buffer(#[trigger] x.guards[i], b)
}

/// Argument `x` is a word of `b`, or lies by one.
pub(super) open spec fn arg_loads(x: ArgSlot, b: BufferId) -> bool {
    match x {
        ArgSlot::Ptr { offset, .. } => affine_uses_buffer(offset, b),
        ArgSlot::Scalar { value, .. } => affine_uses_buffer(value, b),
        ArgSlot::Null => false,
    }
}

/// The launch is told a number that is a word of `b`, as an argument, an offset or a size.
pub(super) open spec fn call_loads(l: Launch, b: BufferId) -> bool {
    ||| exists|i: int| 0 <= i < l.grid.len() && affine_uses_buffer(#[trigger] l.grid[i], b)
    ||| exists|i: int| 0 <= i < l.block.len() && affine_uses_buffer(#[trigger] l.block[i], b)
    ||| exists|i: int| 0 <= i < l.slots.len() && arg_loads(#[trigger] l.slots[i], b)
}

/// `k` goes by a whole number that lies in `b`: a word of a view, of a count, of a length, of a pin
/// or of what its launch is told. What it asks to know of a number is not counted here (`asks`).
pub(super) open spec fn goes_by(k: KernelContract, b: BufferId) -> bool {
    ||| affine_uses_buffer(k.items, b) || call_loads(call(k), b)
    ||| exists|i: int| 0 <= i < event(k).reads.len() && view_loads(#[trigger] event(k).reads[i], b)
    ||| exists|i: int|
        0 <= i < event(k).writes.len() && view_loads(#[trigger] event(k).writes[i], b)
    ||| exists|p: int| 0 <= p < k.inputs.len() && port_goes_by(#[trigger] k.inputs[p], b)
    ||| exists|n: int| 0 <= n < k.body.len() && node_goes_by(#[trigger] k.body[n], b)
    ||| exists|o: int|
        0 <= o < k.outputs.len() && (output_loads(#[trigger] k.outputs[o], b) || pin_loads(
            k.outputs[o].pin,
            b,
        ))
}

/// `k` asks for a fact about a word of `b`.
pub(super) open spec fn asks(k: KernelContract, b: BufferId) -> bool {
    exists|i: int| 0 <= i < event(k).int_pre.len() && fact_loads(#[trigger] event(k).int_pre[i], b)
}

/// `k` leaves the fact `f`, word for word.
pub(super) open spec fn leaves_it(k: KernelContract, f: MemAssert) -> bool {
    exists|i: int| 0 <= i < event(k).int_post.len() && #[trigger] event(k).int_post[i] == f
}

/// `k` asks for the fact `f`, word for word.
pub(super) open spec fn asks_it(k: KernelContract, f: MemAssert) -> bool {
    exists|i: int| 0 <= i < event(k).int_pre.len() && #[trigger] event(k).int_pre[i] == f
}

/// Fact `f` is about a word that `a` writes.
pub(super) open spec fn about_stored(a: KernelContract, f: MemAssert) -> bool {
    exists|b: BufferId| writes(a, b) && fact_loads(f, b)
}

/// `k` leaves a fact about a word of `b`.
pub(super) open spec fn leaves(k: KernelContract, b: BufferId) -> bool {
    exists|i: int|
        0 <= i < event(k).int_post.len() && fact_loads(#[trigger] event(k).int_post[i], b)
}

/// See [`goes_by`].
pub(super) open spec fn port_goes_by(p: Port, b: BufferId) -> bool {
    ||| view_loads(p.view, b) || affine_uses_buffer(p.members, b) || pin_loads(p.pin, b)
    ||| exists|q: int| 0 <= q < p.zero.len() && affine_uses_buffer(#[trigger] p.zero[q], b)
}

/// See [`goes_by`].
pub(super) open spec fn node_goes_by(n: BodyNode, b: BufferId) -> bool {
    affine_uses_buffer(n.len, b) || exists|a: int|
        0 <= a < n.args.len() && operand_loads(#[trigger] n.args[a], b)
}

// ---------------------------------------------------------------- What is handed on
/// The constant 1.
pub(super) open spec fn one_member() -> Affine {
    Affine {
        linear: Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// The two views name the same bytes at each point, and decode them alike.
pub(super) open spec fn same_place(a: View, b: View) -> bool {
    &&& a.rank == b.rank && a.bounds == b.bounds && a.guards == b.guards
    &&& a.cells == b.cells && a.codec == b.codec && a.lane == b.lane
}

/// **Port `q` reads what output `o` of `a` stored, whole**: at the same places in the same format,
/// as many values an item as were stored. Every item stored, and neither has a pinned coordinate.
pub(super) open spec fn handed_on(a: KernelContract, o: int, q: Port) -> bool {
    let out = a.outputs[o];
    &&& same_place(out.view, q.view)
    &&& out.live.len() == 0 && out.pin.get() is None
    &&& q.zero.len() == 0 && q.pin.get() is None
    &&& match out.source {
        Operand::Body(_) => q.members == one_member(),
        Operand::Input(p) => p < a.inputs.len() && q.members == a.inputs[p as int].members
            && a.inputs[p as int].pin.get() is None,
        Operand::Carry { .. } | Operand::Extended { .. } => false,
    }
}

/// The last of the first `n` outputs of `a` that hands its value on to port `q`.
pub(super) open spec fn handed_by(a: KernelContract, q: Port, n: nat) -> Option<int>
    decreases n,
{
    if n == 0 || n > a.outputs.len() {
        None
    } else if handed_on(a, n - 1, q) {
        Some(n - 1)
    } else {
        handed_by(a, q, (n - 1) as nat)
    }
}

/// Port `q` of a later part is handed a value of `a`.
pub(super) open spec fn inside(a: KernelContract, q: Port) -> bool {
    handed_by(a, q, a.outputs.len()) is Some
}

/// Those of the first `n` ports of `k` that still read memory.
pub(super) open spec fn from_memory(a: KernelContract, k: KernelContract, n: nat) -> Seq<Port> {
    sift(k.inputs, |q: Port| !inside(a, q), n).map_values(|q: Port| as_read(a, k, q))
}

/// The output of `a` with which port `q` goes on, if it is not handed its value ([`goes_on`]).
pub(super) open spec fn behind_own(a: KernelContract, k: KernelContract, q: Port) -> Option<int> {
    if inside(a, q) {
        None
    } else {
        gone_on(a, k, q, a.outputs.len())
    }
}

/// The number that port `p` of `k` has in the joined contract, if it still reads memory: it stands
/// behind the ports of `a` and those of `k` in front of it that read memory too.
#[verifier::opaque]
pub(super) open spec fn new_number(a: KernelContract, k: KernelContract, p: nat) -> nat {
    a.inputs.len() + sift(k.inputs, |q: Port| !inside(a, q), p).len()
}

/// Port `q` of `k` as it is, but that a copy of another port names it by the number that it has in
/// the joined contract.
#[verifier::opaque]
pub(super) open spec fn read_whole(a: KernelContract, k: KernelContract, q: Port) -> Port {
    Port {
        mirror: match q.mirror {
            Some(of) => Some(new_number(a, k, of)),
            None => None,
        },
        ..q
    }
}

/// Port `q` of `k` as the joined contract reads it: whole, or the rows from before the step alone.
pub(super) open spec fn as_read(a: KernelContract, k: KernelContract, q: Port) -> Port {
    if behind_own(a, k, q) is Some {
        before(k, q)
    } else {
        read_whole(a, k, q)
    }
}

/// Port `q` of `k` reads in the joined contract what it read in `k`, from memory and whole: nobody
/// hands it its value, and it does not go on behind the rows from before the step.
pub(super) open spec fn stays_whole(a: KernelContract, k: KernelContract, q: Port) -> bool {
    !inside(a, q) && behind_own(a, k, q) is None
}

/// **If port `p` of `k` says that it is a copy of another port, both read memory whole in the
/// joined contract too, and the other is an earlier one that is no copy itself.**
///
/// What is believed of a kernel holds only where its copies agree (the core's `mirrors_agree`). So
/// a copy is never dropped, and never names another port than its own: with either, a joined
/// contract would promise what no part did. Nothing that an earlier part stores may stand between
/// the two: where one of them is a value of the unit, no port is left to compare it with.
#[verifier::opaque]
pub(super) open spec fn copies_kept(a: KernelContract, k: KernelContract, p: int) -> bool {
    k.inputs[p].mirror matches Some(of) ==> {
        &&& of < p && k.inputs[of as int].mirror is None
        &&& stays_whole(a, k, k.inputs[p]) && stays_whole(a, k, k.inputs[of as int])
    }
}

/// What port `p` of `k` is in the joined contract: what the output stored that hands it on; or a
/// port behind those of `a`, and where it goes on, the values that `a` stored for the step's own
/// rows behind the members of that port, as many in all as `k` reads, of the items that [`own_of`]
/// names.
pub(super) open spec fn taken(a: KernelContract, k: KernelContract, p: int) -> Operand {
    match handed_by(a, k.inputs[p], a.outputs.len()) {
        Some(o) => a.outputs[o].source,
        None => {
            let init = a.inputs.len() + from_memory(a, k, p as nat).len();
            match behind_own(a, k, k.inputs[p]) {
                Some(o) => Operand::Extended {
                    init,
                    body: a.outputs[o].source->Body_0,
                    count: k.inputs[p].members,
                    own: own_of(rows_of(k, k.inputs[p])),
                },
                None => Operand::Input(init),
            }
        },
    }
}

/// An operand of `k` in the joined contract, whose first nodes are those of `a`.
pub(super) open spec fn operand(a: KernelContract, k: KernelContract, x: Operand) -> Operand {
    match x {
        Operand::Input(p) => taken(a, k, p as int),
        Operand::Body(b) => Operand::Body(a.body.len() + b),
        Operand::Carry { init, body, cont } => Operand::Carry {
            init: match taken(a, k, init as int) {
                Operand::Input(q) => q,
                _ => 0,
            },
            body: a.body.len() + body,
            cont,
        },
        // No part that has one is joined (`operand_in`).
        Operand::Extended { .. } => x,
    }
}

// ---------------------------------------------------------------- Two contracts as one
/// `v` reads where `a` has written.
pub(super) open spec fn reads_stored(a: KernelContract, v: View) -> bool {
    exists|b: BufferId| writes(a, b) && lies_in(v, b)
}

/// **`a` made all that the read view `v` reads**: it is at the same place as one of the writes of
/// `a`. Only then is it no read of the unit any more. A read of more, as of a whole pool of which
/// `a` wrote some rows, takes in bytes that lay there before, and stays: the program reads there.
pub(super) open spec fn made(a: KernelContract, v: View) -> bool {
    exists|i: int| 0 <= i < event(a).writes.len() && same_place(#[trigger] event(a).writes[i], v)
}

/// Operand `x` of `k` names a port or a node that `k` has, and a run of items starts from a port
/// that still reads memory, whole.
pub(super) open spec fn operand_in(a: KernelContract, k: KernelContract, x: Operand) -> bool {
    match x {
        Operand::Input(p) => p < k.inputs.len(),
        Operand::Body(b) => b < k.body.len(),
        Operand::Carry { init, body, .. } => init < k.inputs.len() && body < k.body.len()
            && !inside(a, k.inputs[init as int]) && behind_own(a, k, k.inputs[init as int]) is None,
        Operand::Extended { .. } => false,
    }
}

/// What an output of `k` stores is a port or a node that `k` has, and no port that goes on: an
/// output has one value an item.
pub(super) open spec fn source_in(a: KernelContract, k: KernelContract, x: Operand) -> bool {
    match x {
        Operand::Input(p) => p < k.inputs.len() && behind_own(a, k, k.inputs[p as int]) is None,
        Operand::Body(b) => b < k.body.len(),
        Operand::Carry { .. } | Operand::Extended { .. } => false,
    }
}

/// **`k` may follow `a` in one unit.** Both are one launch, on one device, over the same items and
/// called alike; the ranks may differ, since a rank says something of a collective alone. Each port
/// of `k` is handed its value, or goes on behind the rows from before the step, or reads where `a`
/// wrote nothing; a port that is a copy of another stays one of the same port; and a run of items
/// starts from memory. Neither writes where the other writes, and
/// neither goes by a number that the other writes: all words are read before the unit, also those
/// of a view that stays. What `a` leaves holds behind `k` too, since `k` writes nothing that it
/// speaks of. A fact that `k` asks for of a number that `a` writes has to be one that `a` leaves,
/// word for word: then nobody asks for it any more.
pub(super) open spec fn may_join(a: KernelContract, k: KernelContract) -> bool {
    &&& one_call(a) && one_call(k)
    &&& a.items == k.items && call(a).device == call(k).device
    &&& call(a).grid == call(k).grid && call(a).block == call(k).block
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> inside(a, #[trigger] k.inputs[p]) || behind_own(
            a,
            k,
            k.inputs[p],
        ) is Some || !reads_stored(a, k.inputs[p].view)
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] copies_kept(a, k, p)
    &&& forall|n: int, i: int|
        0 <= n < k.body.len() && 0 <= i < k.body[n].args.len() ==> operand_in(
            a,
            k,
            #[trigger] k.body[n].args[i],
        )
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> source_in(a, k, (#[trigger] k.outputs[o]).source)
    &&& forall|b: BufferId| #[trigger] writes(a, b) ==> !writes(k, b) && !goes_by(k, b)
    &&& forall|b: BufferId| #[trigger]
        writes(k, b) ==> !goes_by(a, b) && !asks(a, b) && !leaves(a, b)
    &&& forall|i: int|
        0 <= i < event(k).int_pre.len() ==> leaves_it(a, #[trigger] event(k).int_pre[i])
            || !about_stored(a, event(k).int_pre[i])
}

/// What `k` asks for behind `a` that is not said yet: `a` neither leaves it nor asks for it itself,
/// word for word. Both ask of the memory before the unit, so a fact that both ask for stands once.
pub(super) open spec fn kept_asks(a: KernelContract, k: KernelContract) -> Seq<MemAssert> {
    sift(
        event(k).int_pre,
        |f: MemAssert| !leaves_it(a, f) && !asks_it(a, f),
        event(k).int_pre.len(),
    )
}

/// `k` behind `a`, as one contract. What `a` made whole is no read of the unit; any other read of
/// `k` stays, also one that takes in what `a` wrote.
pub(super) open spec fn behind(a: KernelContract, k: KernelContract) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![Launch { slots: call(a).slots + call(k).slots, ..call(a) }],
                preds: Seq::empty(),
                reads: event(a).reads + sift(
                    event(k).reads,
                    |v: View| !made(a, v),
                    event(k).reads.len(),
                ),
                writes: event(a).writes + event(k).writes,
                int_pre: event(a).int_pre + kept_asks(a, k),
                int_post: event(a).int_post + event(k).int_post,
            },
        ],
        items: a.items,
        inputs: a.inputs + from_memory(a, k, k.inputs.len()),
        body: a.body + k.body.map_values(
            |n: BodyNode| BodyNode { args: n.args.map_values(|x: Operand| operand(a, k, x)), ..n },
        ),
        outputs: a.outputs + k.outputs.map_values(
            |o: Output| Output { source: operand(a, k, o.source), ..o },
        ),
    }
}

/// The first `n` contracts of `ks` as one, with all that lies between them still named.
pub(super) open spec fn one_of(ks: Seq<KernelContract>, n: nat) -> Option<KernelContract>
    decreases n,
{
    if n == 0 || n > ks.len() {
        None
    } else if n == 1 {
        if one_call(ks[0]) {
            Some(ks[0])
        } else {
            None
        }
    } else {
        match one_of(ks, (n - 1) as nat) {
            Some(a) => if may_join(a, ks[n - 1]) {
                Some(behind(a, ks[n - 1]))
            } else {
                None
            },
            None => None,
        }
    }
}

// ---------------------------------------------------------------- Without what lies inside
/// `v` has a cell or a write unit in a buffer that a plan of `buffers` buffers has not.
pub(super) open spec fn lies_inside(buffers: nat, v: View) -> bool {
    exists|b: BufferId| b.0 >= buffers && #[trigger] lies_in(v, b)
}

/// All of `v` lies in such buffers, or nothing of it does.
pub(super) open spec fn on_one_side(buffers: nat, v: View) -> bool {
    lies_inside(buffers, v) ==> forall|b: BufferId| #[trigger] lies_in(v, b) ==> b.0 >= buffers
}

/// The launch is still told of argument `x`: it points into no buffer that lies inside.
pub(super) open spec fn stays(buffers: nat, x: ArgSlot) -> bool {
    match x {
        ArgSlot::Ptr { buffer, .. } => buffer.0 < buffers,
        _ => true,
    }
}

/// `s` with each pointer once, where it stands first. A number or an empty place stays, however
/// often it stands there: its place says what it is.
pub(super) open spec fn once(s: Seq<ArgSlot>) -> Seq<ArgSlot>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::empty()
    } else {
        let before = once(s.drop_last());
        if s.last() is Ptr && before.contains(s.last()) {
            before
        } else {
            before.push(s.last())
        }
    }
}

/// `f` speaks of a word in a buffer that a plan of `buffers` buffers has not.
pub(super) open spec fn speaks_inside(buffers: nat, f: MemAssert) -> bool {
    exists|b: BufferId| b.0 >= buffers && #[trigger] fact_loads(f, b)
}

/// Nothing that stays reads what lies inside: every read of it was handed on, no number is taken
/// from it, and no fact about it is asked for. A part's demand on such a buffer is met by what an
/// earlier part leaves, word for word, or there is no join: it never goes up to the plan.
///
/// And what is stored lies inside with all its cells or with none. A write that lay there with some
/// of them would be left out whole ([`sealed`]), and the unit would not say that it writes the
/// rest.
pub(super) open spec fn only_handed_on(buffers: nat, j: KernelContract) -> bool {
    &&& forall|i: int|
        0 <= i < event(j).reads.len() ==> !lies_inside(buffers, #[trigger] event(j).reads[i])
    &&& forall|p: int|
        0 <= p < j.inputs.len() ==> !lies_inside(buffers, (#[trigger] j.inputs[p]).view)
    &&& forall|b: BufferId| b.0 >= buffers ==> !#[trigger] goes_by(j, b)
    &&& forall|b: BufferId| b.0 >= buffers ==> !#[trigger] asks(j, b)
    &&& forall|i: int|
        0 <= i < event(j).writes.len() ==> on_one_side(buffers, #[trigger] event(j).writes[i])
    &&& forall|o: int|
        0 <= o < j.outputs.len() ==> on_one_side(buffers, (#[trigger] j.outputs[o]).view)
}

/// `j` as a plan of `buffers` buffers has it: what is stored inside alone is a value of the body
/// and is stored nowhere, and the launch is not told of it. Where two parts have one buffer from
/// the same byte, the launch has one pointer ([`once`]): the program takes or gives that array
/// once. A fact that a part leaves about a buffer inside is left no more, since the plan has no
/// such buffer, and one about any other stays: the unit promises less than its parts, never more.
pub(super) open spec fn sealed(buffers: nat, j: KernelContract) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![
                    Launch {
                        slots: once(
                            sift(
                                call(j).slots,
                                |x: ArgSlot| stays(buffers, x),
                                call(j).slots.len(),
                            ),
                        ),
                        ..call(j)
                    },
                ],
                writes: sift(
                    event(j).writes,
                    |v: View| !lies_inside(buffers, v),
                    event(j).writes.len(),
                ),
                int_post: sift(
                    event(j).int_post,
                    |f: MemAssert| !speaks_inside(buffers, f),
                    event(j).int_post.len(),
                ),
                ..event(j)
            },
        ],
        outputs: sift(j.outputs, |o: Output| !lies_inside(buffers, o.view), j.outputs.len()),
        ..j
    }
}

/// **The contracts `ks` as one launch of a plan with `buffers` buffers**, in their order; `None`
/// where they are none.
pub(super) open spec fn joined(ks: Seq<KernelContract>, buffers: nat) -> Option<KernelContract> {
    match one_of(ks, ks.len()) {
        Some(j) => if only_handed_on(buffers, j) {
            Some(sealed(buffers, j))
        } else {
            None
        },
        None => None,
    }
}

/// `k` with the code that has this digest, as the plan numbers its kernels.
// verus-lint: allow(bytes): a digest is bytes
pub(super) open spec fn with_code(
    k: KernelContract,
    kernel: KernelId,
    digest: Seq<u8>,
) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent { launches: seq![Launch { kernel, digest, ..call(k) }], ..event(k) },
        ],
        ..k
    }
}

} // verus!
