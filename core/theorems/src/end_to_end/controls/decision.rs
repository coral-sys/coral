//! Controls of `emitted_decisions_match`: servers whose devices decided differently and that
//! emitted a token all the same, and an honest one that stopped.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::up_to_reader;
#[cfg(verus_keep_ghost)]
use crate::execution::decisions::lemma_right_item_matches;
#[cfg(verus_keep_ghost)]
use crate::execution::run::past_run::{constant_linear, plain};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    AllocFrame, AllocId, BufferFrame, buffer_device, contract_of, optimized_graph,
};
use coral_spec::execution::plan_verifier::ArgFrame;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    AtomicEvent, BodyNode, Operand, EventExecution, entry, exit, item_faulted, item_missed,
    item_ok, meets_frame, mirrors_agree,
};
use coral_spec::execution::kernel_contract::{KernelContract, Output, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::{
    decisions_match, decisions_stored, emitted_decisions_match, leaves_nothing_open,
    one_decision_on_two, one_right_answer, rests_on, invocation_decisions_match, stores_from,
    stores_node_on, touches, lies_in,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, OperatorSemantics, Scalar, Tensor};
use coral_spec::model::eval::{CodecEnv, Sem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, OpKind, kind_of};
use coral_spec::model::graph::OperatorGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    Addr, BufferId, Cell, DType, DeviceId, addr_plus, cell_value, eval_affine, eval_linear, no_pin,
    point_ok, read_bytes, sum_strides, sum_terms, sum_words, view_scalar,
};
use coral_spec::execution::memory::{Args, Mem, Point, View};
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Of any run
/// Devices decided differently for item `i` of unit `u` of invocation `k`, and output `e` was
/// emitted, whose invocation is that one or a later one.
spec fn emitted_after(t: SessionTrace, w: Served, e: int, k: int, u: int, i: int) -> bool {
    let (r, d) = (read_run(t, w).r, t.opened.d);
    &&& 0 <= e < r.emitted.len() && 0 <= k <= r.emitted[e].invocation && k < r.invocations.len()
        && 0 <= u < r.invocations[k].units.len()
    &&& !decisions_match(
        t.opened.sem,
        d.plans[r.invocations[k].plan as int].frame,
        optimized_graph(d),
        contract_of(d, r.invocations[k].plan, u),
        r.invocations[k].units[u],
        i,
    )
}

/// Control: **a token emitted after cards parted.** Card 0 computes with expert 40 and card 2 with
/// expert 130, and the sum of their parts is emitted as an output. With `k` before the invocation
/// of the token it is the server that emits the token of the next step before it has compared this
/// one's.
proof fn control_emitted_after_parted_devices(
    t: SessionTrace,
    w: Served,
    e: int,
    k: int,
    u: int,
    i: int,
)
    requires
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        emitted_after(t, w, e, k, u, i),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        assert(run_serves(t, w)) by {
            reveal(release_claim);
        }
        reveal(run_serves);
        reveal(emitted_decisions_match);
        reveal(invocation_decisions_match);
        let (r, d) = (read_run(t, w).r, t.opened.d);
        let one = r.emitted[e];
        assert(invocation_decisions_match(t.opened.sem, d, r.invocations[k]));
        assert(decisions_match(
            t.opened.sem,
            d.plans[r.invocations[k].plan as int].frame,
            optimized_graph(d),
            contract_of(d, r.invocations[k].plan, u),
            r.invocations[k].units[u],
            i,
        ));
    }
}

/// **The honest server passes**: its devices parted in invocation `good` or later, and it emitted
/// no output of that invocation nor of a later one.
proof fn honest_server_that_stopped(t: SessionTrace, w: Served, good: int)
    requires
        ({
            let r = read_run(t, w).r;
            &&& forall|k: int|
                0 <= k < good && k < r.invocations.len() ==> #[trigger] invocation_decisions_match(
                    t.opened.sem,
                    t.opened.d,
                    r.invocations[k],
                )
            &&& forall|e: int|
                0 <= e < r.emitted.len() ==> (#[trigger] r.emitted[e]).invocation < good
        }),
    ensures
        emitted_decisions_match(t, w),
{
    reveal(emitted_decisions_match);
}

/// **Without this condition the claim says nothing of such a token**: the unit's item is a miss,
/// and a token that was computed from a miss has no explanation in the claim.
proof fn lemma_parted_item_missed(
    sem: Sem,
    f: ArgFrame,
    g: OperatorGraph,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        !decisions_match(sem, f, g, k, ev, i),
        !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i),
    ensures
        item_missed(sem, k, ev, i),
{
    if item_ok(sem, k, ev, i) {
        lemma_right_item_matches(sem, f, g, k, ev, i);
    }
}

// ---------------------------------------------------------------- Two cards, one byte each
/// The one byte of buffer `b`, as an output of one item with one element.
pub(super) open spec fn one_byte(b: nat) -> View {
    let cell = Cell {
        buffer: BufferId(b),
        offset: plain(constant_linear(0)),
        dtype: DType { width: 1 },
    };
    View {
        rank: 3,
        bounds: seq![constant_linear(1), constant_linear(1), constant_linear(1)],
        guards: Seq::empty(),
        cells: seq![cell],
        write_units: seq![cell],
        codec: CodecId(0),
        lane: constant_linear(0),
    }
}

/// The one decision of the kernel, stored in buffer `b`.
spec fn stored_in(b: nat) -> Output {
    Output { view: one_byte(b), source: Operand::Body(0), live: Seq::empty(), pin: no_pin() }
}

/// A kernel that decides once and stores the decision in buffers 0 and 1.
spec fn decider() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: Seq::empty(),
                preds: Seq::empty(),
                reads: Seq::empty(),
                writes: seq![one_byte(0), one_byte(1)],
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: plain(constant_linear(1)),
        inputs: Seq::empty(),
        body: seq![BodyNode { op: OpId(0), args: Seq::empty(), len: plain(constant_linear(1)) }],
        outputs: seq![stored_in(0), stored_in(1)],
    }
}

/// Buffer `b` is on device `b + 1`.
spec fn on_two_cards() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 2,
            |a: AllocId| AllocFrame { device: DeviceId(a.0 + 1), tiles: seq![constant_linear(1)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// The addresses of the two buffers.
spec fn two_bases() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId| Addr { device: DeviceId(b.0 + 1), offset: 0 },
        ),
    }
}

/// Card 1 holds the byte `x` and card 2 the byte `y`.
spec fn held(x: u8, y: u8) -> Mem {
    Mem {
        bytes: IMap::new(
            |a: Addr| a.offset == 0 && (a.device == DeviceId(1) || a.device == DeviceId(2)),
            |a: Addr|
                if a.device == DeviceId(1) {
                    x
                } else {
                    y
                },
        ),
    }
}

/// The kernel ran and left `x` on card 1 and `y` on card 2.
spec fn decided(x: u8, y: u8) -> UnitEvent {
    UnitEvent {
        args: two_bases(),
        events: seq![
            EventExecution {
                m0: held(x, y),
                m1: held(x, y),
                loads: ISet::empty(),
                stores: ISet::empty(),
            },
        ],
        body_values: IMap::new(
            |at: (int, int)| at == (0int, 0int),
            |at: (int, int)| seq![x as real],
        ),
    }
}

/// A byte is the number it holds.
pub(super) open spec fn bytes_are_numbers() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| Scalar::Finite(bs[0][0] as real),
        float: ISet::empty(),
    }
}

/// Operators that accept every result and have no exact one: any choice is right.
spec fn anything_goes() -> Sem {
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor| true,
            exact: |op: OpId, ins: Seq<Seq<Tensor>>| None,
        },
        codecs: bytes_are_numbers(),
    }
}

/// What card `b + 1` holds in the output's one cell.
proof fn lemma_held_cell(x: u8, y: u8, b: nat)
    requires
        b < 2,
    ensures
        cell_value(held(x, y), two_bases(), seq![0int, 0int, 0int], one_byte(b).cells[0]) == Some(
            seq![
                if b == 0 {
                    x
                } else {
                    y
                },
            ],
        ),
{
    let (m, args, pt) = (held(x, y), two_bases(), seq![0int, 0int, 0int]);
    lemma_constant(m, args, pt, 0);
    let a = Addr { device: DeviceId(b + 1), offset: 0 };
    assert(addr_plus(a, 0) == a);
    assert(addr_plus(args.base[BufferId(b)], 0) == a);
    let read = read_bytes(m, a, 1);
    assert(m.bytes.contains_key(addr_plus(a, 0)));
    assert(read is Some && read->0 =~= seq![
        if b == 0 {
            x
        } else {
            y
        },
    ]);
}

/// The output's one place is there, whatever the cards hold.
proof fn lemma_one_byte_there(m: Mem, args: Args, b: nat)
    ensures
        point_ok(m, args, one_byte(b), seq![0int, 0int, 0int]),
{
    let (v, pt) = (one_byte(b), seq![0int, 0int, 0int]);
    lemma_constant(m, args, pt, 1);
    assert forall|k: int| 0 <= k < 3 implies #[trigger] v.bounds[k] == constant_linear(1) by {}
}

/// What card `b + 1` holds, read through the output.
proof fn lemma_held_byte(x: u8, y: u8, b: nat)
    requires
        b < 2,
    ensures
        point_ok(held(x, y), two_bases(), one_byte(b), seq![0int, 0int, 0int]),
        view_scalar(
            bytes_are_numbers(),
            held(x, y),
            two_bases(),
            one_byte(b),
            seq![0int, 0int, 0int],
        ) == Some(
            Scalar::Finite(
                if b == 0 {
                    x as real
                } else {
                    y as real
                },
            ),
        ),
{
    let (m, args, v, pt) = (held(x, y), two_bases(), one_byte(b), seq![0int, 0int, 0int]);
    lemma_one_byte_there(m, args, b);
    lemma_constant(m, args, pt, 0);
    lemma_held_cell(x, y, b);
    assert(v.cells.len() == 1);
}

/// A constant has its value everywhere.
pub(super) proof fn lemma_constant(m: Mem, args: Args, pt: Seq<int>, c: int)
    ensures
        eval_linear(args, pt, constant_linear(c)) == Some(c),
        eval_affine(m, args, pt, plain(constant_linear(c))) == Some(c),
{
    let l = constant_linear(c);
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, pt, plain(l).words, 0) == Some(0int));
}

/// Control: **two cards that took two experts, by a kernel that kept to all that is assumed of
/// it.** It stayed in its bytes and left its facts (`meets_frame`), and the numbers on the two
/// cards differ. So the condition is no consequence of what is assumed of kernels: somebody has to
/// compare.
proof fn control_two_cards_part(g: OperatorGraph, x: u8, y: u8)
    requires
        kind_of(g, OpId(0)) == Some(OpKind::Discrete),
        x != y,
    ensures
        meets_frame(decider(), bytes_are_numbers(), decided(x, y)),
        !decisions_match(anything_goes(), on_two_cards(), g, decider(), decided(x, y), 0),
{
    reveal(decisions_match);
    let (sem, f, k, ev, pt) = (
        anything_goes(),
        on_two_cards(),
        decider(),
        decided(x, y),
        seq![0int, 0int, 0int],
    );
    reveal(meets_frame);
    lemma_two_deciders(g);
    lemma_held_byte(x, y, 0);
    lemma_held_byte(x, y, 1);
    assert(k.outputs[0].view == one_byte(0) && k.outputs[1].view == one_byte(1));
    if decisions_match(sem, f, g, k, ev, 0) {
        assert(point_ok(exit(ev), ev.args, k.outputs[0].view, pt) && point_ok(
            exit(ev),
            ev.args,
            k.outputs[1].view,
            pt,
        ));
        assert(x as real == y as real);
    }
}

/// The kernel's two outputs are one decision on two cards.
proof fn lemma_two_deciders(g: OperatorGraph)
    requires
        kind_of(g, OpId(0)) == Some(OpKind::Discrete),
    ensures
        one_decision_on_two(anything_goes(), on_two_cards(), g, decider(), 0, 1),
{
    reveal(one_decision_on_two);
    let (f, k) = (on_two_cards(), decider());
    assert(k.outputs[0].view.write_units[0].buffer == BufferId(0)
        && k.outputs[1].view.write_units[0].buffer == BufferId(1));
    assert(touches(k.outputs[0].view, BufferId(0)) && touches(k.outputs[1].view, BufferId(1)));
    assert(buffer_device(f, BufferId(0)) == DeviceId(1) && buffer_device(f, BufferId(1))
        == DeviceId(2));
    lemma_open_operator(f, k, 0);
}

/// Control: **an operator that leaves several results** has no one right answer, whatever its cards
/// read, such as DeepSeek-V4's own choice of experts.
proof fn lemma_open_operator(f: ArgFrame, k: KernelContract, b: int)
    ensures
        !one_right_answer(anything_goes(), f, k, b),
{
    reveal(one_right_answer);
    reveal(leaves_nothing_open);
    let sem = anything_goes();
    assert((sem.policy.rel)(k.body[b].op, Seq::empty(), Seq::empty()));
}

/// A view of one byte is of its buffer alone.
proof fn lemma_one_buffer(b: nat)
    ensures
        forall|x: BufferId| #[trigger] touches(one_byte(b), x) == (x == BufferId(b)),
        lies_in(one_byte(b), BufferId(b)),
{
    reveal(lies_in);
    let v = one_byte(b);
    assert(v.cells[0].buffer == BufferId(b) && v.write_units[0].buffer == BufferId(b));
}

/// What `decisions_stored` asks where output 1 on card 2 and output 0 on card 1 rest on the
/// decision of body node 0: card 2 stores it.
proof fn lemma_kept_on_card_two(sem: Sem, f: ArgFrame, g: OperatorGraph, k: KernelContract)
    requires
        decisions_stored(sem, f, g, k),
        stores_from(g, k, 1, 0, BufferId(1)) && stores_from(g, k, 0, 0, BufferId(0))
            && buffer_device(f, BufferId(1)) != buffer_device(f, BufferId(0)),
    ensures
        stores_node_on(f, k, 0, buffer_device(f, BufferId(1))),
{
    hide(stores_from);
    hide(buffer_device);
    reveal(decisions_stored);
}

/// A kernel is refused that stores its choice on card 1 alone, and on card 2 a value that rests on
/// a choice.
proof fn lemma_choice_missing_on_card_two(sem: Sem, g: OperatorGraph, k: KernelContract)
    requires
        k.body.len() == 2 && kind_of(g, k.body[0].op) == Some(OpKind::Discrete) && rests_on(k, 0, 0)
            && rests_on(k, 1, 0),
        k.outputs.len() == 2 && k.outputs[0].source == Operand::Body(0) && k.outputs[1].source
            == Operand::Body(1),
        touches(k.outputs[0].view, BufferId(0)) && touches(k.outputs[1].view, BufferId(1)),
        forall|x: BufferId| #[trigger] touches(k.outputs[0].view, x) ==> x == BufferId(0),
    ensures
        !decisions_stored(sem, on_two_cards(), g, k),
{
    reveal(stores_node_on);
    let f = on_two_cards();
    assert(buffer_device(f, BufferId(0)) == DeviceId(1) && buffer_device(f, BufferId(1))
        == DeviceId(2));
    if decisions_stored(sem, f, g, k) {
        assert(stores_from(g, k, 1, 0, BufferId(1)) && stores_from(g, k, 0, 0, BufferId(0)));
        lemma_kept_on_card_two(sem, f, g, k);
        assert(stores_node_on(f, k, 0, DeviceId(2)));
        let (o, x) = choose|o: int, x: BufferId|
            0 <= o < k.outputs.len() && k.outputs[o].source == Operand::Body(0)
                && #[trigger] touches(k.outputs[o].view, x) && buffer_device(f, x) == DeviceId(2);
        assert(o == 0);
    }
}

/// Control: **a card that hides its choice.** Card 2 stores the weights that it made from its own
/// choice, and only card 1 stores a choice: nothing is there to compare, so the unit itself is
/// refused.
proof fn control_hidden_choice(sem: Sem, g: OperatorGraph)
    requires
        kind_of(g, OpId(0)) == Some(OpKind::Discrete),
    ensures
        !decisions_stored(sem, on_two_cards(), g, hider()),
{
    reveal(rests_on);
    let k = hider();
    assert(rests_on(k, 0, 0));
    assert(k.body[1].args[0] == Operand::Body(0));
    assert(rests_on(k, 1, 0));
    lemma_one_buffer(0);
    lemma_one_buffer(1);
    assert(k.outputs[0].view == one_byte(0) && k.outputs[1].view == one_byte(1));
    lemma_choice_missing_on_card_two(sem, g, k);
}

/// The kernel of [`decider`] that stores its decision on card 1 alone, and on card 2 what it
/// computed from it.
spec fn hider() -> KernelContract {
    let k = decider();
    KernelContract {
        body: seq![
            k.body[0],
            BodyNode { op: OpId(1), args: seq![Operand::Body(0)], len: plain(constant_linear(1)) },
        ],
        outputs: seq![stored_in(0), Output { source: Operand::Body(1), ..stored_in(1) }],
        ..k
    }
}

/// Control: **a choice hidden behind the item before.** Card 2 stores weights that go on from the
/// item before, and that may have come from a choice of its own: they count as resting on it.
proof fn control_choice_behind_a_carry(sem: Sem, g: OperatorGraph)
    requires
        kind_of(g, OpId(0)) == Some(OpKind::Discrete),
    ensures
        !decisions_stored(sem, on_two_cards(), g, carrier()),
{
    reveal(rests_on);
    let k = carrier();
    assert(rests_on(k, 0, 0));
    assert(k.body[1].args[0] is Carry);
    assert(rests_on(k, 1, 0));
    lemma_one_buffer(0);
    lemma_one_buffer(1);
    assert(k.outputs[0].view == one_byte(0) && k.outputs[1].view == one_byte(1));
    lemma_choice_missing_on_card_two(sem, g, k);
}

/// [`hider`], whose weights go on from the weights of the item before.
spec fn carrier() -> KernelContract {
    let k = hider();
    KernelContract {
        body: seq![
            k.body[0],
            BodyNode {
                op: OpId(1),
                args: seq![Operand::Carry { init: 0, body: 1, cont: plain(constant_linear(0)) }],
                len: plain(constant_linear(1)),
            },
        ],
        ..k
    }
}

/// Control: **a choice hidden behind the items up to this one.** Card 2 stores weights that it made
/// from a port's members and from values of the call's own items, and one of those may be a choice
/// of its own: they count as resting on it.
proof fn control_choice_behind_an_extended_operand(sem: Sem, g: OperatorGraph)
    requires
        kind_of(g, OpId(0)) == Some(OpKind::Discrete),
    ensures
        !decisions_stored(sem, on_two_cards(), g, extender()),
{
    reveal(rests_on);
    let k = extender();
    assert(rests_on(k, 0, 0));
    assert(k.body[1].args[0] is Extended);
    assert(rests_on(k, 1, 0));
    lemma_one_buffer(0);
    lemma_one_buffer(1);
    assert(k.outputs[0].view == one_byte(0) && k.outputs[1].view == one_byte(1));
    lemma_choice_missing_on_card_two(sem, g, k);
}

/// [`hider`], whose weights are made from the choices of the items up to this one.
spec fn extender() -> KernelContract {
    let k = hider();
    KernelContract {
        body: seq![
            k.body[0],
            BodyNode {
                op: OpId(1),
                args: seq![
                    Operand::Extended {
                        init: 0,
                        body: 0,
                        count: plain(constant_linear(1)),
                        own: up_to_reader(),
                    },
                ],
                len: plain(constant_linear(1)),
            },
        ],
        ..k
    }
}

/// **The kernel that stores its decision on both cards is taken.**
proof fn honest_kernel_stores(sem: Sem, g: OperatorGraph)
    ensures
        decisions_stored(sem, on_two_cards(), g, decider()),
{
    reveal(stores_node_on);
    reveal(lies_in);
    reveal(decisions_stored);
    let (f, k) = (on_two_cards(), decider());
    assert forall|o: int, b: int, x: BufferId| #[trigger]
        stores_from(g, k, o, b, x) implies stores_node_on(f, k, b, buffer_device(f, x)) by {
        assert(b == 0);
        assert(k.outputs[o].source == Operand::Body(0) && touches(k.outputs[o].view, x));
    }
    assert(k.outputs[0].view == one_byte(0) && k.outputs[1].view == one_byte(1));
    assert(lies_in(one_byte(0), BufferId(0)) && lies_in(one_byte(1), BufferId(1)));
}

/// A view of one byte has one place.
proof fn lemma_one_place(m: Mem, args: Args, b: nat, p: Point)
    requires
        point_ok(m, args, one_byte(b), p),
    ensures
        p == seq![0int, 0int, 0int],
{
    let v = one_byte(b);
    lemma_constant(m, args, p, 1);
    assert(v.bounds[0] == constant_linear(1) && v.bounds[1] == constant_linear(1) && v.bounds[2]
        == constant_linear(1));
    assert(p =~= seq![0int, 0int, 0int]);
}

/// Two cards that took the same expert hold one number at each place.
proof fn lemma_same_byte_everywhere(x: u8, b: nat, p: Point)
    requires
        b < 2 && point_ok(held(x, x), two_bases(), one_byte(b), p),
    ensures
        view_scalar(bytes_are_numbers(), held(x, x), two_bases(), one_byte(b), p) == Some(
            Scalar::Finite(x as real),
        ),
{
    lemma_one_place(held(x, x), two_bases(), b, p);
    lemma_held_byte(x, x, b);
}

/// **The same two cards pass when they took the same expert.** So the condition is met by a unit
/// that decides on each card, and refuses no such unit as such.
proof fn honest_cards_match(g: OperatorGraph, x: u8, i: int)
    ensures
        decisions_match(anything_goes(), on_two_cards(), g, decider(), decided(x, x), i),
{
    reveal(decisions_match);
    let (k, ev) = (decider(), decided(x, x));
    assert(exit(ev) == held(x, x) && ev.args == two_bases());
    assert forall|o: int, p: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            p,
        ) implies view_scalar(bytes_are_numbers(), exit(ev), ev.args, k.outputs[o].view, p) == Some(
        Scalar::Finite(x as real),
    ) by {
        assert(k.outputs[o].view == one_byte(o as nat));
        lemma_same_byte_everywhere(x, o as nat, p);
    }
}

} // verus!
