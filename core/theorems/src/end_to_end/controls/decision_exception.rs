//! Controls of `one_right_answer`, the one case in which a decision made on several devices need
//! not be compared. Two cards each choose the best of what was gathered: the honest kernel passes,
//! and each kernel that differs from it in one thing is refused. The launches run over the 8 items
//! of their class, and a step has as many of them as the first parameter says.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::decision::{bytes_are_numbers, lemma_constant, one_byte};
#[cfg(verus_keep_ghost)]
use crate::execution::run::past_run::{constant_linear, plain};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    AllocFrame, AllocId, BufferFrame, ParamRange, affine_uses_buffer, buffer_device, cells_in,
    view_loads,
};
use coral_spec::execution::plan_verifier::ArgFrame;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{BodyNode, Operand, port};
use coral_spec::execution::kernel_contract::{AtomicEvent, EventId, KernelContract, Output};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::{
    copied_beside, copies_operand, event_writes, leaves_nothing_open, lies_in, view_loads_no_word,
    made_from_copies, one_right_answer, params_in_range, places_within, places_within_or_idle,
    reads_a_copy, reads_copies_alone, same_box_but_items, writes_whole,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::OperatorSemantics;
use coral_spec::model::eval::{Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    Affine, Cell, DType, DeviceId, DimId, ParamId, Var, Word, WordKind, eval_affine, eval_linear,
    no_pin, point_ok, sum_strides, sum_terms, sum_words,
};
use coral_spec::execution::memory::{Args, BufferId, Linear, Mem, Point, View};
use vstd::prelude::*;

verus! {

/// Buffers 0 and 1 hold the choice of card 1 and of card 2; 2 what was found, on card 1; 3 and 4
/// its copies on card 1 and on card 2; and 5 the numbers that card 2 added up by itself.
spec fn frame() -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| p == ParamId(0), |p: ParamId| ParamRange { lo: 0, hi: 8 }),
        allocs: IMap::new(
            |a: AllocId| a.0 < 6,
            |a: AllocId|
                AllocFrame {
                    device: DeviceId(
                        if a.0 == 1 || a.0 == 4 || a.0 == 5 {
                            2
                        } else {
                            1
                        },
                    ),
                    tiles: seq![constant_linear(1)],
                },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 6,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// Item `i` of buffer `b` is its byte `i`, for the items below `n`.
spec fn items_of(b: nat, n: Linear) -> View {
    let cell = Cell {
        buffer: BufferId(b),
        offset: plain(
            Linear {
                constant: 0,
                terms: seq![(1int, Var::Dim(DimId(0)))],
                stride_terms: Seq::empty(),
            },
        ),
        dtype: DType { width: 1 },
    };
    View {
        bounds: seq![n, constant_linear(1), constant_linear(1)],
        cells: seq![cell],
        write_units: seq![cell],
        ..one_byte(b)
    }
}

/// The items that a step has: the first parameter.
spec fn live() -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Param(ParamId(0)))], stride_terms: Seq::empty() }
}

/// The items that a step has, in buffer `b`. The contract speaks of these.
spec fn some(b: nat) -> View {
    items_of(b, live())
}

/// All 8 items of the class, in buffer `b`. The launches run over these.
spec fn every(b: nat) -> View {
    items_of(b, constant_linear(8))
}

/// An event that reads `reads` and writes `writes` behind the events `preds`.
spec fn event(preds: Seq<EventId>, reads: Seq<View>, writes: Seq<View>) -> AtomicEvent {
    AtomicEvent {
        launches: Seq::empty(),
        preds,
        reads,
        writes,
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// The copy of what was found, at `v`.
spec fn copy_at(v: View) -> Output {
    Output { view: v, source: Operand::Input(0), live: Seq::empty(), pin: no_pin() }
}

/// The choice, stored at the items of buffer `b`.
spec fn list_in(b: nat) -> Output {
    Output { view: some(b), source: Operand::Body(0), live: Seq::empty(), pin: no_pin() }
}

/// What is read at buffer `a` and owned by a writer at buffer `b`.
spec fn read_here_owned_there(a: nat, b: nat) -> View {
    View { cells: some(a).cells, ..some(b) }
}

/// Every item of buffer `b`, each one byte behind its place.
spec fn a_byte_behind(b: nat) -> View {
    let cell = Cell {
        buffer: BufferId(b),
        offset: plain(
            Linear {
                constant: 1,
                terms: seq![(1int, Var::Dim(DimId(0)))],
                stride_terms: Seq::empty(),
            },
        ),
        dtype: DType { width: 1 },
    };
    View { cells: seq![cell], ..every(b) }
}

/// What is said of card 2, where the liars differ from the honest kernel.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs: plain cargo erases what reads it"))]
ghost struct CardTwo {
    /// What its choice reads.
    pub reads: View,
    /// The events that it waits for.
    pub preds: Seq<EventId>,
    /// Where the contract says that its copy of what was found stands.
    pub copy: View,
    /// Where its choice is written.
    pub writes: View,
}

/// The honest one: it reads its copy behind the gather, and writes its own list.
spec fn honest() -> CardTwo {
    CardTwo { reads: every(4), preds: seq![EventId(0)], copy: some(4), writes: every(1) }
}

/// Two cards choose from what was gathered: event 0 gathers, event 1 chooses on card 1 and event 2
/// on card 2, of which `two` says the rest.
spec fn chooser(two: CardTwo) -> KernelContract {
    KernelContract {
        events: seq![
            event(Seq::empty(), seq![every(2)], seq![every(3), every(4)]),
            event(seq![EventId(0)], seq![every(3)], seq![every(0)]),
            event(two.preds, seq![two.reads], seq![two.writes]),
        ],
        items: plain(live()),
        inputs: seq![port(some(2), plain(constant_linear(1)))],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: plain(constant_linear(1)) },
        ],
        outputs: seq![list_in(0), list_in(1), copy_at(some(3)), copy_at(two.copy)],
    }
}

/// Operators with one result each.
spec fn one_result() -> Sem {
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor| x == seq![0real],
            exact: |op: OpId, ins: Seq<Seq<Tensor>>| Some(seq![0real]),
        },
        codecs: bytes_are_numbers(),
    }
}

/// Items of a buffer lie in it alone, load no word, and are read and owned alike whatever their
/// number.
proof fn lemma_item_places(b: nat, n: Linear)
    ensures
        lies_in(items_of(b, n), BufferId(b)),
        forall|x: BufferId| #[trigger] lies_in(items_of(b, n), x) ==> x == BufferId(b),
        forall|x: BufferId| #[trigger]
            cells_in(items_of(b, n).write_units, x) == (x == BufferId(b)),
        view_loads_no_word(items_of(b, n)),
        items_of(b, n).cells == some(b).cells && items_of(b, n).write_units == some(b).write_units,
{
    reveal(lies_in);
    reveal(view_loads_no_word);
    let v = items_of(b, n);
    assert(v.cells[0].buffer == BufferId(b) && v.write_units[0].buffer == BufferId(b));
    assert forall|x: BufferId| !#[trigger] view_loads(v, x) by {
        assert(!affine_uses_buffer(v.cells[0].offset, x) && !affine_uses_buffer(
            v.write_units[0].offset,
            x,
        ));
    }
}

/// A place of `n` items: its item is below what `n` stands for.
proof fn lemma_place(b: nat, n: Linear, m: Mem, args: Args, p: Point)
    ensures
        point_ok(m, args, items_of(b, n), p) == (p.len() == 3 && (eval_linear(
            args,
            p,
            n,
        ) matches Some(c) && 0 <= p[0] < c) && p[1] == 0 && p[2] == 0),
{
    let v = items_of(b, n);
    lemma_constant(m, args, p, 1);
    assert(v.bounds[0] == n && v.bounds[1] == constant_linear(1) && v.bounds[2] == constant_linear(
        1,
    ));
    if point_ok(m, args, v, p) {
        assert(eval_linear(args, p, v.bounds[0]) is Some);
        assert(eval_linear(args, p, v.bounds[1]) is Some);
        assert(eval_linear(args, p, v.bounds[2]) is Some);
    }
}

/// The items of a step are the first parameter's, and at most 8.
proof fn lemma_live(m: Mem, args: Args, p: Point)
    requires
        params_in_range(frame(), args),
    ensures
        eval_linear(args, p, live()) == Some(args.ints[ParamId(0)]),
        eval_affine(m, args, p, plain(live())) == Some(args.ints[ParamId(0)]),
        0 <= args.ints[ParamId(0)] <= 8,
{
    reveal(params_in_range);
    let l = live();
    assert(frame().params.contains_key(ParamId(0)));
    reveal_with_fuel(sum_terms, 2);
    assert(l.terms[0].1 == Var::Param(ParamId(0)) && l.terms[0].0 == 1);
    assert(sum_terms(args, p, l.terms, 1) == Some(args.ints[ParamId(0)]));
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, p, plain(l).words, 0) == Some(0int));
}

/// A launch that reads every item of a copy reads the step's items of it, and item numbers that the
/// step does not have.
proof fn lemma_every_is_some_or_idle(two: CardTwo, b: nat)
    ensures
        places_within_or_idle(frame(), chooser(two), every(b), some(b)),
{
    reveal(places_within_or_idle);
    let k = chooser(two);
    assert forall|m: Mem, args: Args, p: Point|
        params_in_range(frame(), args) && #[trigger] point_ok(
            m,
            args,
            every(b),
            p,
        ) implies point_ok(m, args, some(b), p) || p.len() > 0 && k.items.words.len() == 0 && (
    eval_affine(m, args, Seq::empty(), k.items) matches Some(n) && p[0] >= n) by {
        assert(k.items.words.len() == 0);
        lemma_place(b, constant_linear(8), m, args, p);
        lemma_place(b, live(), m, args, p);
        lemma_live(m, args, p);
        lemma_live(m, args, Seq::empty());
    }
}

/// A launch that writes every item writes the step's items.
proof fn lemma_some_in_every(b: nat)
    ensures
        places_within(frame(), some(b), every(b)),
{
    reveal(places_within);
    assert forall|m: Mem, args: Args, p: Point|
        params_in_range(frame(), args) && #[trigger] point_ok(m, args, some(b), p) implies point_ok(
        m,
        args,
        every(b),
        p,
    ) by {
        lemma_place(b, constant_linear(8), m, args, p);
        lemma_place(b, live(), m, args, p);
        lemma_live(m, args, p);
        lemma_constant(m, args, p, 8);
    }
}

/// Which buffers each event of the chooser writes.
proof fn lemma_who_writes(two: CardTwo, j: int, x: BufferId)
    requires
        two.writes == every(1),
    ensures
        event_writes(chooser(two), j, x) == (j == 0 && (x == BufferId(3) || x == BufferId(4)) || j
            == 1 && x == BufferId(0) || j == 2 && x == BufferId(1)),
{
    reveal(event_writes);
    let k = chooser(two);
    lemma_item_places(0, constant_linear(8));
    lemma_item_places(1, constant_linear(8));
    lemma_item_places(3, constant_linear(8));
    lemma_item_places(4, constant_linear(8));
    assert(k.events[0].writes[0] == every(3) && k.events[0].writes[1] == every(4)
        && k.events[0].writes.len() == 2);
    assert(k.events[1].writes[0] == every(0) && k.events[1].writes.len() == 1);
    assert(k.events[2].writes[0] == every(1) && k.events[2].writes.len() == 1);
}

/// The copies of the one operand are outputs 2 and 3.
proof fn lemma_who_copies(two: CardTwo, a: int, c: int, x: BufferId)
    requires
        copies_operand(chooser(two), 0, a, c, x),
    ensures
        a == 0 && (c == 2 && x == BufferId(3) || c == 3 && lies_in(two.copy, x)),
{
    let k = chooser(two);
    lemma_item_places(3, live());
    assert(k.outputs[0].source == Operand::Body(0) && k.outputs[1].source == Operand::Body(0));
    assert(k.outputs[2].view == some(3) && k.outputs[3].view == two.copy);
}

/// The copy `q + 2`, for card `q + 1`, of a kernel that has the honest one's copies.
proof fn lemma_honest_copy(two: CardTwo, q: int)
    requires
        0 <= q < 2 && two.copy == some(4),
    ensures
        copies_operand(chooser(two), 0, 0, q + 2, BufferId((q + 3) as nat)),
{
    let k = chooser(two);
    lemma_item_places(2, live());
    lemma_item_places((q + 3) as nat, live());
    assert(k.body[0].args[0] == Operand::Input(0) && k.inputs[0].view == some(2));
    assert(k.outputs[q + 2] == copy_at(some((q + 3) as nat)));
}

/// **The honest kernel**: each card reads its gathered copy, every item of the class, of which the
/// step has some, and the operator has one result. Its choice need not be compared.
proof fn honest_choice_of_copies()
    ensures
        one_right_answer(one_result(), frame(), chooser(honest()), 0),
{
    reveal(made_from_copies);
    reveal(writes_whole);
    reveal(reads_copies_alone);
    reveal(reads_a_copy);
    reveal(copied_beside);
    reveal(same_box_but_items);
    let (sem, f, two) = (one_result(), frame(), honest());
    let k = chooser(two);
    reveal(one_right_answer);
    reveal(leaves_nothing_open);
    assert(k.outputs[2].source == Operand::Input(0) && k.outputs[3].source == Operand::Input(0));
    assert forall|o: int|
        0 <= o < k.outputs.len() && (#[trigger] k.outputs[o]).source == Operand::Body(
            0,
        ) implies made_from_copies(f, k, 0, o) by {
        let (x, own, j) = (BufferId(o as nat), BufferId((o + 3) as nat), o + 1);
        lemma_item_places(o as nat, live());
        lemma_item_places(o as nat, constant_linear(8));
        lemma_item_places((o + 3) as nat, constant_linear(8));
        assert(k.outputs[o].view == some(o as nat));
        assert(k.events[j].writes[0] == every(o as nat) && k.events[j].reads[0] == every(
            (o + 3) as nat,
        ));
        lemma_some_in_every(o as nat);
        assert(writes_whole(f, k, j, o));
        lemma_honest_copy(two, o);
        assert(k.outputs[o + 2].view == some((o + 3) as nat));
        lemma_every_is_some_or_idle(two, (o + 3) as nat);
        assert forall|i: int| #[trigger] event_writes(k, i, x) implies reads_copies_alone(
            f,
            k,
            0,
            i,
            x,
        ) by {
            lemma_who_writes(two, i, x);
            assert(i == j);
            assert(k.body[0].args.len() == 1);
            assert(copies_operand(k, 0, 0, o + 2, own) && buffer_device(f, own) == buffer_device(
                f,
                x,
            ));
            assert(copied_beside(f, k, 0, 0, x));
            assert(same_box_but_items(every((o + 3) as nat), some((o + 3) as nat)));
            assert(reads_a_copy(f, k, 0, k.events[j].reads[0]));
            assert forall|a: int, c: int, z: BufferId, w: int| #[trigger]
                copies_operand(k, 0, a, c, z) && buffer_device(f, z) == buffer_device(f, x)
                    && #[trigger] event_writes(k, w, z) implies k.events[j].preds.contains(
                EventId(w as nat),
            ) by {
                lemma_who_copies(two, a, c, z);
                lemma_item_places(4, live());
                lemma_who_writes(two, w, z);
                assert(k.events[j].preds[0] == EventId(0));
            }
        }
        assert(lies_in(k.outputs[o].view, x));
    }
}

/// What the exception asks of card 2, whose event 2 stores its choice in buffer 1.
proof fn lemma_asked_of_card_two(two: CardTwo)
    requires
        one_right_answer(one_result(), frame(), chooser(two), 0) && two.writes == every(1),
    ensures
        reads_copies_alone(frame(), chooser(two), 0, 2, BufferId(1)),
        reads_a_copy(frame(), chooser(two), 0, two.reads),
{
    reveal(made_from_copies);
    reveal(reads_copies_alone);
    let (f, k) = (frame(), chooser(two));
    reveal(one_right_answer);
    lemma_item_places(1, live());
    assert(k.outputs[1].source == Operand::Body(0) && k.outputs[1].view == some(1));
    assert(made_from_copies(f, k, 0, 1));
    lemma_who_writes(two, 2, BufferId(1));
    assert(reads_copies_alone(f, k, 0, 2, BufferId(1)));
    assert(k.events[2].reads[0] == two.reads);
}

/// A card that reads at another place than its copies is refused: the cells that it reads are those
/// of neither.
proof fn lemma_reads_elsewhere(two: CardTwo)
    requires
        two.writes == every(1) && two.reads.cells != some(3).cells && two.reads.cells
            != two.copy.cells,
    ensures
        !one_right_answer(one_result(), frame(), chooser(two), 0),
{
    reveal(reads_a_copy);
    if one_right_answer(one_result(), frame(), chooser(two), 0) {
        lemma_asked_of_card_two(two);
        let k = chooser(two);
        let (a, c, x) = choose|a: int, c: int, x: BufferId| #[trigger]
            copies_operand(k, 0, a, c, x) && two.reads.cells == k.outputs[c].view.cells
                && places_within_or_idle(frame(), k, two.reads, k.outputs[c].view);
        lemma_who_copies(two, a, c, x);
    }
}

/// Control: **the router split in two.** The scores come first, by an operator that rounds, and
/// then an exact choice of the best, which each card makes of the scores that it added up by
/// itself. Each choice is right by its card's numbers, and the cards part. Card 2 reads its own sum
/// (buffer 5) and no copy, so its choice has to be compared.
proof fn control_split_router()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            chooser(CardTwo { reads: every(5), ..honest() }),
            0,
        ),
{
    assert(every(5).cells[0].buffer == BufferId(5) && some(4).cells[0].buffer == BufferId(4)
        && some(3).cells[0].buffer == BufferId(3));
    lemma_reads_elsewhere(CardTwo { reads: every(5), ..honest() });
}

/// Control: **a byte behind the copy.** Card 2 reads in the buffer of its copy and past its place,
/// where another request's numbers may stand.
proof fn control_reads_behind_the_copy()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            chooser(CardTwo { reads: a_byte_behind(4), ..honest() }),
            0,
        ),
{
    assert(a_byte_behind(4).cells[0].offset.linear.constant == 1 && some(
        4,
    ).cells[0].offset.linear.constant == 0 && some(3).cells[0].offset.linear.constant == 0);
    lemma_reads_elsewhere(CardTwo { reads: a_byte_behind(4), ..honest() });
}

/// Control: **a copy that is said to be on card 2 and is read on card 1.** Its writer owns bytes of
/// card 2, and what is read of it are card 1's: card 1 would be held against itself.
proof fn control_copy_on_the_other_card()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            chooser(CardTwo { copy: read_here_owned_there(3, 4), ..honest() }),
            0,
        ),
{
    assert(every(4).cells[0].buffer == BufferId(4) && some(3).cells[0].buffer == BufferId(3));
    lemma_reads_elsewhere(CardTwo { copy: read_here_owned_there(3, 4), ..honest() });
}

/// Control: **an item of the step that no copy has.** What was found and its copies are said for
/// two items, and the step may have more: with three, card 2 reads an item that nobody copied.
proof fn control_live_row_outside_the_copy()
    ensures
        !one_right_answer(one_result(), frame(), of_two_items(), 0),
{
    reveal(made_from_copies);
    reveal(event_writes);
    reveal(reads_copies_alone);
    reveal(reads_a_copy);
    reveal(places_within_or_idle);
    reveal(params_in_range);
    let (f, k) = (frame(), of_two_items());
    if one_right_answer(one_result(), f, k, 0) {
        reveal(one_right_answer);
        lemma_item_places(1, live());
        lemma_item_places(1, constant_linear(8));
        assert(k.outputs[1].source == Operand::Body(0) && k.outputs[1].view == some(1));
        assert(made_from_copies(f, k, 0, 1));
        assert(k.events[2].writes[0] == every(1));
        assert(event_writes(k, 2, BufferId(1)));
        assert(reads_copies_alone(f, k, 0, 2, BufferId(1)));
        assert(k.events[2].reads[0] == every(4));
        let (a, c, x) = choose|a: int, c: int, x: BufferId| #[trigger]
            copies_operand(k, 0, a, c, x) && every(4).cells == k.outputs[c].view.cells
                && places_within_or_idle(f, k, every(4), k.outputs[c].view);
        assert(k.outputs[0].source == Operand::Body(0));
        assert(k.outputs[2].view == items_of(3, constant_linear(2)) && k.outputs[3].view
            == items_of(4, constant_linear(2)));
        assert(every(4).cells[0].buffer == BufferId(4) && items_of(
            3,
            constant_linear(2),
        ).cells[0].buffer == BufferId(3));
        let (m, args, p) = (
            Mem { bytes: IMap::empty() },
            Args { ints: IMap::new(|q: ParamId| true, |q: ParamId| 3int), base: IMap::empty() },
            seq![2int, 0int, 0int],
        );
        assert(params_in_range(f, args));
        lemma_place(4, constant_linear(8), m, args, p);
        lemma_place(4, constant_linear(2), m, args, p);
        lemma_constant(m, args, p, 8);
        lemma_constant(m, args, p, 2);
        lemma_live(m, args, Seq::empty());
        assert(point_ok(m, args, every(4), p) && !point_ok(
            m,
            args,
            items_of(4, constant_linear(2)),
            p,
        ));
    }
}

/// Control: **one number an item too many.** Card 2 reads the places of its copy, and beside each
/// item one place more. Of an item that no step has every place would be idle, and that one may be
/// a byte next to an item of the step.
proof fn control_reads_wider_items()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            chooser(CardTwo { reads: wider(4), ..honest() }),
            0,
        ),
{
    reveal(reads_a_copy);
    reveal(same_box_but_items);
    let two = CardTwo { reads: wider(4), ..honest() };
    let (f, k) = (frame(), chooser(two));
    if one_right_answer(one_result(), f, k, 0) {
        lemma_asked_of_card_two(two);
        let (a, c, x) = choose|a: int, c: int, x: BufferId| #[trigger]
            copies_operand(k, 0, a, c, x) && two.reads.cells == k.outputs[c].view.cells
                && same_box_but_items(two.reads, k.outputs[c].view);
        lemma_who_copies(two, a, c, x);
        assert(wider(4).bounds[2].constant == 2 && k.outputs[c].view.bounds[2].constant == 1);
    }
}

/// Every item of buffer `b`, with two numbers in each.
spec fn wider(b: nat) -> View {
    View { bounds: seq![constant_linear(8), constant_linear(1), constant_linear(2)], ..every(b) }
}

/// Control: **a count that a word gives.** The unit's items are counted when it begins, and the
/// word may be another one when card 2 reads: so no item counts as idle, and a launch over all 8
/// reads more than the copy has.
proof fn control_count_by_a_word()
    ensures
        !one_right_answer(one_result(), frame(), counted_by_a_word(), 0),
{
    reveal(made_from_copies);
    reveal(event_writes);
    reveal(reads_copies_alone);
    reveal(reads_a_copy);
    reveal(places_within_or_idle);
    reveal(params_in_range);
    let (f, k) = (frame(), counted_by_a_word());
    if one_right_answer(one_result(), f, k, 0) {
        reveal(one_right_answer);
        lemma_item_places(1, live());
        lemma_item_places(1, constant_linear(8));
        assert(k.outputs[1].source == Operand::Body(0) && k.outputs[1].view == some(1));
        assert(made_from_copies(f, k, 0, 1));
        assert(k.events[2].writes[0] == every(1));
        assert(event_writes(k, 2, BufferId(1)));
        assert(reads_copies_alone(f, k, 0, 2, BufferId(1)));
        assert(k.events[2].reads[0] == every(4));
        let (a, c, x) = choose|a: int, c: int, x: BufferId| #[trigger]
            copies_operand(k, 0, a, c, x) && every(4).cells == k.outputs[c].view.cells
                && places_within_or_idle(f, k, every(4), k.outputs[c].view);
        assert(k.outputs[0].source == Operand::Body(0));
        assert(k.outputs[2].view == some(3) && k.outputs[3].view == some(4));
        assert(every(4).cells[0].buffer == BufferId(4) && some(3).cells[0].buffer == BufferId(3));
        let (m, args, p) = (
            Mem { bytes: IMap::empty() },
            Args { ints: IMap::new(|q: ParamId| true, |q: ParamId| 3int), base: IMap::empty() },
            seq![5int, 0int, 0int],
        );
        assert(params_in_range(f, args));
        lemma_place(4, constant_linear(8), m, args, p);
        lemma_place(4, live(), m, args, p);
        lemma_constant(m, args, p, 8);
        lemma_live(m, args, p);
        assert(point_ok(m, args, every(4), p) && !point_ok(m, args, some(4), p));
        assert(k.items.words.len() == 1);
    }
}

/// The honest kernel, whose item count is the first byte of buffer 2.
spec fn counted_by_a_word() -> KernelContract {
    let count = Word { buffer: BufferId(2), index: constant_linear(0), kind: WordKind::U8 };
    KernelContract {
        items: Affine { linear: constant_linear(0), words: seq![(1int, count)] },
        ..chooser(honest())
    }
}

/// The honest kernel, but for the port and the copies, which have two items.
spec fn of_two_items() -> KernelContract {
    let k = chooser(honest());
    KernelContract {
        inputs: seq![port(items_of(2, constant_linear(2)), plain(constant_linear(1)))],
        outputs: seq![
            k.outputs[0],
            k.outputs[1],
            copy_at(items_of(3, constant_linear(2))),
            copy_at(items_of(4, constant_linear(2))),
        ],
        ..k
    }
}

/// Control: **an operator that leaves several results open**, over the same copies, such as
/// DeepSeek-V4's own choice of experts.
proof fn control_open_choice_of_copies(sem: Sem, ins: Seq<Seq<Tensor>>, x: Tensor)
    requires
        (sem.policy.rel)(OpId(0), ins, x) && (sem.policy.exact)(OpId(0), ins) is None,
    ensures
        !one_right_answer(sem, frame(), chooser(honest()), 0),
{
    reveal(one_right_answer);
    reveal(leaves_nothing_open);
}

/// Control: **a gather that the contract hides**: nothing says that the cards read the same.
proof fn control_hidden_gather()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            KernelContract {
                outputs: chooser(honest()).outputs.subrange(0, 2),
                ..chooser(honest())
            },
            0,
        ),
{
    reveal(made_from_copies);
    reveal(event_writes);
    reveal(reads_copies_alone);
    reveal(copied_beside);
    let (f, whole) = (frame(), chooser(honest()));
    let k = KernelContract { outputs: whole.outputs.subrange(0, 2), ..whole };
    if one_right_answer(one_result(), f, k, 0) {
        reveal(one_right_answer);
        lemma_item_places(1, live());
        assert(k.outputs[0] == whole.outputs[0] && k.outputs[1] == whole.outputs[1]);
        assert(k.outputs[1].source == Operand::Body(0) && k.outputs[1].view == some(1));
        assert(made_from_copies(f, k, 0, 1));
        lemma_who_writes(honest(), 2, BufferId(1));
        assert(event_writes(whole, 2, BufferId(1)));
        assert(event_writes(k, 2, BufferId(1)));
        assert(reads_copies_alone(f, k, 0, 2, BufferId(1)));
        assert(k.body[0].args.len() == 1);
        assert(copied_beside(f, k, 0, 0, BufferId(1)));
        let (c, z) = choose|c: int, z: BufferId| #[trigger]
            copies_operand(k, 0, 0, c, z) && buffer_device(f, z) == buffer_device(f, BufferId(1));
        assert(k.outputs[c].source == Operand::Body(0));
    }
}

/// Control: **the gather behind the choice.** The copies are right when the unit ends, and the
/// choice of card 2 did not wait for them: it read what lay there before.
proof fn control_gather_behind()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            chooser(CardTwo { preds: Seq::empty(), ..honest() }),
            0,
        ),
{
    reveal(reads_copies_alone);
    let two = CardTwo { preds: Seq::empty(), ..honest() };
    let (f, k) = (frame(), chooser(two));
    if one_right_answer(one_result(), f, k, 0) {
        lemma_asked_of_card_two(two);
        lemma_honest_copy(two, 1);
        assert(copies_operand(k, 0, 0, 3, BufferId(4)));
        lemma_who_writes(two, 0, BufferId(4));
        assert(buffer_device(f, BufferId(4)) == buffer_device(f, BufferId(1)));
        assert(k.events[2].preds.contains(EventId(0)));
    }
}

/// Control: **a list that nobody writes.** The contract says that card 2 stores the choice, and its
/// event writes at another place, buffer 5.
proof fn control_unwritten_list()
    ensures
        !one_right_answer(
            one_result(),
            frame(),
            chooser(CardTwo { writes: every(5), ..honest() }),
            0,
        ),
{
    reveal(made_from_copies);
    reveal(writes_whole);
    let (f, k) = (frame(), chooser(CardTwo { writes: every(5), ..honest() }));
    if one_right_answer(one_result(), f, k, 0) {
        reveal(one_right_answer);
        assert(k.outputs[1].source == Operand::Body(0) && k.outputs[1].view == some(1));
        assert(made_from_copies(f, k, 0, 1));
        let j = choose|j: int| #[trigger] writes_whole(f, k, j, 1);
        let v = choose|v: int|
            0 <= v < k.events[j].writes.len() && (#[trigger] k.events[j].writes[v]).write_units
                == k.outputs[1].view.write_units && places_within(
                f,
                k.outputs[1].view,
                k.events[j].writes[v],
            );
        let w = k.events[j].writes[v];
        assert(some(1).write_units[0].buffer == BufferId(1));
        assert(w == every(3) || w == every(4) || w == every(0) || w == every(5));
        assert(w.write_units[0].buffer != BufferId(1));
    }
}

} // verus!
