//! **One form for every output of a unit.** A plain output, one in blocks, a page's row, a scatter
//! by a word and the state after a token are all a view with index words, live terms and perhaps a
//! pin. What is asked of each is the same, and no table, page or request is named: the two general
//! rules say where the points are and that no two share a byte, and the rest says that what the
//! rules speak of is what the core reads.
//!
//! `out_exact` has these clauses. Beside each, what a wrong plan could do without it:
//!
//! 1. *The view's points and the elements that are asked for are one to one*
//!    (`PointsWanted::always`). It is the output's own live terms that ask: an element of an item
//!    that stores it would be stored nowhere, or an item would store what it says it does not.
//! 2. *A member has `len` elements*: the view's third bound is that number. The kernel stores a
//!    part of the value that the graph names.
//! 3. *Two elements never share a byte* (`keeps_elements_apart`), or the output is a copy's own
//!    leaf (`copy_leaf`), which names no byte that it stores in. Two tokens store in one row of a
//!    page, and one is lost.
//! 4. *What it owns is where its value lies* (`owns_its_cells`): each write unit is one of the
//!    cells. Else two outputs could store in one cell while each owns bytes elsewhere.
//! 5. *A cell that several elements share is shared by one whole block* (`cells_shared_whole`): two
//!    points whose bytes of it meet agree on each coordinate that its offset reads. Two blocks of
//!    codes have one scale because its stride is short.
//! 6. *Each coordinate after the element serves a cell* (`coordinates_serve`), where some cell is
//!    not the element's own: a cell reads it, or a guard ties it to one that a cell reads. All
//!    blocks have one scale, whose offset does not read the block at all: clause 5 asks nothing of
//!    it. *And it comes of the member or the element*, but for the pinned one. A block that the
//!    token's number gives is read by the scale's cell, and is one for all elements of the token.
//!    It asks that a guard names both, not that the guard fixes the one by the other: with block
//!    `b` equal to the token's number, a third guard `e + 9 - b >= 0` that always holds makes the
//!    clause pass, and all codes of a token have one scale. A view without coordinates after the
//!    element is asked nothing. Who reads the value is held to the same cells
//!    (`coral-plan-dataflow`).
//! 7. *The live terms are the view's first guards, and read the item alone* (`lives_lead`). The
//!    unit's proof takes an item for stored that has no point.
//! 8. *The pin is the view's own* (`pin_led`): its guards come after the live terms, over the
//!    view's fourth bound, and an entry fact loads each of their words. The proof and the view
//!    speak of two different requests, or the kernel finds the request by a word that no event
//!    declares.
//! 9. *Every offset has a value, and lies in its buffer* (`view_evaluates`, `view_fits_pre`). A
//!    word that nobody wrote takes its point out of all other clauses.
//! 10. *No event of the unit writes a word that the view, the name, a live term or the pin loads*
//!     (`out_words_kept`). The output is stored where the word said before the unit, or named by
//!     what it says after.
//!
//! What it does not say, and who does:
//! - *Which items ought to store.* An output whose live term never holds stores nothing, and
//!   passes. Who reads the value finds no source for it (`coral-plan-dataflow`).
//! - *That two items have two names.* It asks where a value goes, not that no other item has its
//!   name: `invocation_names_ok`.
//! - *That an event writes these bytes*: `outputs_in_writes` (`coral-plan-devices`).
//! - *That a unit with a leaf is a copy.* `copy_leaf` sees a contract without a body; whether its
//!   launch is a copy's hangs on the devices, which are not at hand here.
//! - *How many cells an element has*: `check_formats` (`coral-plan-verifier`), by the codec; and
//!   who reads the value finds no store with other cells than its own.
//! - *That the facts have a source.* With facts that no memory satisfies every clause here holds;
//!   the check of each fact's source refuses them (`reaching_defs_ok`).
//!
//! An honest output needs the unit's entry facts: that a list of slots names each slot once, that
//! the starts of the requests never fall. The two rules take them as they stand in the unit's first
//! event.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::coordinates_serve::*;
use crate::counts::*;
use crate::owned_cells::*;
use crate::port_points::UnitAsked;
use crate::unit::*;
use crate::unit_out::*;
use crate::unit_pairs::check_stores_in_one_buffer;
#[cfg(verus_keep_ghost)]
use crate::unit_pick::lemma_affine_prefix;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::wanted_points::*;
use crate::words::*;
use coral_plan_analysis::coverage::*;
use coral_plan_analysis::defined::*;
use coral_plan_analysis::evaluates::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_analysis::overlap::*;
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::room::*;
use coral_plan_analysis::table_words::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::word_range::index_below;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// What output `o` is asked to store, in members of `len` elements.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn out_wanted(k: KernelContract, o: int, len: int) -> PointsWanted {
    let x = k.outputs[o];
    PointsWanted {
        view: x.view,
        items: k.items,
        members: out_members(k, o),
        live: x.live,
        pin: x.pin,
        len,
        loads: Seq::empty(),
    }
}

/// The points at which the terms of an item are taken: the items, and with a pin every value of the
/// pinned coordinate.
// verus-lint: allow(no-new-open-spec): two cases
pub open spec fn item_box(items: Linear, pin: PinRef) -> Seq<Linear> {
    match pin.get() {
        None => seq![items],
        Some(p) => seq![items, lin_c(1), lin_c(1), p.count],
    }
}

/// The live terms are the first guards of the view, and read the item alone, or the item and the
/// pinned coordinate.
#[verifier::opaque]
pub open spec fn lives_lead(x: Output) -> bool {
    &&& x.live.len() <= x.view.guards.len()
    &&& forall|l: int|
        0 <= l < x.live.len() ==> x.view.guards[l] == #[trigger] x.live[l] && match x.pin.get() {
            None => affine_dims_below(x.live[l], 1),
            Some(_) => affine_pinned(x.live[l], 1),
        }
}

/// Some fact of `pre` loads the word `w` at every point of the box `bs`.
#[verifier::opaque]
pub open spec fn word_required(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    bs: Seq<Linear>,
    w: Word,
) -> bool {
    exists|i: int| 0 <= i < pre.len() && word_tabled(ps, bs, #[trigger] pre[i].den(), w)
}

/// Pin `p` of output `x` is the view's own: its guards follow the live terms and read the item and
/// the pinned coordinate, which has the view's fourth bound, and the facts `pre` load each of their
/// words.
#[verifier::opaque]
pub open spec fn pin_led(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    items: Linear,
    x: Output,
    p: Pin,
) -> bool {
    let at = x.live.len();
    &&& x.view.bounds.len() > 3 && x.view.bounds[3] == p.count && linear_dims_below(p.count, 0)
    &&& at + p.guards.len() <= x.view.guards.len()
    &&& forall|g: int|
        0 <= g < p.guards.len() ==> x.view.guards[at + g] == #[trigger] p.guards[g]
            && affine_pinned(p.guards[g], 1)
    &&& forall|g: int, t: int|
        0 <= g < p.guards.len() && 0 <= t < p.guards[g].words.len() ==> word_required(
            ps,
            pre,
            item_box(items, x.pin),
            (#[trigger] p.guards[g].words[t]).1,
        )
}

/// The terms `gs` load words only from buffers that the unit never writes, over the box `bs`.
#[verifier::opaque]
pub open spec fn terms_kept(
    f: FrameData,
    es: Seq<EventData>,
    gs: Seq<AffineData>,
    bs: Seq<Linear>,
) -> bool {
    forall|g: int| 0 <= g < gs.len() ==> offset_kept(f, es, #[trigger] gs[g], bs)
}

/// No event of the unit writes a word that output `o` loads: its view, its name at the points of
/// the view, and its live terms and pin at the items.
#[verifier::opaque]
pub open spec fn out_words_kept(f: FrameData, k: ContractData, b: BindingData, o: int) -> bool {
    let (es, x, t) = (k.events@, k.outputs@[o], b.outputs@[o]);
    let (vb, ib) = (linears_den(x.view.bounds@), item_box(k.items.den().linear, x.den().pin));
    &&& k.items.den().words.len() == 0 && linear_dims_below(k.items.den().linear, 0)
    &&& view_kept(f, es, x.view)
    &&& offset_kept(f, es, t.group, vb) && offset_kept(f, es, t.index, vb) && offset_kept(
        f,
        es,
        t.element,
        vb,
    )
    &&& terms_kept(f, es, x.live@, ib)
    &&& x.pin matches Some(p) ==> terms_kept(f, es, p.guards@, ib)
}

/// Two elements of output `o` share no byte. A copy's output that names no byte of its own is
/// stored by the copy's one write.
// verus-lint: allow(no-new-open-spec): two cases
pub open spec fn stores_apart(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    k: KernelContract,
    o: int,
) -> bool {
    copy_leaf(k, o) || keeps_elements_apart(ps, pre, k.outputs[o].view)
}

/// Coordinate `d`.
// verus-lint: allow(no-new-open-spec): names one term
pub open spec fn coordinate(d: int) -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(d as nat)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// Points of the view whose bytes of the cell `c` meet agree on each coordinate that its offset
/// reads.
#[verifier::opaque]
pub open spec fn shared_whole(ps: Seq<Ivl>, pre: Seq<AssertData>, v: View, c: Cell) -> bool {
    forall|d: int|
        0 <= d < v.rank && #[trigger] affine_reads_dim(c.offset, d) ==> meet_only(
            ps,
            pre,
            cell_access(v, c, 0),
            cell_access(v, c, 0),
            Meeting::Says(coordinate(d), coordinate(d)),
        )
}

/// Every cell is a write unit, or `shared_whole`.
#[verifier::opaque]
pub open spec fn cells_shared_whole(ps: Seq<Ivl>, pre: Seq<AssertData>, v: View) -> bool {
    forall|c: int|
        0 <= c < v.cells.len() ==> v.write_units.contains(#[trigger] v.cells[c]) || shared_whole(
            ps,
            pre,
            v,
            v.cells[c],
        )
}

/// **Output `o`, whose values have `len` elements, stores each of them once**, wherever the facts
/// of the unit's first event hold.
#[verifier::opaque]
pub open spec fn out_exact(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    o: int,
    len: u64,
) -> bool {
    let (x, v) = (k.den().outputs[o], k.outputs@[o].view);
    let (ps, pre) = (f.params@, entry_facts(k.events@));
    &&& out_wanted(k.den(), o, len as int).always(ps, pre) && affine_dims_below(
        out_members(k.den(), o),
        1,
    )
    &&& x.view.bounds.len() >= 3 && x.view.bounds[2] == lin_c(len as int)
    &&& stores_apart(ps, pre, k.den(), o) && cells_shared_whole(ps, pre, x.view)
    &&& owns_its_cells(v) && coordinates_serve(x.view, x.pin.get() is Some) && lives_lead(x)
    &&& b.den().outputs[o].pin == x.pin
    &&& x.pin.get() matches Some(p) ==> pin_led(ps, pre, k.items.den().linear, x, p)
    &&& view_evaluates(f, v, pre) && view_fits_pre(f, v, pre)
    &&& out_words_kept(f, k, b, o)
}

// ---------------------------------------------------------------- Proofs: the points
/// A term that reads the item alone has the value without the pin that it has with it.
proof fn lemma_term_unpinned(m: Mem, args: Args, pin: PinRef, i: int, a: Affine)
    requires
        affine_dims_below(a, 1),
        pin_eval(m, args, pin, seq![i], a) is Some,
    ensures
        eval_affine(m, args, seq![i], a) == pin_eval(m, args, pin, seq![i], a),
{
    if let Some(p) = pin.get() {
        let q = pinned_at(m, args, p, i)->Some_0;
        lemma_affine_prefix(m, args, seq![i], pin_point(i, 0, q), a, 1);
    }
}

/// An item's member count, read without the pin as the core reads an output's, is the count that
/// was asked for.
proof fn lemma_count_unpinned(m: Mem, args: Args, w: PointsWanted, i: int)
    requires
        w.known(m, args),
        w.item(m, args, i),
        affine_dims_below(w.members, 1),
    ensures
        members_defined(m, args, port(w.view, w.members), i),
        w.count(m, args, i) == Some(member_count(m, args, port(w.view, w.members), i)),
{
    assert(w.count(m, args, i) matches Some(c) && c >= 0) by {
        reveal(PointsWanted::known);
    }
    lemma_no_pin();
    lemma_term_unpinned(m, args, w.pin, i, w.members);
}

/// Member counts and lengths.
proof fn lemma_exact_lens(h: Here, o: int, len: u64, w: PointsWanted)
    requires
        w == out_wanted(h.k, o, len as int),
        w.known(h.m, h.args),
        affine_dims_below(w.members, 1),
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some,
        w.view.bounds.len() >= 3 && w.view.bounds[2] == lin_c(len as int),
    ensures
        port_lens_ok(h.k, h.args, h.m, h.out(o), len),
        forall|i: int, j: int|
            #![trigger member_len(h.args, w.view, i, j)]
            member_len(h.args, w.view, i, j) == len,
{
    let (m, args) = (h.m, h.args);
    assert forall|i: int, j: int|
        #![trigger member_len(args, w.view, i, j)]
        #![trigger member_len_defined(args, w.view, i, j)]
        member_len(args, w.view, i, j) == len && member_len_defined(args, w.view, i, j) by {
        lemma_const_at(args, seq![i, j], len as int);
    }
    assert forall|i: int| 0 <= i < h.n() implies #[trigger] members_defined(
        m,
        args,
        h.out(o),
        i,
    ) by {
        lemma_count_unpinned(m, args, w, i);
    }
    reveal(port_lens_ok);
}

/// Item `i` is one that the unit has, and it stores output `o` exactly where it is asked to.
proof fn lemma_exact_item(h: Here, o: int, len: u64, i: int)
    requires
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some,
    ensures
        out_wanted(h.k, o, len as int).item(h.m, h.args, i) <==> 0 <= i < h.n(),
        out_wanted(h.k, o, len as int).stores(h.m, h.args, i) <==> live_at(
            h.m,
            h.args,
            h.k.outputs[o],
            i,
        ),
{
    reveal(PointsWanted::stores);
    let (w, x) = (out_wanted(h.k, o, len as int), h.k.outputs[o]);
    assert forall|l: int| 0 <= l < x.live.len() implies live_eval(
        h.m,
        h.args,
        x,
        #[trigger] x.live[l],
        i,
    ) == pin_eval(h.m, h.args, w.pin, seq![i], w.live[l]) by {}
}

/// Every element that an item stores has a point, and every point is of one.
proof fn lemma_exact_points(h: Here, o: int, len: u64, w: PointsWanted)
    requires
        w == out_wanted(h.k, o, len as int),
        w.reached(h.m, h.args) && w.asked_for(h.m, h.args) && w.known(h.m, h.args),
        affine_dims_below(w.members, 1),
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some,
        w.view.bounds.len() >= 3 && w.view.bounds[2] == lin_c(len as int),
    ensures
        out_points(h, o),
{
    let (m, args, v) = (h.m, h.args, w.view);
    lemma_exact_lens(h, o, len, w);
    assert forall|i: int, j: int, e: int|
        0 <= i < h.n() && live_at(m, args, h.k.outputs[o], i) && 0 <= j < member_count(
            m,
            args,
            h.out(o),
            i,
        ) && 0 <= e < member_len(args, v, i, j) implies #[trigger] has_point(
        m,
        args,
        v,
        i,
        j,
        e,
    ) by {
        lemma_exact_item(h, o, len, i);
        lemma_count_unpinned(m, args, w, i);
        assert(w.element(m, args, i, j, e));
        reveal(PointsWanted::reached);
    }
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies pt.len() >= 2 && 0 <= pt[0]
        < h.n() && 0 <= pt[1] < member_count(m, args, h.out(o), pt[0]) by {
        assert(pt.len() >= 3 && w.element(m, args, pt[0], pt[1], pt[2])) by {
            reveal(PointsWanted::asked_for);
        }
        lemma_exact_item(h, o, len, pt[0]);
        lemma_count_unpinned(m, args, w, pt[0]);
    }
    lemma_points_of(h, o);
}

/// Each live term has a value at every item.
proof fn lemma_exact_live(h: Here, o: int, len: u64, l: int)
    requires
        out_wanted(h.k, o, len as int).known(h.m, h.args),
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some,
        lives_lead(h.k.outputs[o]),
        0 <= l < h.k.outputs[o].live.len(),
    ensures
        live_ok(h, o, l),
{
    let (w, x) = (out_wanted(h.k, o, len as int), h.k.outputs[o]);
    assert forall|i: int| 0 <= i < h.n() implies (#[trigger] live_eval(
        h.m,
        h.args,
        x,
        x.live[l],
        i,
    )) is Some by {
        lemma_exact_item(h, o, len, i);
        reveal(PointsWanted::known);
        assert(w.item(h.m, h.args, i));
        assert(pin_eval(h.m, h.args, w.pin, seq![i], w.live[l]) is Some);
    }
    reveal(lives_lead);
    assert(x.view.guards[l] == x.live[l]);
    reveal(live_ok);
}

// ---------------------------------------------------------------- Proofs: the pin
/// The point of item `i` and pinned value `q` lies in the items' box.
proof fn lemma_item_boxed(args: Args, items: Affine, pin: PinRef, i: int, q: int)
    requires
        items.words.len() == 0 && linear_dims_below(items.linear, 0),
        eval_linear(args, Seq::empty(), items.linear) matches Some(n) && 0 <= i < n,
        pin.get() matches Some(p) ==> linear_dims_below(p.count, 0) && 0 <= q < pin_count(args, p),
    ensures
        pin.get() is None ==> at_box(args, seq![i], item_box(items.linear, pin)),
        pin.get() is Some ==> at_box(args, pin_point(i, 0, q), item_box(items.linear, pin)),
{
    let (l, bs) = (items.linear, item_box(items.linear, pin));
    match pin.get() {
        None => {
            lemma_linear_prefix(args, seq![i], Seq::empty(), l, 0);
            assert(in_box(args, seq![i], 1, bs)) by {
                assert(bs[0] == l);
            }
        },
        Some(p) => {
            let pt = pin_point(i, 0, q);
            lemma_linear_prefix(args, pt, Seq::empty(), l, 0);
            lemma_linear_prefix(args, pt, Seq::empty(), p.count, 0);
            lemma_const_at(args, pt, 1);
            assert(in_box(args, pt, 4, bs)) by {
                assert(bs[0] == l && bs[1] == lin_c(1) && bs[2] == lin_c(1) && bs[3] == p.count);
            }
        },
    }
}

/// A fact that loads a word at a point of the box has its bytes in its footprint.
proof fn lemma_tabled_loads(
    ps: Seq<Ivl>,
    bs: Seq<Linear>,
    a: MemAssert,
    w: Word,
    at: (Mem, Args, Point, Addr),
)
    requires
        word_tabled(ps, bs, a, w),
        params_in(at.1, ps),
        at_box(at.1, at.2, bs),
        word_bytes(at.1, at.2, w).contains(at.3),
    ensures
        footprint(at.0, at.1, a).contains(at.3),
{
    let (m, args, pt, z) = at;
    reveal(word_tabled);
    let (c, b) = choose|c: int, b: Linear| #[trigger]
        table_loads(a, w, c, b) && index_below(ps, less(w.index, c), b, bs);
    reveal(table_loads);
    let x = eval_linear(args, pt, less(w.index, c))->Some_0;
    let q = seq![x];
    assert(eval_linear(args, pt, less(w.index, c)) is Some && 0 <= x && eval_linear(
        args,
        q,
        b,
    ) is Some && x < eval_linear(args, q, b)->Some_0) by {
        reveal(index_below);
    }
    assert(eval_linear(args, pt, w.index) == Some(x + c)) by {
        reveal(eval_linear);
    }
    lemma_entry_index(args, x, c, w);
    assert(word_bytes(args, q, entry_at(w, c)).contains(z));
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(args, q, rank, bounds)) by {
                assert(bounds[0] == b);
            }
            assert(guards_hold(m, args, q, guards));
            let t = choose|t: int|
                0 <= t < conclusion.words.len() && (#[trigger] conclusion.words[t]).1 == entry_at(
                    w,
                    c,
                );
            assert(word_bytes(args, q, conclusion.words[t].1).contains(z));
            assert(affine_reads(args, q, conclusion).contains(z));
        },
        _ => {},
    }
}

/// An event of the unit reads the byte, or asks for a fact that loads it.
#[verifier::opaque]
spec fn event_knows(h: Here, z: Addr) -> bool {
    exists|j: int|
        0 <= j < h.k.events.len() && #[trigger] event_reads_or_requires(
            h.m,
            h.args,
            h.k.events[j],
            z,
        )
}

/// The unit's first event asks for a fact that loads the word.
proof fn lemma_required_known(
    h: Here,
    k: ContractData,
    ps: Seq<Ivl>,
    bs: Seq<Linear>,
    at: (Word, Point, Addr),
)
    requires
        h.k == k.den() && k.events@.len() > 0,
        word_required(ps, entry_facts(k.events@), bs, at.0),
        params_in(h.args, ps),
        at_box(h.args, at.1, bs),
        word_bytes(h.args, at.1, at.0).contains(at.2),
    ensures
        event_knows(h, at.2),
{
    let (es, (w, pt, z)) = (k.events@, at);
    let pre = entry_facts(es);
    reveal(word_required);
    let i = choose|i: int| 0 <= i < pre.len() && word_tabled(ps, bs, #[trigger] pre[i].den(), w);
    lemma_tabled_loads(ps, bs, pre[i].den(), w, (h.m, h.args, pt, z));
    assert(h.k.events.len() == es.len() && h.k.events[0] == es[0].den()) by {
        reveal(ContractData::den);
    }
    assert(es[0].den().int_pre.len() == pre.len() && es[0].den().int_pre[i] == pre[i].den()) by {
        reveal(EventData::den);
    }
    assert(event_reads_or_requires(h.m, h.args, h.k.events[0], z)) by {
        reveal(event_reads_or_requires);
        assert(footprint(h.m, h.args, h.k.events[0].int_pre[i]).contains(z));
    }
    reveal(event_knows);
}

/// A word that guard `g` of the pin loads at a point of the items' box is one that a fact requires.
proof fn lemma_pin_word_required(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    items: Linear,
    x: Output,
    p: Pin,
    at: (Args, Point, int, Addr),
) -> (w: Word)
    requires
        pin_led(ps, pre, items, x, p),
        0 <= at.2 < p.guards.len(),
        affine_reads(at.0, at.1, p.guards[at.2]).contains(at.3),
    ensures
        word_required(ps, pre, item_box(items, x.pin), w),
        word_bytes(at.0, at.1, w).contains(at.3),
{
    reveal(pin_led);
    let ws = p.guards[at.2].words;
    let t = choose|t: int|
        0 <= t < ws.len() && #[trigger] word_bytes(at.0, at.1, ws[t].1).contains(at.3);
    ws[t].1
}

/// Where a word of the pin is loaded: the item, the value of the coordinate, and the guard.
proof fn lemma_pin_word_at(args: Args, p: Pin, n: int, z: Addr) -> (at: (int, int, int))
    requires
        pin_words(args, p, n).contains(z),
    ensures
        0 <= at.0 < n && 0 <= at.1 < pin_count(args, p) && 0 <= at.2 < p.guards.len(),
        affine_reads(args, pin_point(at.0, 0, at.1), p.guards[at.2]).contains(z),
{
    let (i, q) = choose|i: int, q: int|
        0 <= i < n && 0 <= q < pin_count(args, p) && #[trigger] guards_reads(
            args,
            pin_point(i, 0, q),
            p.guards,
        ).contains(z);
    let g = choose|g: int|
        0 <= g < p.guards.len() && #[trigger] affine_reads(
            args,
            pin_point(i, 0, q),
            p.guards[g],
        ).contains(z);
    (i, q, g)
}

/// An event knows each word of the pin.
proof fn lemma_pin_word_known(h: Here, k: ContractData, ps: Seq<Ivl>, o: int, p: Pin, z: Addr)
    requires
        h.k == k.den() && k.events@.len() > 0,
        params_in(h.args, ps),
        h.k.items.words.len() == 0 && linear_dims_below(h.k.items.linear, 0),
        eval_linear(h.args, Seq::empty(), h.k.items.linear) == Some(h.n()),
        h.k.outputs[o].pin.get() == Some(p) && linear_dims_below(p.count, 0),
        pin_led(ps, entry_facts(k.events@), h.k.items.linear, h.k.outputs[o], p),
        pin_words(h.args, p, h.n()).contains(z),
    ensures
        event_knows(h, z),
{
    let (args, x, items) = (h.args, h.k.outputs[o], h.k.items);
    let (pre, bs) = (entry_facts(k.events@), item_box(items.linear, x.pin));
    let (i, q, g) = lemma_pin_word_at(args, p, h.n(), z);
    let pt = pin_point(i, 0, q);
    let w = lemma_pin_word_required(ps, pre, items.linear, x, p, (args, pt, g, z));
    lemma_item_boxed(args, items, x.pin, i, q);
    lemma_required_known(h, k, ps, bs, (w, pt, z));
}

/// The pin is the view's own, and an event knows its words.
proof fn lemma_exact_pin(h: Here, k: ContractData, ps: Seq<Ivl>, o: int, p: Pin)
    requires
        h.k == k.den() && k.events@.len() > 0,
        params_in(h.args, ps),
        h.k.items.words.len() == 0 && linear_dims_below(h.k.items.linear, 0),
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some,
        h.k.outputs[o].pin.get() == Some(p),
        h.k.outputs[o].view.rank == h.k.outputs[o].view.bounds.len(),
        pin_led(ps, entry_facts(k.events@), h.k.items.linear, h.k.outputs[o], p),
    ensures
        pin_bound(h.k, h.k.outputs[o].view, h.k.outputs[o].live.len(), p, h.args, h.m),
{
    let (args, x) = (h.args, h.k.outputs[o]);
    assert(eval_linear(args, Seq::empty(), h.k.items.linear) == Some(h.n())) by {
        reveal(sum_words);
    }
    assert(linear_dims_below(p.count, 0) && x.view.bounds.len() > 3 && x.view.bounds[3] == p.count
        && x.live.len() + p.guards.len() <= x.view.guards.len()) by {
        reveal(pin_led);
    }
    assert forall|z: Addr| #[trigger] pin_words(args, p, h.n()).contains(z) implies exists|j: int|
        0 <= j < h.k.events.len() && #[trigger] event_reads_or_requires(
            h.m,
            args,
            h.k.events[j],
            z,
        ) by {
        lemma_pin_word_known(h, k, ps, o, p, z);
        reveal(event_knows);
    }
    assert forall|g: int| 0 <= g < p.guards.len() implies x.view.guards[x.live.len() + g]
        == #[trigger] p.guards[g] && affine_pinned(p.guards[g], 1) by {
        reveal(pin_led);
    }
    reveal(pin_bound);
}

// ---------------------------------------------------------------- Proofs: at the entry
/// The parts of `out_exact` in the core's terms.
proof fn lemma_exact_at(h: Here, x: UnitIn, o: int, len: u64)
    requires
        x.at(h),
        0 <= o < x.k.outputs@.len() && o < x.b.outputs@.len(),
        out_exact(x.a.f, x.k, x.b, o, len),
    ensures
        ({
            let (c, w) = (h.k.outputs[o], out_wanted(h.k, o, len as int));
            &&& w.reached(h.m, h.args) && w.asked_for(h.m, h.args) && w.known(h.m, h.args)
            &&& affine_dims_below(w.members, 1)
            &&& c.view.bounds.len() >= 3 && c.view.bounds[2] == lin_c(len as int)
            &&& lives_lead(c) && h.b.outputs[o].pin == c.pin
            &&& c.view.rank == c.view.bounds.len()
            &&& view_injective(h.m, h.args, c.view) && view_defined(h.m, h.args, c.view)
            &&& h.k.items.words.len() == 0 && linear_dims_below(h.k.items.linear, 0)
        }),
{
    lemma_unit_in(h, x);
    lemma_out_data(x.k, x.b, o);
    reveal(out_exact);
    let (f, v, pre) = (x.a.f, x.k.outputs@[o].view, entry_facts(x.k.events@));
    let w = out_wanted(h.k, o, len as int);
    assert(w.exact(h.m, h.args)) by {
        reveal(PointsWanted::always);
    }
    if !copy_leaf(h.k, o) {
        lemma_elements_apart(f.params@, pre, v.den(), h.m, h.args);
    }
    lemma_frame_known(x.a.d, x.a.q, h.args, f);
    lemma_view_evaluates(h.m, h.args, f, v, pre);
    assert(v.den().rank == v.den().bounds.len()) by {
        reveal(view_evaluates);
        reveal(ViewData::den);
    }
    reveal(out_words_kept);
}

/// **An output that passes is covered** at the unit's entry.
pub proof fn lemma_exact_covered(h: Here, x: UnitIn, o: int, len: u64)
    requires
        x.at(h),
        0 <= o < x.k.outputs@.len() && o < x.b.outputs@.len(),
        out_exact(x.a.f, x.k, x.b, o, len),
        source_free(x.k.den(), o),
    ensures
        out_covered(h, o, len),
{
    lemma_unit_in(h, x);
    lemma_out_data(x.k, x.b, o);
    lemma_exact_at(h, x, o, len);
    let (c, w) = (h.k.outputs[o], out_wanted(h.k, o, len as int));
    lemma_exact_lens(h, o, len, w);
    lemma_exact_points(h, o, len, w);
    assert forall|l: int| 0 <= l < c.live.len() implies #[trigger] live_ok(h, o, l) by {
        lemma_exact_live(h, o, len, l);
    }
    if let Some(p) = c.pin.get() {
        assert(pin_led(x.a.f.params@, entry_facts(x.k.events@), h.k.items.linear, c, p)) by {
            reveal(out_exact);
        }
        lemma_exact_pin(h, x.k, x.a.f.params@, o, p);
    }
    reveal(out_covered);
}

// ---------------------------------------------------------------- Proofs: the words
/// No event of the unit writes a word that a kept term loads at a point of its box.
proof fn lemma_term_missed(x: UnitIn, a: AffineData, bs: Seq<Linear>, pt: Point, j: int, m: Mem)
    requires
        x.a.ok(),
        offset_kept(x.a.f, x.k.events@, a, bs),
        at_box(x.a.args, pt, bs),
        x.runs(j, m),
    ensures
        affine_reads(x.a.args, pt, a.den()).disjoint(x.writes(j, m)),
{
    let (es, r) = (x.k.events@, affine_reads(x.a.args, pt, a.den()));
    assert forall|z: Addr| r.contains(z) implies !x.writes(j, m).contains(z) by {
        lemma_offset_words(x.a, es, a, bs, pt, z);
        let b = choose|b: u64| #[trigger] unwritten(x.a.f, es, b) && x.a.bytes(b).contains(z);
        lemma_unwritten_missed(x.a, m, es, j, b, z);
    }
}

/// ... nor a word of kept terms.
proof fn lemma_terms_missed(
    x: UnitIn,
    gs: Seq<AffineData>,
    bs: Seq<Linear>,
    pt: Point,
    j: int,
    m: Mem,
)
    requires
        x.a.ok(),
        terms_kept(x.a.f, x.k.events@, gs, bs),
        at_box(x.a.args, pt, bs),
        x.runs(j, m),
    ensures
        guards_reads(x.a.args, pt, affines_den(gs)).disjoint(x.writes(j, m)),
{
    reveal(terms_kept);
    let (args, ds) = (x.a.args, affines_den(gs));
    assert forall|z: Addr| guards_reads(args, pt, ds).contains(z) implies !x.writes(j, m).contains(
        z,
    ) by {
        let g = choose|g: int|
            0 <= g < ds.len() && #[trigger] affine_reads(args, pt, ds[g]).contains(z);
        assert(ds[g] == gs[g].den());
        lemma_term_missed(x, gs[g], bs, pt, j, m);
    }
}

/// No event of the unit writes a word that the view or the name loads.
proof fn lemma_exact_name(x: UnitIn, o: int, j: int, m: Mem)
    requires
        x.a.ok(),
        0 <= o < x.k.outputs@.len() && o < x.b.outputs@.len(),
        out_words_kept(x.a.f, x.k, x.b, o),
        x.k.outputs@[o].view.rank == x.k.outputs@[o].view.bounds@.len(),
        x.runs(j, m),
    ensures
        view_words(x.a.args, x.k.outputs@[o].view.den(), x.b.outputs@[o].den()).disjoint(
            x.writes(j, m),
        ),
{
    let (args, es, v, t) = (x.a.args, x.k.events@, x.k.outputs@[o].view, x.b.outputs@[o]);
    let (vd, td, vb, ws) = (v.den(), t.den(), linears_den(v.bounds@), x.writes(j, m));
    reveal(out_words_kept);
    assert(vd.bounds == vb && vd.rank == vb.len()) by {
        reveal(ViewData::den);
    }
    let bare = TargetName { group: t_zero(), index: t_zero(), element: t_zero(), ..td };
    lemma_view_kept(x.a, m, es, j, v, bare);
    assert forall|z: Addr| #[trigger] view_words(args, vd, td).contains(z) implies !ws.contains(
        z,
    ) by {
        reveal(view_words);
        if view_index_words(args, vd).contains(z) {
            assert(view_words(args, vd, bare).contains(z));
        } else {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, vd.rank, vd.bounds) && target_reads(args, pt, td).contains(z);
            assert(at_box(args, pt, vb));
            lemma_term_missed(x, t.group, vb, pt, j, m);
            lemma_term_missed(x, t.index, vb, pt, j, m);
            lemma_term_missed(x, t.element, vb, pt, j, m);
        }
    }
}

/// A term that loads no word.
spec fn t_zero() -> Affine {
    Affine { linear: lin_c(0), words: Seq::empty() }
}

/// No event of the unit writes a word that live term `l` or the pin loads for item `i`.
proof fn lemma_exact_live_quiet(h: Here, x: UnitIn, o: int, at: (int, int), j: int, m: Mem)
    requires
        x.at(h),
        0 <= o < x.k.outputs@.len() && o < x.b.outputs@.len(),
        out_words_kept(x.a.f, x.k, x.b, o),
        h.k.outputs[o].pin.get() matches Some(p) ==> linear_dims_below(p.count, 0),
        0 <= at.0 < h.n() && 0 <= at.1 < h.k.outputs[o].live.len(),
        x.runs(j, m),
    ensures
        pin_reads(h.args, h.k.outputs[o].pin, at.0, h.k.outputs[o].live[at.1]).disjoint(
            x.writes(j, m),
        ),
{
    lemma_unit_in(h, x);
    lemma_out_data(x.k, x.b, o);
    reveal(out_words_kept);
    let ((i, l), args, c, d) = (at, h.args, h.k.outputs[o], x.k.outputs@[o]);
    let (items, ws) = (h.k.items, x.writes(j, m));
    let bs = item_box(items.linear, c.pin);
    assert(c.live[l] == d.live@[l].den());
    assert(offset_kept(x.a.f, x.k.events@, d.live@[l], bs)) by {
        reveal(terms_kept);
    }
    assert(eval_linear(args, Seq::empty(), items.linear) == Some(h.n())) by {
        reveal(sum_words);
    }
    match c.pin.get() {
        None => {
            lemma_item_boxed(args, items, c.pin, i, 0);
            lemma_term_missed(x, d.live@[l], bs, seq![i], j, m);
        },
        Some(p) => {
            assert(d.pin matches Some(y) && p == y.den()) by {
                lemma_no_pin();
                if let Some(y) = d.pin {
                    lemma_pinned(y.den());
                }
            }
            assert forall|z: Addr| #[trigger]
                pin_reads(args, c.pin, i, c.live[l]).contains(z) implies !ws.contains(z) by {
                let q = choose|q: int|
                    0 <= q < pin_count(args, p) && (#[trigger] guards_reads(
                        args,
                        pin_point(i, 0, q),
                        p.guards,
                    ).contains(z) || affine_reads(args, pin_point(i, 0, q), c.live[l]).contains(z));
                let pt = pin_point(i, 0, q);
                lemma_item_boxed(args, items, c.pin, i, q);
                lemma_term_missed(x, d.live@[l], bs, pt, j, m);
                lemma_terms_missed(x, d.pin->Some_0.guards@, bs, pt, j, m);
            }
        },
    }
}

/// **No event of the unit writes a word that an output that passes loads**: event `j`, from the
/// memory `m`.
pub proof fn lemma_exact_quiet(h: Here, x: UnitIn, o: int, len: u64, j: int, m: Mem)
    requires
        x.at(h),
        0 <= o < x.k.outputs@.len() && o < x.b.outputs@.len(),
        out_exact(x.a.f, x.k, x.b, o, len),
        x.runs(j, m),
    ensures
        out_quiet(h, o, x.writes(j, m)),
{
    lemma_unit_in(h, x);
    lemma_out_data(x.k, x.b, o);
    let (c, z) = (h.k.outputs[o], x.writes(j, m));
    assert(out_words_kept(x.a.f, x.k, x.b, o) && (c.pin.get() matches Some(p) ==> linear_dims_below(
        p.count,
        0,
    ))) by {
        reveal(out_exact);
        reveal(pin_led);
    }
    assert(x.k.outputs@[o].view.rank == x.k.outputs@[o].view.bounds@.len()) by {
        reveal(out_exact);
        reveal(view_evaluates);
    }
    lemma_exact_name(x, o, j, m);
    assert forall|i: int, l: int| 0 <= i < h.n() && 0 <= l < c.live.len() implies (
    #[trigger] pin_reads(h.args, c.pin, i, c.live[l])).disjoint(z) by {
        lemma_exact_live_quiet(h, x, o, (i, l), j, m);
    }
    reveal(out_quiet);
}

// ---------------------------------------------------------------- Executable
/// The live terms are not the view's first guards, or read more than the item.
pub const LIVE_NOT_FIRST: &'static str =
    "the terms that say which items store an output are not the first guards of its view, or read more than the item";

/// The pin is not the view's.
pub const PIN_NOT_THE_VIEWS: &'static str =
    "the pinned coordinate of an output is not its view's: another guard, bound or name, or a word that no entry fact loads";

/// The length is not the view's third bound.
pub const OUT_LENGTH: &'static str =
    "an output's members have not the number of elements that the graph gives its value";

/// Its points are not found.
pub const NOT_SHOWN: &'static str =
    "the points of an output are not shown to be one for each element that is asked for";

/// Two elements may share a byte.
pub const ELEMENTS_MEET: &'static str = "two elements of an output may be stored in one place";

/// A kernel's output has no write unit.
pub const STORES_NOTHING: &'static str =
    "an output names no byte that it stores in, and its unit is no copy: another output could store there unseen";

/// Two blocks may share a cell.
pub const BLOCKS_MEET: &'static str =
    "two blocks of an output may share a cell, such as a scale: its offset gives one place to two of them";

/// An offset may have no value or leave its buffer.
pub const OUT_OFFSET: &'static str =
    "an offset of an output may load a word that no entry fact gives, or leave its buffer";

/// A word may be written.
pub const OUT_WORD_WRITTEN: &'static str =
    "the unit may write an index word that an output, its name or its live terms load, or the word lies outside its table";

/// `linear_pinned` with one coordinate, soundly.
fn check_linear_pinned(l: &LinearData) -> (ok: bool)
    ensures
        ok ==> linear_pinned(l.den(), 1),
{
    let ghost d = l.den();
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            d == l.den(),
            forall|x: int|
                0 <= x < t ==> match (#[trigger] d.terms[x]).1 {
                    Var::Dim(y) => y.0 < 1 || y.0 == pin_dim(),
                    _ => true,
                },
        decreases l.terms@.len() - t,
    {
        assert(d.terms[t as int].1 == l.terms@[t as int].1.den());
        if let VarData::Dim(y) = &l.terms[t].1 {
            if *y != 0 && *y != 3 {
                return false;
            }
        }
        t += 1;
    }
    let mut t: usize = 0;
    while t < l.stride_terms.len()
        invariant
            t <= l.stride_terms@.len(),
            d == l.den(),
            forall|x: int|
                0 <= x < t ==> (#[trigger] d.stride_terms[x]).0.0 < 1 || d.stride_terms[x].0.0
                    == pin_dim(),
        decreases l.stride_terms@.len() - t,
    {
        let y = l.stride_terms[t].0;
        assert(d.stride_terms[t as int].0.0 == y as nat);
        if y != 0 && y != 3 {
            return false;
        }
        t += 1;
    }
    true
}

/// `affine_pinned` with one coordinate, soundly.
fn check_affine_pinned(a: &AffineData) -> (ok: bool)
    ensures
        ok ==> affine_pinned(a.den(), 1),
{
    let ghost d = a.den();
    if !check_linear_pinned(&a.linear) {
        return false;
    }
    let mut t: usize = 0;
    while t < a.words.len()
        invariant
            t <= a.words@.len(),
            d == a.den(),
            forall|x: int| 0 <= x < t ==> linear_pinned((#[trigger] d.words[x]).1.index, 1),
        decreases a.words@.len() - t,
    {
        assert(d.words[t as int].1.index == a.words@[t as int].1.index.den());
        if !check_linear_pinned(&a.words[t].1.index) {
            return false;
        }
        t += 1;
    }
    true
}

/// `lives_lead`, soundly.
fn check_lives_lead(x: &OutputData) -> (ok: bool)
    ensures
        ok ==> lives_lead(x.den()),
{
    let ghost d = x.den();
    proof {
        lemma_no_pin();
        if x.pin is Some {
            lemma_pinned(x.pin->Some_0.den());
        }
        reveal(ViewData::den);
        reveal(lives_lead);
    }
    if x.live.len() > x.view.guards.len() {
        return false;
    }
    let mut l: usize = 0;
    while l < x.live.len()
        invariant
            l <= x.live@.len() <= x.view.guards@.len(),
            d == x.den(),
            d.view.guards == affines_den(x.view.guards@),
            d.pin.get() is None <==> x.pin is None,
            forall|i: int|
                0 <= i < l ==> d.view.guards[i] == #[trigger] d.live[i] && match d.pin.get() {
                    None => affine_dims_below(d.live[i], 1),
                    Some(_) => affine_pinned(d.live[i], 1),
                },
        decreases x.live@.len() - l,
    {
        assert(d.live[l as int] == x.live@[l as int].den() && d.view.guards[l as int]
            == x.view.guards@[l as int].den());
        if !affine_eq(&x.live[l], &x.view.guards[l]) {
            return false;
        }
        let item = if x.pin.is_none() {
            affine_below(&x.live[l], 1)
        } else {
            check_affine_pinned(&x.live[l])
        };
        if !item {
            return false;
        }
        l += 1;
    }
    true
}

/// `item_box`, as plan data.
fn build_item_box(items: &LinearData, pin: &Option<PinData>) -> (r: Vec<LinearData>)
    ensures
        linears_den(r@) == item_box(items.den(), opt_pin(*pin)),
{
    let mut r = Vec::new();
    r.push(copy_linear(items));
    match pin {
        None => {
            proof {
                lemma_no_pin();
            }
            assert(linears_den(r@) =~= seq![items.den()]);
        },
        Some(p) => {
            proof {
                lemma_pinned(p.den());
            }
            r.push(build_const(1));
            r.push(build_const(1));
            r.push(copy_linear(&p.count));
            assert(linears_den(r@) =~= seq![items.den(), lin_c(1), lin_c(1), p.count.den()]);
        },
    }
    r
}

/// A constant.
fn build_const(c: i64) -> (r: LinearData)
    ensures
        r.den() == lin_c(c as int),
{
    let r = LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() };
    assert(r.den().terms =~= Seq::<(int, Var)>::empty());
    assert(r.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    r
}

/// `word_required`, soundly.
fn check_word_required(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    bs: &Vec<LinearData>,
    w: &WordData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> word_required(ps@, pre@, linears_den(bs@), w.den()),
{
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {
        if check_word_tabled(ps, bs, &pre[i], w, steps) {
            proof {
                reveal(word_required);
                assert(word_tabled(ps@, linears_den(bs@), pre@[i as int].den(), w.den()));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Every word of a guard of the pin is `word_required`.
fn check_pin_words(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    bs: &Vec<LinearData>,
    a: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> forall|t: int|
            0 <= t < a.den().words.len() ==> word_required(
                ps@,
                pre@,
                linears_den(bs@),
                (#[trigger] a.den().words[t]).1,
            ),
{
    let mut t: usize = 0;
    while t < a.words.len()
        invariant
            t <= a.words@.len(),
            forall|y: int|
                0 <= y < t ==> word_required(
                    ps@,
                    pre@,
                    linears_den(bs@),
                    (#[trigger] a.den().words[y]).1,
                ),
        decreases a.words@.len() - t,
    {
        assert(a.den().words[t as int].1 == a.words@[t as int].1.den());
        if !check_word_required(ps, pre, bs, &a.words[t].1, steps) {
            return false;
        }
        t += 1;
    }
    true
}

/// `pin_led` for output `x`, whose pin is `p`, soundly. `bs` is its `item_box`.
fn check_pin_led(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    items: &LinearData,
    x: &OutputData,
    p: &PinData,
    bs: &Vec<LinearData>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        x.pin == Some(*p),
        linears_den(bs@) == item_box(items.den(), x.den().pin),
    ensures
        ok ==> pin_led(ps@, pre@, items.den(), x.den(), p.den()),
{
    let ghost (d, pd) = (x.den(), p.den());
    proof {
        reveal(ViewData::den);
        reveal(pin_led);
    }
    if x.view.bounds.len() <= 3 || !linear_eq(&x.view.bounds[3], &p.count) || !linear_below(
        &p.count,
        0,
    ) {
        return false;
    }
    let (at, n, m) = (x.live.len(), p.guards.len(), x.view.guards.len());
    if at > m || n > m - at {
        return false;
    }
    let mut g: usize = 0;
    while g < n
        invariant
            g <= n == p.guards@.len(),
            at == x.live@.len(),
            at + n <= m == x.view.guards@.len(),
            d == x.den() && pd == p.den(),
            d.view.guards == affines_den(x.view.guards@),
            linears_den(bs@) == item_box(items.den(), d.pin),
            forall|i: int|
                0 <= i < g ==> d.view.guards[at + i] == #[trigger] pd.guards[i] && affine_pinned(
                    pd.guards[i],
                    1,
                ),
            forall|i: int, t: int|
                0 <= i < g && 0 <= t < pd.guards[i].words.len() ==> word_required(
                    ps@,
                    pre@,
                    item_box(items.den(), d.pin),
                    (#[trigger] pd.guards[i].words[t]).1,
                ),
        decreases n - g,
    {
        assert(pd.guards[g as int] == p.guards@[g as int].den() && d.view.guards[at + g]
            == x.view.guards@[at + g].den());
        if !affine_eq(&x.view.guards[at + g], &p.guards[g]) || !check_affine_pinned(&p.guards[g])
            || !check_pin_words(ps, pre, bs, &p.guards[g], steps) {
            return false;
        }
        g += 1;
    }
    true
}

/// The name has the output's pin.
fn check_same_pin(a: &Option<PinData>, b: &Option<PinData>) -> (ok: bool)
    ensures
        ok ==> opt_pin(*a) == opt_pin(*b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => { linear_eq(&x.count, &y.count) && affines_eq(&x.guards, &y.guards) },
        _ => false,
    }
}

/// `terms_kept`, soundly.
fn check_terms_kept(
    f: &FrameData,
    es: &Vec<EventData>,
    gs: &Vec<AffineData>,
    bs: &Vec<LinearData>,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> terms_kept(*f, es@, gs@, linears_den(bs@)),
{
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
            seen.right(*f, es@),
            forall|i: int| 0 <= i < g ==> offset_kept(*f, es@, #[trigger] gs@[i], linears_den(bs@)),
        decreases gs@.len() - g,
    {
        if !check_offset_kept(f, es, &gs[g], bs, seen, steps) {
            return false;
        }
        g += 1;
    }
    proof {
        reveal(terms_kept);
    }
    true
}

/// `out_words_kept`, soundly. `bs` is the output's `item_box`, and `seen` what was found of the
/// unit's writes.
pub fn check_out_words_kept(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    o: usize,
    bs: &Vec<LinearData>,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        o < k.outputs@.len() && o < b.outputs@.len(),
        old(seen).right(*f, k.events@),
        linears_den(bs@) == item_box(k.items.den().linear, k.outputs@[o as int].den().pin),
    ensures
        final(seen).right(*f, k.events@),
        ok ==> out_words_kept(*f, *k, *b, o as int),
{
    let (x, t, es) = (&k.outputs[o], &b.outputs[o], &k.events);
    let vb = &x.view.bounds;
    let ok = k.items.words.is_empty() && linear_below(&k.items.linear, 0) && check_view_kept(
        f,
        es,
        &x.view,
        seen,
        steps,
    ) && check_offset_kept(f, es, &t.group, vb, seen, steps) && check_offset_kept(
        f,
        es,
        &t.index,
        vb,
        seen,
        steps,
    ) && check_offset_kept(f, es, &t.element, vb, seen, steps) && check_terms_kept(
        f,
        es,
        &x.live,
        bs,
        seen,
        steps,
    ) && match &x.pin {
        None => true,
        Some(p) => check_terms_kept(f, es, &p.guards, bs, seen, steps),
    };
    proof {
        reveal(out_words_kept);
    }
    ok
}

/// `copy_leaf`, soundly.
fn check_copy_leaf(k: &ContractData, o: usize) -> (ok: bool)
    requires
        o < k.outputs@.len(),
    ensures
        ok ==> copy_leaf(k.den(), o as int),
{
    proof {
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
    }
    k.body.is_empty() && k.outputs[o].view.write_units.is_empty()
        && matches!(
        k.outputs[o].source,
        OperandData::Input(_)
    )
}

/// `keeps_elements_apart`, soundly.
pub fn check_elements_apart(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    v: &ViewData,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> keeps_elements_apart(ps@, pre@, v.den()),
{
    if !check_stores_in_one_buffer(v) {
        return false;
    }
    let n = v.write_units.len();
    let ghost d = v.den();
    assert(d.write_units == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    let facts = refs_of(pre);
    let mut k: usize = 0;
    while k < n
        invariant
            0 < n == v.write_units@.len(),
            k <= n,
            d == v.den() && d.write_units == cells_den(v.write_units@),
            listed(facts@) == pre@,
            forall|x: int, y: int|
                0 <= x < k && 0 <= y < n ==> #[trigger] meet_only(
                    ps@,
                    pre@,
                    cell_access(d, d.write_units[x], 0),
                    cell_access(d, d.write_units[y], 0),
                    of_units(x, y),
                ),
        decreases n - k,
    {
        let c = &v.write_units[k];
        let mut j: usize = 0;
        while j < n
            invariant
                k < n == v.write_units@.len(),
                j <= n,
                d == v.den() && d.write_units == cells_den(v.write_units@),
                *c == v.write_units@[k as int],
                listed(facts@) == pre@,
                forall|y: int|
                    0 <= y < j ==> #[trigger] meet_only(
                        ps@,
                        pre@,
                        cell_access(d, d.write_units[k as int], 0),
                        cell_access(d, d.write_units[y], 0),
                        of_units(k as int, y),
                    ),
            decreases n - j,
        {
            let w = if k == j {
                MeetingRef::SamePoint
            } else {
                MeetingRef::Never
            };
            let u = &v.write_units[j];
            assert(d.write_units[k as int] == c.den() && d.write_units[j as int] == u.den());
            if !asked.meet_only(
                ps,
                &facts,
                (cell_access_ref(v, c, 0), cell_access_ref(v, u, 0)),
                w,
                steps,
            ) {
                return false;
            }
            j += 1;
        }
        k += 1;
    }
    proof {
        reveal(keeps_elements_apart);
    }
    true
}

/// `coordinate`, as plan data.
fn build_coordinate(d: u64) -> (r: AffineData)
    ensures
        r.den() == coordinate(d as int),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((1, VarData::Dim(d)));
    let r = AffineData {
        linear: LinearData { constant: 0, terms, stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        let (a, b) = (r.den(), coordinate(d as int));
        assert(a.linear.terms =~= b.linear.terms);
        assert(a.linear.stride_terms =~= b.linear.stride_terms);
        assert(a.words =~= b.words);
    }
    r
}

/// `shared_whole` of cell `c`, soundly.
fn check_shared_whole(
    ps: &Vec<Ivl>,
    facts: &Vec<&AssertData>,
    v: &ViewData,
    c: &CellData,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> shared_whole(ps@, listed(facts@), v.den(), c.den()),
{
    let mut d: u64 = 0;
    while d < v.rank
        invariant
            d <= v.rank,
            forall|x: int|
                0 <= x < d && #[trigger] affine_reads_dim(c.den().offset, x) ==> meet_only(
                    ps@,
                    listed(facts@),
                    cell_access(v.den(), c.den(), 0),
                    cell_access(v.den(), c.den(), 0),
                    Meeting::Says(coordinate(x), coordinate(x)),
                ),
        decreases v.rank - d,
    {
        if check_affine_reads_dim(&c.offset, d) {
            let x = build_coordinate(d);
            let a = cell_access_ref(v, c, 0);
            if !asked.meet_only(ps, facts, (a, a), MeetingRef::Says(&x, &x), steps) {
                return false;
            }
        }
        d += 1;
    }
    proof {
        assert(v.den().rank == v.rank) by {
            reveal(ViewData::den);
        }
        reveal(shared_whole);
    }
    true
}

/// `cells_shared_whole`, soundly.
pub fn check_cells_shared_whole(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    v: &ViewData,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> cells_shared_whole(ps@, pre@, v.den()),
{
    let facts = refs_of(pre);
    let ghost d = v.den();
    assert(d.cells == cells_den(v.cells@) && d.write_units == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            d == v.den() && d.cells == cells_den(v.cells@),
            d.write_units == cells_den(v.write_units@),
            listed(facts@) == pre@,
            forall|x: int|
                0 <= x < c ==> d.write_units.contains(#[trigger] d.cells[x]) || shared_whole(
                    ps@,
                    pre@,
                    d,
                    d.cells[x],
                ),
        decreases v.cells@.len() - c,
    {
        assert(d.cells[c as int] == v.cells@[c as int].den());
        if !check_listed_cell(&v.write_units, &v.cells[c]) && !check_shared_whole(
            ps,
            &facts,
            v,
            &v.cells[c],
            asked,
            steps,
        ) {
            return false;
        }
        c += 1;
    }
    proof {
        reveal(cells_shared_whole);
    }
    true
}

/// The clauses of `out_exact` that are not of the two general rules: the length, the live terms,
/// the pin, the offsets and the words. `out` as `check_out_exact` has it; `seen`: what was found of
/// the unit's writes.
pub fn check_out_named(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    out: (usize, &AffineData, u64),
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        out.0 < k.outputs@.len() && out.0 < b.outputs@.len() && k.events@.len() > 0,
        out.1.den() == out_members(k.den(), out.0 as int),
        old(seen).right(*f, k.events@),
    ensures
        final(seen).right(*f, k.events@),
        r is Ok ==> ({
            let (o, len) = (out.0, out.2);
            let (x, v) = (k.den().outputs[o as int], k.outputs@[o as int].view);
            let (ps, pre) = (f.params@, entry_facts(k.events@));
            &&& affine_dims_below(out_members(k.den(), o as int), 1)
            &&& x.view.bounds.len() >= 3 && x.view.bounds[2] == lin_c(len as int)
            &&& owns_its_cells(v) && coordinates_serve(x.view, x.pin.get() is Some) && lives_lead(x)
            &&& b.den().outputs[o as int].pin == x.pin
            &&& x.pin.get() matches Some(p) ==> pin_led(ps, pre, k.items.den().linear, x, p)
            &&& view_evaluates(*f, v, pre) && view_fits_pre(*f, v, pre)
            &&& out_words_kept(*f, *k, *b, o as int)
        }),
{
    let (o, members, len) = out;
    let (x, pre) = (&k.outputs[o], &k.events[0].int_pre);
    proof {
        lemma_out_data(*k, *b, o as int);
        lemma_no_pin();
        if x.pin is Some {
            lemma_pinned(x.pin->Some_0.den());
        }
    }
    if x.view.bounds.len() < 3 || !check_is_constant_linear(&x.view.bounds[2], len as i128)
        || !affine_below(members, 1) {
        return Err(OUT_LENGTH);
    }
    assert(x.view.den().bounds == linears_den(x.view.bounds@)) by {
        reveal(ViewData::den);
    }
    if !check_owns_its_cells(&x.view, steps) {
        return Err(STORED_ELSEWHERE);
    }
    if !check_coordinates_serve(&x.view, x.pin.is_some()) {
        return Err(ONE_FOR_ALL);
    }
    if !check_lives_lead(x) {
        return Err(LIVE_NOT_FIRST);
    }
    let bs = build_item_box(&k.items.linear, &x.pin);
    if !check_same_pin(&b.outputs[o].pin, &x.pin) {
        return Err(PIN_NOT_THE_VIEWS);
    }
    if let Some(p) = &x.pin {
        if !check_pin_led(&f.params, pre, &k.items.linear, x, p, &bs, steps) {
            return Err(PIN_NOT_THE_VIEWS);
        }
    }
    if !check_view_evaluates(f, &x.view, pre, steps) || !check_view_fits_given_facts(
        f,
        &x.view,
        pre,
        steps,
    ) {
        return Err(OUT_OFFSET);
    }
    if !check_out_words_kept(f, k, b, o, &bs, seen, steps) {
        return Err(OUT_WORD_WRITTEN);
    }
    Ok(())
}

/// **The check** of `out_exact` at output `out.0`, or why not. `out`: the output, its member count,
/// and the elements that the graph gives a member; `u`: what the unit is asked under, and what was
/// found of its writes; `asked`: what was asked before.
pub fn check_out_exact(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    out: (usize, &AffineData, u64),
    u: &mut UnitAsked<'_>,
    asked: &mut StartAnswers,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        out.0 < k.outputs@.len() && out.0 < b.outputs@.len() && k.events@.len() > 0,
        out.1.den() == out_members(k.den(), out.0 as int),
        old(asked).points.knows(old(u).h) && old(u).of(*f, *k),
    ensures
        final(asked).points.knows(final(u).h) && final(u).of(*f, *k),
        r is Ok ==> out_exact(*f, *k, *b, out.0 as int, out.2),
{
    let (o, members, len) = out;
    let (x, pre) = (&k.outputs[o], &k.events[0].int_pre);
    check_out_named(f, k, b, out, &mut u.writes, steps)?;
    // `view_evaluates` says of every word that it has a value.
    let loads: Vec<AffineData> = Vec::new();
    let w = PointsWantedData {
        view: &x.view,
        items: &k.items,
        members,
        live: &x.live,
        pin: &x.pin,
        len,
        loads: &loads,
    };
    if !asked.points.ask(&u.h, &w, steps) {
        return Err(NOT_SHOWN);
    }
    if !check_copy_leaf(k, o) {
        if x.view.write_units.is_empty() {
            return Err(STORES_NOTHING);
        }
        if !check_elements_apart(&f.params, pre, &x.view, &mut asked.apart, steps) {
            return Err(ELEMENTS_MEET);
        }
    }
    if !check_cells_shared_whole(&f.params, pre, &x.view, &mut asked.apart, steps) {
        return Err(BLOCKS_MEET);
    }
    proof {
        lemma_out_data(*k, *b, o as int);
        assert(affines_den(loads@) =~= Seq::<Affine>::empty());
        assert(w.den() == out_wanted(k.den(), o as int, len as int));
        reveal(out_exact);
    }
    Ok(())
}

} // verus!
