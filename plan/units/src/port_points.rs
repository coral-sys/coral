//! **One port of a unit, whatever it is**: a weight, a row that a word picks, the pages of a
//! request's attention read whole, through a window or over a group, the state before a piece. It
//! passes if its points are one to one with what it asks for (`wanted_points`), the unit writes no
//! word that it, its count or its name loads, and its pin is known to the unit's first event
//! (`pin_loads`).
//!
//! The unit's proof reads three things of it, and they follow here once for all ports:
//! `port_covered` (every member has a count, a length and one point an element), `port_quiet` (no
//! event of the unit writes a word that the port loads) and `last_members` (a port that names its
//! members from a word of the token reads the last ones).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::coordinates_serve::*;
use crate::counts::*;
use crate::find_points::*;
use crate::kept_points::*;
use crate::key_forms::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::one_point;
use crate::pin_loads::*;
use crate::point_terms::*;
use crate::points_rule::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::wanted_points::*;
use crate::window_read::*;
use crate::words::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::coverage::lemma_linear_prefix;
use coral_plan_analysis::defined::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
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
/// What port `p` asks for.
// verus-lint: allow(no-new-open-spec): one value
pub open spec fn wanted_of_port(k: KernelContract, p: int, len: u64) -> PointsWanted {
    let q = k.inputs[p];
    PointsWanted {
        view: q.view,
        items: k.items,
        members: q.members,
        live: Seq::empty(),
        pin: q.pin,
        len: len as int,
        loads: cells_loads(q.view.cells),
    }
}

/// The words of `a`, each as a term.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn words_alone(a: Affine) -> Seq<Affine> {
    a.words.map_values(|t: (int, Word)| one_word(0, 1, t.1))
}

/// The words that the cells load, each as a term.
// verus-lint: allow(no-new-open-spec): one sum over the cells
pub open spec fn cells_loads(cs: Seq<Cell>) -> Seq<Affine>
    decreases cs.len(),
{
    if cs.len() == 0 {
        Seq::empty()
    } else {
        cells_loads(cs.drop_last()) + words_alone(cs.last().offset)
    }
}

/// Each cell lies in a buffer of the plan, and its offset reads coordinates and parameters that
/// there are.
#[verifier::opaque]
pub open spec fn cells_in_plan(f: FrameData, v: ViewData) -> bool {
    forall|k: int|
        0 <= k < v.cells@.len() ==> (#[trigger] v.cells@[k]).buffer.0 < f.buffers@.len()
            && linear_known(v.cells@[k].offset.linear.den(), v.rank as nat, f.params@.len())
}

/// The points at which the count of an item is read: the item, or the point `[i, 0, 0, q]` of a
/// pin.
// verus-lint: allow(no-new-open-spec): one of two lists
pub open spec fn count_box(k: ContractData, p: int) -> Seq<Linear> {
    match k.inputs@[p].pin {
        None => seq![k.items.linear.den()],
        Some(c) => seq![k.items.linear.den(), lin_c(1), lin_c(1), c.count.den()],
    }
}

/// The unit writes no word that the count or the pin loads.
#[verifier::opaque]
pub open spec fn count_kept(f: FrameData, k: ContractData, p: int) -> bool {
    let (es, q) = (k.events@, k.inputs@[p]);
    &&& offset_kept(f, es, q.members, count_box(k, p))
    &&& q.pin matches Some(c) ==> forall|g: int|
        0 <= g < c.guards@.len() ==> offset_kept(f, es, #[trigger] c.guards@[g], count_box(k, p))
}

/// The unit writes no word that the name loads.
#[verifier::opaque]
pub open spec fn name_words_kept(f: FrameData, k: ContractData, b: BindingData, p: int) -> bool {
    let (es, t) = (k.events@, b.inputs@[p]);
    let bs = linears_den(k.inputs@[p].view.bounds@);
    offset_kept(f, es, t.group, bs) && offset_kept(f, es, t.index, bs) && offset_kept(
        f,
        es,
        t.element,
        bs,
    )
}

/// The pin's guards are the view's first, its values are the bound of coordinate 3, and the first
/// event's facts consult its words.
#[verifier::opaque]
pub open spec fn pin_kept(f: FrameData, k: ContractData, p: int) -> bool {
    let q = k.inputs@[p];
    q.pin matches Some(c) ==> {
        &&& q.view.rank > 3 && q.view.bounds@[3].den() == c.count.den() && linear_dims_below(
            c.count.den(),
            0,
        )
        &&& c.guards@.len() <= q.view.guards@.len()
        &&& forall|g: int|
            0 <= g < c.guards@.len() ==> q.view.guards@[g].den() == (#[trigger] c.guards@[g]).den()
                && affine_pinned(c.guards@[g].den(), 1)
        &&& pin_loaded(f.params@, entry_facts(k.events@), k.items.linear, c)
    }
}

/// `last_members` at every item, wherever the facts hold.
#[verifier::opaque]
pub open spec fn last_always(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWanted,
    q: Port,
    t: TargetName,
) -> bool {
    forall|m: Mem, args: Args, i: int|
        #![trigger w.item(m, args, i), params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args) && w.item(m, args, i)
            ==> last_members(m, args, q, t, i)
}

/// What a port's contract says of it, whatever its values are called: this is asked once for each
/// contract of a plan, for the frame and the facts are the same at each unit that runs it.
#[verifier::opaque]
pub open spec fn port_in_contract(f: FrameData, k: ContractData, p: int, len: u64) -> bool {
    let (q, pre) = (k.inputs@[p], entry_facts(k.events@));
    &&& 0 <= p < k.inputs@.len() && k.events@.len() > 0 && q.zero@.len() == 0
    &&& k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0)
    &&& q.view.rank == q.view.bounds@.len() && q.view.rank >= 3 && q.view.bounds@[2].den() == lin_c(
        len as int,
    )
    &&& wanted_of_port(k.den(), p, len).always(f.params@, pre)
    &&& cells_in_plan(f, q.view) && coordinates_serve(q.view.den(), q.pin is Some) && view_kept(
        f,
        k.events@,
        q.view,
    )
    &&& count_kept(f, k, p) && pin_kept(f, k, p)
}

/// The name says which step a member is: it reads the item and the member, and the pinned
/// coordinate if there is one, and no element. So all elements of a member are of one value.
#[verifier::opaque]
pub open spec fn names_member(t: TargetData) -> bool {
    t.element.words@.len() == 0 && match t.pin {
        None => affine_dims_below(t.group.den(), 2) && affine_dims_below(t.index.den(), 2),
        Some(_) => affine_pinned(t.group.den(), 2) && affine_pinned(t.index.den(), 2),
    }
}

/// The term is one number for all items: it reads no item.
#[verifier::opaque]
pub open spec fn free_of_item(l: Linear) -> bool {
    l.stride_terms.len() == 0 && forall|k: int|
        0 <= k < l.terms.len() ==> match (#[trigger] l.terms[k]).1 {
            Var::Dim(d) => d.0 != 0,
            Var::Param(_) => true,
            _ => false,
        }
}

/// **The name of a pinned port is one for all tokens of a request**, as the cells are that the pin
/// finds: the member's number, or the first token of the request's piece by the pin's own list.
/// Only a name that counts from the token's first position reads the token (`from_token_word`), and
/// then `last_always` ties it to the member count.
// verus-lint: allow(no-new-open-spec): one of three forms
pub open spec fn names_first(q: PortData, t: TargetData) -> bool {
    q.pin matches Some(c) ==> from_token_word(t.index.den()) || (t.index.words@.len() == 0
        && free_of_item(t.index.linear.den())) || (c.guards@.len() > 0 && c.guards@[0].words@.len()
        > 0 && t.index.den() == one_word(0, 1, c.guards@[0].words@[0].1.den()))
}

/// What the unit's name for the port's values adds: the port's pin, words that the unit does not
/// write, and the last members where it counts from a word.
#[verifier::opaque]
pub open spec fn port_in_binding(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    p: int,
    len: u64,
) -> bool {
    let (q, t) = (k.inputs@[p], b.inputs@[p]);
    &&& p < b.inputs@.len() && t.den().pin == q.den().pin && names_member(t) && names_first(q, t)
    &&& name_words_kept(f, k, b, p)
    &&& last_always(
        f.params@,
        entry_facts(k.events@),
        wanted_of_port(k.den(), p, len),
        q.den(),
        t.den(),
    )
}

/// **Port `p`, whose values have `len` elements, passes.**
// verus-lint: allow(no-new-open-spec): two predicates
pub open spec fn port_shown(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    p: int,
    len: u64,
) -> bool {
    port_in_contract(f, k, p, len) && port_in_binding(f, k, b, p, len)
}

// ---------------------------------------------------------------- Proofs: what the unit has at its
// entry
/// The item count at any point, for a term that loads no word and reads no coordinate.
proof fn lemma_items_anywhere(m: Mem, args: Args, pt: Point, items: AffineData, i: int)
    requires
        items.words@.len() == 0 && linear_dims_below(items.linear.den(), 0),
        eval_affine(m, args, Seq::empty(), items.den()) matches Some(n) && 0 <= i < n,
    ensures
        eval_linear(args, pt, items.linear.den()) matches Some(n) && 0 <= i < n,
{
    let a = items.den();
    assert(a.words.len() == 0 && a.linear == items.linear.den());
    assert(sum_words(m, args, Seq::empty(), a.words, 0) == Some(0int));
    lemma_linear_prefix(args, pt, Seq::empty(), a.linear, 0);
}

/// The port's parts, denoted, and that the facts hold.
pub(crate) proof fn lemma_shown_parts(h: Here, x: UnitIn, p: int, len: u64)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, p, len),
    ensures
        0 <= p < x.k.inputs@.len() && p < x.b.inputs@.len(),
        h.k.inputs[p] == x.k.inputs@[p].den() && h.b.inputs[p] == x.b.inputs@[p].den(),
        h.k.inputs[p].view == x.k.inputs@[p].view.den(),
        h.k.inputs[p].zero.len() == 0 && h.b.inputs[p].pin == h.k.inputs[p].pin,
        h.k == x.k.den() && h.b == x.b.den() && h.args == x.a.args,
        h.k.items == x.k.items.den(),
        params_in(h.args, x.a.f.params@),
        ints_hold(asserts_den(entry_facts(x.k.events@)), h.m, h.args),
        wanted_of_port(h.k, p, len).exact(h.m, h.args),
        forall|i: int| #[trigger]
            wanted_of_port(h.k, p, len).item(h.m, h.args, i) <==> 0 <= i < h.n(),
        h.k.inputs[p].view.bounds.len() >= 3 && h.k.inputs[p].view.bounds[2] == lin_c(len as int),
{
    lemma_unit_in(h, x);
    reveal(port_in_contract);
    reveal(port_in_binding);
    reveal(ContractData::den);
    reveal(ViewData::den);
    assert(h.k.inputs[p] == x.k.inputs@[p].den());
    assert(h.k.inputs[p].zero.len() == x.k.inputs@[p].zero@.len());
    let w = wanted_of_port(h.k, p, len);
    assert(w.exact(h.m, h.args)) by {
        reveal(PointsWanted::always);
    }
}

/// An item that is asked for has a count of 0 or more.
proof fn lemma_item_counted(k: KernelContract, m: Mem, args: Args, p: int, len: u64, i: int)
    requires
        wanted_of_port(k, p, len).known(m, args) && wanted_of_port(k, p, len).item(m, args, i),
    ensures
        members_defined(m, args, k.inputs[p], i),
{
    reveal(PointsWanted::known);
}

/// A member has as many elements as bound 2 says, if that is a constant.
proof fn lemma_member_len(args: Args, v: View, len: u64, i: int, j: int)
    requires
        v.bounds.len() >= 3 && v.bounds[2] == lin_c(len as int),
    ensures
        member_len_defined(args, v, i, j) && member_len(args, v, i, j) == len,
{
    lemma_const_at(args, seq![i, j], len as int);
}

/// Every item has a count, and every member the value's length: from the statement alone.
proof fn lemma_exact_lens(k: KernelContract, m: Mem, args: Args, p: int, len: u64)
    requires
        wanted_of_port(k, p, len).known(m, args),
        forall|i: int| #[trigger]
            wanted_of_port(k, p, len).item(m, args, i) <==> 0 <= i < item_count(m, args, k),
        k.inputs[p].view.bounds.len() >= 3 && k.inputs[p].view.bounds[2] == lin_c(len as int),
    ensures
        port_lens_ok(k, args, m, k.inputs[p], len),
{
    let (q, w) = (k.inputs[p], wanted_of_port(k, p, len));
    reveal(port_lens_ok);
    assert forall|i: int| 0 <= i < item_count(m, args, k) implies #[trigger] members_defined(
        m,
        args,
        q,
        i,
    ) by {
        assert(w.item(m, args, i));
        lemma_item_counted(k, m, args, p, len, i);
    }
    assert forall|i: int, j: int|
        0 <= i < item_count(m, args, k) && 0 <= j < member_count(
            m,
            args,
            q,
            i,
        ) implies #[trigger] member_len_defined(args, q.view, i, j) && member_len(
        args,
        q.view,
        i,
        j,
    ) == len by {
        lemma_member_len(args, q.view, len, i, j);
    }
}

/// An element of a member is one that is asked for.
proof fn lemma_element_asked(
    k: KernelContract,
    m: Mem,
    args: Args,
    p: int,
    len: u64,
    at: (int, int, int),
)
    requires
        wanted_of_port(k, p, len).known(m, args) && wanted_of_port(k, p, len).item(m, args, at.0),
        k.inputs[p].view.bounds.len() >= 3 && k.inputs[p].view.bounds[2] == lin_c(len as int),
        0 <= at.1 < member_count(m, args, k.inputs[p], at.0),
        0 <= at.2 < member_len(args, k.inputs[p].view, at.0, at.1),
    ensures
        wanted_of_port(k, p, len).element(m, args, at.0, at.1, at.2),
{
    let w = wanted_of_port(k, p, len);
    assert(w.stores(m, args, at.0)) by {
        reveal(PointsWanted::stores);
    }
    assert(w.count(m, args, at.0) is Some) by {
        reveal(PointsWanted::known);
    }
    assert(at.2 < len) by {
        lemma_const_at(args, seq![at.0, at.1], len as int);
    }
}

/// So it has a point.
proof fn lemma_asked_reached(w: PointsWanted, m: Mem, args: Args, i: int, j: int, e: int)
    requires
        w.reached(m, args) && w.element(m, args, i, j, e),
    ensures
        has_point(m, args, w.view, i, j, e),
{
    reveal(PointsWanted::reached);
}

/// **A port that passes is covered.**
pub proof fn lemma_shown_covered(h: Here, x: UnitIn, p: int, len: u64)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, p, len),
    ensures
        port_covered(h, p, len),
{
    lemma_shown_parts(h, x, p, len);
    lemma_exact_lens(h.k, h.m, h.args, p, len);
    let q = h.k.inputs[p];
    assert forall|i: int, j: int, e: int|
        0 <= i < h.n() && 0 <= j < member_count(h.m, h.args, q, i) && 0 <= e < member_len(
            h.args,
            q.view,
            i,
            j,
        ) implies #[trigger] has_point(h.m, h.args, q.view, i, j, e) by {
        assert(wanted_of_port(h.k, p, len).item(h.m, h.args, i));
        lemma_element_asked(h.k, h.m, h.args, p, len, (i, j, e));
        lemma_asked_reached(wanted_of_port(h.k, p, len), h.m, h.args, i, j, e);
    }
    if q.pin.get() is Some {
        lemma_shown_pin(h, x, p, len);
    }
    reveal(port_covered);
}

/// The unit's first event needs the facts of the entry.
proof fn lemma_first_event(h: Here, x: UnitIn)
    requires
        h.k == x.k.den() && x.k.events@.len() > 0,
    ensures
        h.k.events.len() > 0 && h.k.events[0].int_pre =~= asserts_den(entry_facts(x.k.events@)),
{
    reveal(ContractData::den);
    reveal(EventData::den);
}

/// What a port that passes says of its counts.
pub(crate) proof fn lemma_shown_counts(x: UnitIn, p: int, len: u64)
    requires
        port_shown(x.a.f, x.k, x.b, p, len),
    ensures
        x.k.events@.len() > 0 && count_kept(x.a.f, x.k, p),
        linear_dims_below(x.k.items.linear.den(), 0) && x.k.items.words@.len() == 0,
        x.k.inputs@[p].pin matches Some(c) ==> linear_dims_below(c.count.den(), 0) && pin_loaded(
            x.a.f.params@,
            entry_facts(x.k.events@),
            x.k.items.linear,
            c,
        ),
{
    reveal(port_in_contract);
    reveal(pin_kept);
}

/// A word that a fact of the entry consults is one that the first event asks a fact about.
proof fn lemma_first_event_asks(h: Here, x: UnitIn, y: At, z: Addr)
    requires
        h.k == x.k.den() && x.k.events@.len() > 0 && y.m == h.m && y.args == h.args,
        facts_load(entry_facts(x.k.events@), y, z),
    ensures
        h.k.events.len() > 0 && event_reads_or_requires(h.m, h.args, h.k.events[0], z),
{
    reveal(facts_load);
    let pre = entry_facts(x.k.events@);
    lemma_first_event(h, x);
    let f = choose|f: int|
        0 <= f < pre.len() && #[trigger] footprint(y.m, y.args, asserts_den(pre)[f]).contains(z);
    assert(footprint(h.m, h.args, h.k.events[0].int_pre[f]).contains(z));
    reveal(event_reads_or_requires);
}

/// An item and a value of the pin, as a point of the pin.
proof fn lemma_pin_value_at(ps: Seq<Ivl>, k: ContractData, c: PinData, y: At, i: int, s: int)
    requires
        given(ps, entry_facts(k.events@), y) && y.pt == pin_point(i, 0, s),
        k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0),
        eval_affine(y.m, y.args, Seq::empty(), k.items.den()) matches Some(n) && 0 <= i < n,
        linear_dims_below(c.count.den(), 0) && 0 <= s < pin_count(y.args, c.den()),
    ensures
        pin_value(ps, entry_facts(k.events@), k.items.linear, c, y),
{
    lemma_items_anywhere(y.m, y.args, y.pt, k.items, i);
    lemma_linear_prefix(y.args, y.pt, Seq::empty(), c.count.den(), 0);
}

/// A word of the pin's guards is one that the first event asks a fact about.
proof fn lemma_pin_word_known(h: Here, x: UnitIn, p: int, len: u64, c: PinData, z: Addr)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, p, len),
        x.k.inputs@[p].pin == Some(c),
        pin_words(h.args, c.den(), h.n()).contains(z),
    ensures
        h.k.events.len() > 0 && event_reads_or_requires(h.m, h.args, h.k.events[0], z),
{
    lemma_shown_parts(h, x, p, len);
    lemma_shown_counts(x, p, len);
    let (q, pre) = (c.den(), entry_facts(x.k.events@));
    let (i, s) = choose|i: int, s: int|
        0 <= i < h.n() && 0 <= s < pin_count(h.args, q) && #[trigger] guards_reads(
            h.args,
            pin_point(i, 0, s),
            q.guards,
        ).contains(z);
    let y = At { m: h.m, args: h.args, pt: pin_point(i, 0, s) };
    assert(wanted_of_port(h.k, p, len).item(h.m, h.args, i));
    lemma_pin_value_at(x.a.f.params@, x.k, c, y, i, s);
    lemma_pin_loads(x.a.f.params@, pre, x.k.items.linear, c, y, z);
    lemma_first_event_asks(h, x, y, z);
}

/// The pin's guards are the view's first, and its values the bound of coordinate 3.
proof fn lemma_pin_in_view(h: Here, x: UnitIn, p: int, len: u64, c: PinData)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, p, len),
        x.k.inputs@[p].pin == Some(c),
    ensures
        ({
            let (v, q) = (h.k.inputs[p].view, c.den());
            &&& v.rank > pin_dim() && v.bounds.len() == v.rank && v.bounds[3] == q.count
            &&& q.guards.len() <= v.guards.len() && forall|g: int|
                0 <= g < q.guards.len() ==> v.guards[g] == (#[trigger] q.guards[g])
                    && affine_pinned(q.guards[g], 1)
        }),
{
    lemma_shown_parts(h, x, p, len);
    let d = x.k.inputs@[p];
    let (v, q) = (h.k.inputs[p].view, c.den());
    assert(pin_kept(x.a.f, x.k, p) && d.view.rank == d.view.bounds@.len()) by {
        reveal(port_in_contract);
    }
    reveal(pin_kept);
    assert(v.bounds == linears_den(d.view.bounds@) && v.guards == affines_den(d.view.guards@)
        && v.rank == d.view.rank) by {
        reveal(ViewData::den);
    }
    assert forall|g: int| 0 <= g < q.guards.len() implies v.guards[g] == (#[trigger] q.guards[g])
        && affine_pinned(q.guards[g], 1) by {
        assert(q.guards[g] == c.guards@[g].den());
        assert(v.guards[g] == d.view.guards@[g].den());
    }
}

/// `pin_bound`, from its parts.
proof fn lemma_bound(
    k: KernelContract,
    v: coral_spec::execution::memory::View,
    q: Pin,
    args: Args,
    m: Mem,
)
    requires
        v.rank > pin_dim() && v.bounds.len() == v.rank && v.bounds[3] == q.count,
        q.guards.len() <= v.guards.len(),
        forall|g: int|
            0 <= g < q.guards.len() ==> v.guards[g] == (#[trigger] q.guards[g]) && affine_pinned(
                q.guards[g],
                1,
            ),
        forall|z: Addr| #[trigger]
            pin_words(args, q, item_count(m, args, k)).contains(z) ==> exists|j: int|
                0 <= j < k.events.len() && #[trigger] event_reads_or_requires(
                    m,
                    args,
                    k.events[j],
                    z,
                ),
    ensures
        pin_bound(k, v, 0, q, args, m),
{
    assert forall|g: int| 0 <= g < q.guards.len() implies v.guards[0 + g] == #[trigger] q.guards[g]
        && affine_pinned(q.guards[g], 1) by {}
}

/// The pin of a port that passes is bound in its view.
proof fn lemma_shown_pin(h: Here, x: UnitIn, p: int, len: u64)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, p, len),
        h.k.inputs[p].pin.get() is Some,
    ensures
        pin_bound(h.k, h.k.inputs[p].view, 0, h.k.inputs[p].pin.get()->Some_0, h.args, h.m),
{
    lemma_shown_parts(h, x, p, len);
    lemma_no_pin();
    let c = x.k.inputs@[p].pin->Some_0;
    lemma_pinned(c.den());
    let q = c.den();
    assert(h.k.inputs[p].pin.get() == Some(q));
    lemma_pin_in_view(h, x, p, len, c);
    assert forall|z: Addr| #[trigger]
        pin_words(h.args, q, item_count(h.m, h.args, h.k)).contains(z) implies exists|j: int|
        0 <= j < h.k.events.len() && #[trigger] event_reads_or_requires(
            h.m,
            h.args,
            h.k.events[j],
            z,
        ) by {
        lemma_pin_word_known(h, x, p, len, c, z);
    }
    lemma_bound(h.k, h.k.inputs[p].view, q, h.args, h.m);
}

/// **A port that names its members from a word of the token reads the last ones.**
pub proof fn lemma_shown_last(h: Here, x: UnitIn, p: int, len: u64, i: int)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, p, len),
        0 <= i < h.n(),
    ensures
        last_members(h.m, h.args, h.k.inputs[p], h.b.inputs[p], i),
{
    lemma_shown_parts(h, x, p, len);
    reveal(port_in_contract);
    reveal(port_in_binding);
    reveal(last_always);
    assert(wanted_of_port(h.k, p, len).item(h.m, h.args, i));
}

// ---------------------------------------------------------------- Proofs: no event writes a word
/// A byte of a buffer that the unit never writes is written by none of its events.
proof fn lemma_kept_missed(x: UnitIn, j: int, m: Mem, z: Addr)
    requires
        x.a.ok() && x.runs(j, m),
        exists|b: u64| #[trigger] unwritten(x.a.f, x.k.events@, b) && x.a.bytes(b).contains(z),
    ensures
        !x.writes(j, m).contains(z),
{
    let b = choose|b: u64| #[trigger] unwritten(x.a.f, x.k.events@, b) && x.a.bytes(b).contains(z);
    lemma_unwritten_missed(x.a, m, x.k.events@, j, b, z);
}

/// The unit writes no word of the name.
proof fn lemma_name_kept_missed(h: Here, x: UnitIn, at: (int, u64, int), m: Mem, pt: Point, z: Addr)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, at.0, at.1),
        x.runs(at.2, m),
        in_box(h.args, pt, h.k.inputs[at.0].view.rank, h.k.inputs[at.0].view.bounds),
        target_reads(h.args, pt, h.b.inputs[at.0]).contains(z),
    ensures
        !x.writes(at.2, m).contains(z),
{
    let p = at.0;
    lemma_shown_parts(h, x, p, at.1);
    lemma_unit_in(h, x);
    let (t, bs) = (x.b.inputs@[p], linears_den(x.k.inputs@[p].view.bounds@));
    assert(name_words_kept(x.a.f, x.k, x.b, p)) by {
        reveal(port_in_contract);
        reveal(port_in_binding);
    }
    reveal(name_words_kept);
    assert(at_box(h.args, pt, bs)) by {
        reveal(ViewData::den);
    }
    if affine_reads(h.args, pt, t.group.den()).contains(z) {
        lemma_offset_words(x.a, x.k.events@, t.group, bs, pt, z);
    } else if affine_reads(h.args, pt, t.index.den()).contains(z) {
        lemma_offset_words(x.a, x.k.events@, t.index, bs, pt, z);
    } else {
        lemma_offset_words(x.a, x.k.events@, t.element, bs, pt, z);
    }
    lemma_kept_missed(x, at.2, m, z);
}

/// An item lies in the box of the counts.
proof fn lemma_item_boxed(m: Mem, args: Args, k: ContractData, p: int, i: int)
    requires
        k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0),
        eval_affine(m, args, Seq::empty(), k.items.den()) matches Some(n) && 0 <= i < n,
        k.inputs@[p].pin is None,
    ensures
        at_box(args, seq![i], count_box(k, p)),
{
    lemma_items_anywhere(m, args, seq![i], k.items, i);
}

/// A value of the pin lies in the box of the counts.
proof fn lemma_pin_boxed(m: Mem, args: Args, k: ContractData, p: int, c: PinData, i: int, s: int)
    requires
        k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0),
        eval_affine(m, args, Seq::empty(), k.items.den()) matches Some(n) && 0 <= i < n,
        k.inputs@[p].pin == Some(c) && linear_dims_below(c.count.den(), 0),
        0 <= s < pin_count(args, c.den()),
    ensures
        at_box(args, pin_point(i, 0, s), count_box(k, p)),
{
    let (pt, bs) = (pin_point(i, 0, s), count_box(k, p));
    lemma_items_anywhere(m, args, pt, k.items, i);
    lemma_linear_prefix(args, pt, Seq::empty(), c.count.den(), 0);
    lemma_const_at(args, pt, 1);
    let one = |d: int| eval_linear(args, pt, bs[d]) matches Some(n) && 0 <= pt[d] < n;
    assert(one(0) && one(3));
    assert(one(1) && one(2));
    assert forall|d: int| #![trigger eval_linear(args, pt, bs[d])] 0 <= d < 4 implies one(d) by {
        assert(d == 0 || d == 1 || d == 2 || d == 3);
    }
}

/// What a term with a pin may read is a guard's word or the term's own, at some value of the pinned
/// coordinate.
proof fn lemma_pinned_read_at(args: Args, pin: PinRef, i: int, a: Affine, x: Addr) -> (q: int)
    requires
        pin.get() is Some && pin_reads(args, pin, i, a).contains(x),
    ensures
        0 <= q < pin_count(args, pin.get()->Some_0),
        guards_reads(args, pin_point(i, 0, q), pin.get()->Some_0.guards).contains(x)
            || affine_reads(args, pin_point(i, 0, q), a).contains(x),
{
    let p = pin.get()->Some_0;
    choose|q: int|
        0 <= q < pin_count(args, p) && (#[trigger] guards_reads(
            args,
            pin_point(i, 0, q),
            p.guards,
        ).contains(x) || affine_reads(args, pin_point(i, 0, q), a).contains(x))
}

/// A byte that a term with the pin `c` reads: at which value of the pin, and of which guard, if it
/// is not the term's own.
proof fn lemma_pin_reads(args: Args, d: PortData, a: Affine, c: PinData, i: int, z: Addr) -> (r: (
    int,
    int,
))
    requires
        d.pin == Some(c),
        pin_reads(args, d.den().pin, i, a).contains(z),
    ensures
        0 <= r.0 < pin_count(args, c.den()),
        affine_reads(args, pin_point(i, 0, r.0), a).contains(z) || (0 <= r.1 < c.guards@.len()
            && affine_reads(args, pin_point(i, 0, r.0), c.guards@[r.1].den()).contains(z)),
{
    lemma_pinned(c.den());
    let s = lemma_pinned_read_at(args, d.den().pin, i, a, z);
    if affine_reads(args, pin_point(i, 0, s), a).contains(z) {
        (s, 0)
    } else {
        let gs = c.den().guards;
        let g = choose|g: int|
            0 <= g < gs.len() && #[trigger] affine_reads(args, pin_point(i, 0, s), gs[g]).contains(
                z,
            );
        assert(gs[g] == c.guards@[g].den());
        (s, g)
    }
}

/// The unit writes no word of a term that is read as the port's count is, nor of the pin's guards:
/// the count itself, or a term of an operand that goes on from the port.
pub(crate) proof fn lemma_count_kept_missed(
    h: Here,
    x: UnitIn,
    at: (int, u64, int),
    m: Mem,
    a: AffineData,
    i: int,
    z: Addr,
)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, at.0, at.1),
        x.runs(at.2, m),
        0 <= i < h.n(),
        offset_kept(x.a.f, x.k.events@, a, count_box(x.k, at.0)),
        pin_reads(h.args, h.k.inputs[at.0].pin, i, a.den()).contains(z),
    ensures
        !x.writes(at.2, m).contains(z),
{
    let p = at.0;
    lemma_shown_parts(h, x, p, at.1);
    lemma_unit_in(h, x);
    lemma_shown_counts(x, p, at.1);
    let (d, es, args) = (x.k.inputs@[p], x.k.events@, h.args);
    assert(wanted_of_port(h.k, p, at.1).item(h.m, args, i));
    let bs = count_box(x.k, p);
    match d.pin {
        None => {
            lemma_no_pin();
            lemma_item_boxed(h.m, args, x.k, p, i);
            lemma_offset_words(x.a, es, a, bs, seq![i], z);
        },
        Some(c) => {
            let (s, g) = lemma_pin_reads(args, d, a.den(), c, i, z);
            let pt = pin_point(i, 0, s);
            lemma_pin_boxed(h.m, args, x.k, p, c, i, s);
            assert(0 <= g < c.guards@.len() ==> offset_kept(x.a.f, es, c.guards@[g], bs)) by {
                reveal(count_kept);
            }
            if affine_reads(args, pt, a.den()).contains(z) {
                lemma_offset_words(x.a, es, a, bs, pt, z);
            } else {
                lemma_offset_words(x.a, es, c.guards@[g], bs, pt, z);
            }
        },
    }
    lemma_kept_missed(x, at.2, m, z);
}

/// The unit writes no word that the view of a port that passes loads.
proof fn lemma_view_index_missed(h: Here, x: UnitIn, at: (int, u64, int), m: Mem, y: Addr)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, at.0, at.1),
        x.runs(at.2, m),
        view_index_words(h.args, h.k.inputs[at.0].view).contains(y),
    ensures
        !x.writes(at.2, m).contains(y),
{
    let (p, len, j) = at;
    lemma_shown_parts(h, x, p, len);
    lemma_unit_in(h, x);
    let free = TargetName {
        node: h.b.inputs[p].node,
        group: Affine { linear: lin_c(0), words: Seq::empty() },
        index: Affine { linear: lin_c(0), words: Seq::empty() },
        element: Affine { linear: lin_c(0), words: Seq::empty() },
        pin: no_pin(),
    };
    assert(view_kept(x.a.f, x.k.events@, x.k.inputs@[p].view)) by {
        reveal(port_in_contract);
    }
    lemma_view_kept(x.a, m, x.k.events@, j, x.k.inputs@[p].view, free);
    assert(view_words(h.args, h.k.inputs[p].view, free).contains(y));
}

/// The unit writes no word that the view or the name of a port that passes loads.
proof fn lemma_view_kept_missed(h: Here, x: UnitIn, at: (int, u64, int), m: Mem, y: Addr)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, at.0, at.1),
        x.runs(at.2, m),
        view_words(h.args, h.k.inputs[at.0].view, h.b.inputs[at.0]).contains(y),
    ensures
        !x.writes(at.2, m).contains(y),
{
    let q = h.k.inputs[at.0];
    if view_index_words(h.args, q.view).contains(y) {
        lemma_view_index_missed(h, x, at, m, y);
    } else {
        let pt = choose|pt: Point| #[trigger]
            in_box(h.args, pt, q.view.rank, q.view.bounds) && target_reads(
                h.args,
                pt,
                h.b.inputs[at.0],
            ).contains(y);
        lemma_name_kept_missed(h, x, at, m, pt, y);
    }
}

/// **No event of the unit writes a word that a port loads which passes.** `at` is the port, its
/// length and the event, whose facts hold at the memory `m` it starts from.
pub proof fn lemma_shown_quiet(h: Here, x: UnitIn, at: (int, u64, int), m: Mem)
    requires
        x.at(h),
        port_shown(x.a.f, x.k, x.b, at.0, at.1),
        x.runs(at.2, m),
    ensures
        port_quiet(h, at.0, x.writes(at.2, m)),
{
    let (p, len, j) = at;
    let (q, z) = (h.k.inputs[p], x.writes(j, m));
    let members = x.k.inputs@[p].members;
    assert(q.members == members.den() && offset_kept(
        x.a.f,
        x.k.events@,
        members,
        count_box(x.k, p),
    )) by {
        lemma_shown_parts(h, x, p, len);
        lemma_shown_counts(x, p, len);
        reveal(count_kept);
    }
    assert forall|y: Addr| #[trigger]
        view_words(h.args, q.view, h.b.inputs[p]).contains(y) implies !z.contains(y) by {
        lemma_view_kept_missed(h, x, at, m, y);
    }
    assert forall|i: int| 0 <= i < h.n() implies (#[trigger] pin_reads(
        h.args,
        q.pin,
        i,
        q.members,
    )).disjoint(z) by {
        assert forall|y: Addr| #[trigger]
            pin_reads(h.args, q.pin, i, q.members).contains(y) implies !z.contains(y) by {
            lemma_count_kept_missed(h, x, at, m, members, i, y);
        }
    }
    reveal(port_quiet);
}

// ---------------------------------------------------------------- The check
/// Why a port is refused: each a fixed phrase, asserted by its test.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_SHAPE: &'static str =
    "a port has zero points, a name with another pin, an item count from memory, or members of another length than its value";

/// See `PORT_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_POINTS: &'static str =
    "the points of a port are not shown to be one for each element of its members, or a cell loads an index word that is not shown to be written";

/// See `PORT_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_LAST: &'static str =
    "a port that counts from a token's first position is not shown to read the last ones up to its window";

/// See `PORT_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_PIN: &'static str =
    "the first event knows no fact of a word by which an item's request is found";

/// See `PORT_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_WRITTEN: &'static str = "the unit may write a word that a port loads";

/// See `PORT_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_CELLS: &'static str =
    "a port reads a buffer, a coordinate or a parameter that the plan does not have";

/// See `PORT_SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the lifetime written out")]
pub const PORT_NAME: &'static str =
    "the name of a port's member reads more than the item, the member and the item's pinned coordinate, or is not one for all tokens of a request";

/// `names_member`, soundly.
fn check_names_member(t: &TargetData) -> (ok: bool)
    ensures
        ok ==> names_member(*t),
{
    proof {
        reveal(names_member);
    }
    if !t.element.words.is_empty() {
        return false;
    }
    if t.pin.is_some() {
        check_pinned(&t.group, 2) && check_pinned(&t.index, 2)
    } else {
        affine_below(&t.group, 2) && affine_below(&t.index, 2)
    }
}

/// `free_of_item`, soundly.
fn check_free_of_item(l: &LinearData) -> (ok: bool)
    ensures
        ok ==> free_of_item(l.den()),
{
    proof {
        reveal(free_of_item);
    }
    let mut k: usize = 0;
    while k < l.terms.len()
        invariant
            k <= l.terms@.len(),
            forall|j: int|
                0 <= j < k ==> match (#[trigger] l.den().terms[j]).1 {
                    Var::Dim(d) => d.0 != 0,
                    Var::Param(_) => true,
                    _ => false,
                },
        decreases l.terms@.len() - k,
    {
        proof {
            reveal(free_of_item);
        }
        assert(l.den().terms[k as int].1 == l.terms@[k as int].1.den());
        match &l.terms[k].1 {
            VarData::Dim(d) if *d != 0 => {},
            VarData::Param(_) => {},
            _ => return false,
        }
        k += 1;
    }
    assert(l.den().stride_terms.len() == l.stride_terms@.len());
    l.stride_terms.is_empty()
}

/// `names_first`, soundly.
fn check_names_first(q: &PortData, t: &TargetData) -> (ok: bool)
    ensures
        ok ==> names_first(*q, *t),
{
    match &q.pin {
        Some(c) => from_token_word_x(&t.index) || (t.index.words.is_empty() && check_free_of_item(
            &t.index.linear,
        )) || (!c.guards.is_empty() && !c.guards[0].words.is_empty() && one_word_is(
            &t.index,
            0,
            1,
            &c.guards[0].words[0].1,
        )),
        None => true,
    }
}

/// The two pins denote the same one.
pub(crate) fn pins_same(a: &Option<PinData>, b: &Option<PinData>) -> (ok: bool)
    ensures
        ok ==> opt_pin(*a) == opt_pin(*b),
{
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => affines_eq(&a.guards, &b.guards) && linear_eq(&a.count, &b.count),
        _ => false,
    }
}

/// The bounds of `count_box`.
pub(crate) fn count_bounds(k: &ContractData, p: usize) -> (bs: Vec<LinearData>)
    requires
        p < k.inputs@.len(),
    ensures
        linears_den(bs@) == count_box(*k, p as int),
{
    let mut bs: Vec<LinearData> = Vec::new();
    bs.push(copy_linear_term(&k.items.linear));
    if let Some(c) = &k.inputs[p].pin {
        bs.push(number(1));
        bs.push(number(1));
        bs.push(copy_linear_term(&c.count));
    }
    proof {
        assert(linears_den(bs@) =~= count_box(*k, p as int));
    }
    bs
}

/// `count_kept`, soundly.
fn check_count_kept(
    f: &FrameData,
    k: &ContractData,
    p: usize,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < k.inputs@.len(),
        old(seen).right(*f, k.events@),
    ensures
        final(seen).right(*f, k.events@),
        ok ==> count_kept(*f, *k, p as int),
{
    let (es, q) = (&k.events, &k.inputs[p]);
    let bs = count_bounds(k, p);
    if !check_offset_kept(f, es, &q.members, &bs, seen, steps) {
        return false;
    }
    if let Some(c) = &q.pin {
        let mut g: usize = 0;
        while g < c.guards.len()
            invariant
                g <= c.guards@.len(),
                seen.right(*f, k.events@),
                *es == k.events && linears_den(bs@) == count_box(*k, p as int),
                forall|h: int|
                    0 <= h < g ==> offset_kept(
                        *f,
                        k.events@,
                        #[trigger] c.guards@[h],
                        count_box(*k, p as int),
                    ),
            decreases c.guards@.len() - g,
        {
            if !check_offset_kept(f, es, &c.guards[g], &bs, seen, steps) {
                return false;
            }
            g += 1;
        }
    }
    proof {
        reveal(count_kept);
    }
    true
}

/// `name_words_kept`, soundly. Most names load no word.
fn check_name_words_kept(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
        old(seen).right(*f, k.events@),
    ensures
        final(seen).right(*f, k.events@),
        ok ==> name_words_kept(*f, *k, *b, p as int),
{
    let (es, t, bs) = (&k.events, &b.inputs[p], &k.inputs[p].view.bounds);
    proof {
        reveal(name_words_kept);
    }
    check_offset_kept(f, es, &t.group, bs, seen, steps) && check_offset_kept(
        f,
        es,
        &t.index,
        bs,
        seen,
        steps,
    ) && check_offset_kept(f, es, &t.element, bs, seen, steps)
}

/// `h` is the ranges and the facts that the ports of a unit are asked under: the frame's and those
/// of its first event.
// verus-lint: allow(no-new-open-spec): what the caller has from `PointsKept::given`
pub open spec fn given_of(h: GivenHere<'_>, f: FrameData, k: ContractData) -> bool {
    h.ps@ == f.params@ && k.events@.len() > 0 && h.pre@ == k.events@[0].int_pre@
}

/// What the ports and the outputs of one unit are asked with: made once a unit, for all of them.
pub struct UnitAsked<'a> {
    /// The ranges and the facts.
    pub h: GivenHere<'a>,
    /// What was found of the unit's writes.
    pub writes: WritesSeen,
}

impl<'a> UnitAsked<'a> {
    /// All of it is of a unit that runs contract `k` in the frame `f`.
    // verus-lint: allow(no-new-open-spec): what the caller has from `PointsKept::given` and `WritesSeen::new`
    pub open spec fn of(self, f: FrameData, k: ContractData) -> bool {
        given_of(self.h, f, k) && self.writes.right(f, k.events@)
    }

    /// Of a unit of which nothing was found yet.
    pub fn new(h: GivenHere<'a>) -> (r: UnitAsked<'a>)
        ensures
            r.h == h,
            forall|f: FrameData, es: Seq<EventData>| #[trigger] r.writes.right(f, es),
    {
        UnitAsked { h, writes: WritesSeen::new() }
    }
}

/// `pin_kept`, soundly.
fn check_pin_kept(
    f: &FrameData,
    k: &ContractData,
    p: usize,
    w: &PointsWantedData<'_>,
    h: &GivenHere<'_>,
    kept: &mut PointsKept,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < k.inputs@.len() && k.events@.len() > 0,
        *w.items == k.items && *w.pin == k.inputs@[p as int].pin,
        old(kept).knows(*h) && given_of(*h, *f, *k),
    ensures
        final(kept).knows(*h),
        ok ==> pin_kept(*f, *k, p as int),
{
    let q = &k.inputs[p];
    proof {
        reveal(pin_kept);
    }
    let Some(c) = &q.pin else {
        return true;
    };
    if q.view.rank <= 3 || q.view.bounds.len() <= 3 || !linear_eq(&q.view.bounds[3], &c.count)
        || !linear_below(&c.count, 0) || c.guards.len() > q.view.guards.len() || !check_item_terms(
        &c.guards,
        true,
    ) {
        return false;
    }
    let mut g: usize = 0;
    while g < c.guards.len()
        invariant
            kept.knows(*h),
            g <= c.guards@.len() <= q.view.guards@.len(),
            forall|h: int|
                0 <= h < g ==> q.view.guards@[h].den() == (#[trigger] c.guards@[h]).den(),
        decreases c.guards@.len() - g,
    {
        if !affine_eq(&q.view.guards[g], &c.guards[g]) {
            return false;
        }
        g += 1;
    }
    kept.ask_pin(h, w, c, steps)
}

/// `cells_loads`.
pub fn loads_of(cs: &Vec<CellData>) -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == cells_loads(cells_den(cs@)),
{
    let mut r: Vec<AffineData> = Vec::new();
    let mut k: usize = 0;
    assert(affines_den(r@) =~= Seq::<Affine>::empty());
    while k < cs.len()
        invariant
            k <= cs@.len(),
            affines_den(r@) == cells_loads(cells_den(cs@.take(k as int))),
        decreases cs@.len() - k,
    {
        let a = &cs[k].offset;
        let ghost before = r@;
        let mut t: usize = 0;
        while t < a.words.len()
            invariant
                t <= a.words@.len(),
                r@.len() == before.len() + t,
                forall|n: int| 0 <= n < before.len() ==> r@[n] == #[trigger] before[n],
                forall|n: int|
                    0 <= n < t ==> (#[trigger] r@[before.len() + n]).den() == one_word(
                        0,
                        1,
                        a.words@[n].1.den(),
                    ),
            decreases a.words@.len() - t,
        {
            r.push(word_term(&a.words[t].1));
            t += 1;
        }
        proof {
            let (now, next) = (cells_den(cs@.take(k as int)), cells_den(cs@.take(k + 1)));
            assert(next.drop_last() =~= now);
            assert(next.last().offset == a.den());
            assert(affines_den(r@) =~= affines_den(before) + words_alone(a.den())) by {
                assert forall|n: int| 0 <= n < r@.len() implies affines_den(r@)[n] == (affines_den(
                    before,
                ) + words_alone(a.den()))[n] by {
                    if n < before.len() {
                        assert(r@[n] == before[n]);
                    } else {
                        assert(r@[before.len() + (n - before.len())].den() == one_word(
                            0,
                            1,
                            a.words@[n - before.len()].1.den(),
                        ));
                    }
                }
            }
        }
        k += 1;
    }
    assert(cs@.take(k as int) =~= cs@);
    r
}

/// `cells_in_plan`, soundly.
fn check_cells_in_plan(f: &FrameData, v: &ViewData) -> (ok: bool)
    ensures
        ok ==> cells_in_plan(*f, *v),
{
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len(),
            forall|n: int|
                0 <= n < k ==> (#[trigger] v.cells@[n]).buffer.0 < f.buffers@.len() && linear_known(
                    v.cells@[n].offset.linear.den(),
                    v.rank as nat,
                    f.params@.len(),
                ),
        decreases v.cells@.len() - k,
    {
        let c = &v.cells[k];
        if c.buffer.0 >= f.buffers.len() as u64 || !check_linear_known(
            &c.offset.linear,
            v.rank,
            f.params.len() as u64,
        ) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(cells_in_plan);
    }
    true
}

/// The parts of a port that `find_points` is asked about.
fn wanted_port<'a>(
    k: &'a ContractData,
    p: usize,
    live: &'a Vec<AffineData>,
    loads: &'a Vec<AffineData>,
    len: u64,
) -> (w: PointsWantedData<'a>)
    requires
        p < k.inputs@.len() && live@.len() == 0,
        affines_den(loads@) == cells_loads(cells_den(k.inputs@[p as int].view.cells@)),
    ensures
        w.den() == wanted_of_port(k.den(), p as int, len),
        same_port(w.den(), k.inputs@[p as int].den()),
        w.items == k.items && w.pin == k.inputs@[p as int].pin,
{
    let q = &k.inputs[p];
    let w = PointsWantedData {
        view: &q.view,
        items: &k.items,
        members: &q.members,
        live,
        pin: &q.pin,
        loads,
        len,
    };
    proof {
        reveal(ContractData::den);
        assert(q.view.den().cells == cells_den(q.view.cells@)) by {
            reveal(ViewData::den);
        }
        assert(k.den().inputs[p as int] == q.den());
        assert(w.den().live =~= Seq::<Affine>::empty());
    }
    w
}

/// `last_always` for port `p` of the contract, under the name `t`.
spec fn reads_last(f: FrameData, k: ContractData, p: int, len: u64, t: TargetName) -> bool {
    last_always(
        f.params@,
        entry_facts(k.events@),
        wanted_of_port(k.den(), p, len),
        k.inputs@[p].den(),
        t,
    )
}

/// **What a contract says of its port**, by its number and the elements of its values, or why it
/// does not pass. An Ok says too whether the port reads its last members under the name `t`: one
/// search answers both.
fn check_contract_port(
    f: &FrameData,
    k: &ContractData,
    port: (usize, u64),
    t: &TargetData,
    u: &mut UnitAsked<'_>,
    kept: &mut PointsKept,
    steps: &mut u64,
) -> (r: Result<bool, &'static str>)
    requires
        port.0 < k.inputs@.len() && k.events@.len() > 0,
        old(kept).knows(old(u).h) && old(u).of(*f, *k),
    ensures
        final(kept).knows(final(u).h) && final(u).of(*f, *k),
        r is Ok ==> port_in_contract(*f, *k, port.0 as int, port.1),
        r == Ok::<bool, &'static str>(true) ==> reads_last(*f, *k, port.0 as int, port.1, t.den()),
{
    let (p, len) = port;
    let q = &k.inputs[p];
    if !q.zero.is_empty() || !k.items.words.is_empty() || !linear_below(&k.items.linear, 0)
        || q.view.rank != q.view.bounds.len() as u64 || q.view.rank < 3
        || !check_is_constant_linear(&q.view.bounds[2], len as i128) {
        return Err(PORT_SHAPE);
    }
    let live: Vec<AffineData> = Vec::new();
    let loads = loads_of(&k.inputs[p].view.cells);
    let w = wanted_port(k, p, &live, &loads, len);
    let (points, last) = kept.ask_port(&u.h, &w, t, Ghost(q.den()), steps);
    if !points {
        return Err(PORT_POINTS);
    }
    if !check_pin_kept(f, k, p, &w, &u.h, kept, steps) {
        return Err(PORT_PIN);
    }
    if !check_cells_in_plan(f, &q.view) {
        return Err(PORT_CELLS);
    }
    if !check_coordinates_serve(&q.view, q.pin.is_some()) {
        return Err(ONE_FOR_ALL);
    }
    if !check_view_kept(f, &k.events, &q.view, &mut u.writes, steps) || !check_count_kept(
        f,
        k,
        p,
        &mut u.writes,
        steps,
    ) {
        return Err(PORT_WRITTEN);
    }
    proof {
        reveal(port_in_contract);
    }
    Ok(last)
}

/// **What a unit's name adds**, or why it does not pass.
fn check_bound_port(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    port: (usize, u64),
    last: bool,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        port.0 < k.inputs@.len() && port.0 < b.inputs@.len() && k.events@.len() > 0,
        last ==> reads_last(*f, *k, port.0 as int, port.1, b.inputs@[port.0 as int].den()),
        old(seen).right(*f, k.events@),
    ensures
        final(seen).right(*f, k.events@),
        r is Ok ==> port_in_binding(*f, *k, *b, port.0 as int, port.1),
{
    let p = port.0;
    let (q, t) = (&k.inputs[p], &b.inputs[p]);
    if !pins_same(&t.pin, &q.pin) {
        return Err(PORT_SHAPE);
    }
    if !check_names_member(t) || !check_names_first(q, t) {
        return Err(PORT_NAME);
    }
    if !check_name_words_kept(f, k, b, p, seen, steps) {
        return Err(PORT_WRITTEN);
    }
    if !last {
        return Err(PORT_LAST);
    }
    proof {
        reveal(port_in_binding);
    }
    Ok(())
}

/// **The check of a port of a unit**, of its number and the elements of its values, that runs
/// contract `k` in the frame `f`, or why it does not pass. `u`: what the unit is asked under, and
/// what was found of its writes; `kept`: what was asked before, of any unit of any plan.
pub fn check_port(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    port: (usize, u64),
    u: &mut UnitAsked<'_>,
    kept: &mut PointsKept,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        port.0 < k.inputs@.len() && port.0 < b.inputs@.len() && k.events@.len() > 0,
        old(kept).knows(old(u).h) && old(u).of(*f, *k),
    ensures
        final(kept).knows(final(u).h) && final(u).of(*f, *k),
        r is Ok ==> port_shown(*f, *k, *b, port.0 as int, port.1),
{
    // First, for its causes say more: a read of closed blocks that lacks a fact on them mostly
    // lacks points too.
    check_block_names(f, k, b, port.0, steps)?;
    let last = check_contract_port(f, k, port, &b.inputs[port.0], u, kept, steps)?;
    check_bound_port(f, k, b, port, last, &mut u.writes, steps)
}

} // verus!
