//! **Why a port may go on with the values of the step** ([`lemma_goes_on`]): what the forms of
//! `goes_on` say in bytes, for every memory at the unit's entry where the facts of the joined
//! contract hold. `goes_on_step` has the step in numbers; here its rows get their bytes.
//!
//! It speaks of the writes of `a` in the buffer that the port reads. That another buffer shares no
//! byte with it, the plan's own check of its buffers says (`bufs_apart`).
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_blocks::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_read::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_step::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_store::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::*;
#[cfg(verus_keep_ghost)]
use super::joined::*;
#[cfg(verus_keep_ghost)]
use super::pieces::*;
#[cfg(verus_keep_ghost)]
use super::rows_of_pages::*;
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_elements_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::cells_in;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_up_to_reader_form;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// **No byte of cell `c` at `pt` is one that `a` writes** into the buffer of `c`, but at point
/// `but.1` of its write view `but.0`.
#[verifier::opaque]
spec fn written_only(
    m: Mem,
    args: Args,
    a: KernelContract,
    pt: Point,
    c: Cell,
    but: Option<(int, Point)>,
) -> bool {
    let all = a.events[0].writes;
    forall|i: int, w: Point, k: int|
        #![trigger point_ok(m, args, all[i], w), all[i].write_units[k]]
        0 <= i < all.len() && point_ok(m, args, all[i], w) && 0 <= k < all[i].write_units.len()
            && all[i].write_units[k].buffer == c.buffer && but != Some((i, w)) ==> cell_bytes(
            m,
            args,
            pt,
            c,
        ).disjoint(cell_bytes(m, args, w, all[i].write_units[k]))
}

/// A cell at point `pt` of `v` and one at point `w` of `out` are read as numbers alike: as wide, in
/// one format and at one lane. With the same address they are one number.
spec fn reads_alike(args: Args, v: View, pt: Point, out: View, w: Point) -> bool {
    &&& v.cells.len() == 1 && out.cells.len() == 1 && v.cells[0].dtype == out.cells[0].dtype
    &&& v.codec == out.codec
    &&& eval_linear(args, pt, v.lane) is Some && eval_linear(args, pt, v.lane) == eval_linear(
        args,
        w,
        out.lane,
    )
}

/// The value that output `o` stores is one of the body, and no other output of `a` is said to store
/// where it does.
spec fn alone_there(a: KernelContract, o: int) -> bool {
    &&& a.outputs[o].source is Body
    &&& forall|p: int|
        0 <= p < a.outputs.len() && p != o ==> (#[trigger] a.outputs[p]).view != a.outputs[o].view
}

/// **What stands at point `pt` of the read is what item `u` stores of its number `el`**: the same
/// cell, read alike, which nothing else of `a` writes.
#[verifier::opaque]
spec fn stored_by(
    m: Mem,
    args: Args,
    a: KernelContract,
    o: int,
    q: Port,
    pt: Point,
    on: (int, int),
) -> bool {
    let (u, el) = on;
    let out = a.outputs[o].view;
    exists|one: int, w: Point|
        {
            &&& 0 <= one < a.events[0].writes.len() && a.events[0].writes[one] == out
            &&& #[trigger] at_ije(m, args, out, u, 0, el, w)
            &&& args.base.contains_key(out.cells[0].buffer) ==> cell_addr(
                m,
                args,
                w,
                out.cells[0],
            ) is Some
            &&& cell_addr(m, args, pt, q.view.cells[0]) == cell_addr(m, args, w, out.cells[0])
            &&& reads_alike(args, q.view, pt, out, w)
            &&& #[trigger] written_only(m, args, a, pt, q.view.cells[0], Some((one, w)))
        }
}

/// The item of the last member that `q` reads for item `t`, as the operand of the joined contract
/// says it.
pub(super) open spec fn last_item(m: Mem, args: Args, q: Port, x: Rows, t: int) -> Option<int> {
    pin_eval(m, args, q.pin, seq![t], own_of(x).last)
}

/// **The join is true of item `t`**: with `had` members in the cut port and `all` in the read,
/// - the cut port shows members `0..had` at the points where the read does, and no others;
/// - `a` writes on none of them;
/// - each member from `had` on is what the item stores that the core's `Extended` names by the last
///   item and the step of `x`, and that item does store: a value of the body, which no other output
///   is said to store there;
/// - no member lacks a number, and each number is what its cell has: the read has no zero points.
pub(super) closed spec fn goes_on_true(
    m: Mem,
    args: Args,
    a: KernelContract,
    o: int,
    (q, x): (Port, Rows),
    t: int,
) -> bool {
    let old = cut(q, x);
    let (had, all) = (member_count(m, args, old, t), member_count(m, args, q, t));
    let (c, last) = (q.view.cells[0], last_item(m, args, q, x, t));
    &&& members_defined(m, args, old, t) && members_defined(m, args, q, t) && last is Some
    &&& 0 <= had <= all && alone_there(a, o) && q.zero.len() == 0
    &&& forall|j: int, el: int, pt: Point| #[trigger]
        at_ije(m, args, old.view, t, j, el, pt) <==> at_ije(m, args, q.view, t, j, el, pt) && j
            < had
    &&& forall|j: int, el: int, pt: Point|
        j < had && #[trigger] at_ije(m, args, q.view, t, j, el, pt) ==> written_only(
            m,
            args,
            a,
            pt,
            c,
            None,
        )
    &&& forall|j: int, el: int, pt: Point|
        had <= j && #[trigger] at_ije(m, args, q.view, t, j, el, pt) ==> {
            let u = extended_item(last->Some_0, own_of(x).every, all, j);
            &&& j < all && 0 <= u <= t && live_at(m, args, a.outputs[o], u)
            &&& stored_by(m, args, a, o, q, pt, (u, el))
        }
    &&& forall|j: int, el: int|
        0 <= j < all && 0 <= el < member_len(args, q.view, t, j) ==> #[trigger] has_point(
            m,
            args,
            q.view,
            t,
            j,
            el,
        )
}

/// The counts of which [`goes_on_true`] speaks have values, and the cut port has no more members.
pub(super) proof fn lemma_counted(
    m: Mem,
    args: Args,
    a: KernelContract,
    o: int,
    (q, x): (Port, Rows),
    t: int,
)
    requires
        goes_on_true(m, args, a, o, (q, x), t),
    ensures
        members_defined(m, args, cut(q, x), t) && members_defined(m, args, q, t),
        0 <= member_count(m, args, cut(q, x), t) <= member_count(m, args, q, t),
        last_item(m, args, q, x, t) is Some,
{
}

// ---------------------------------------------------------------- Its proof
/// What `goes_on` gives, with the step that it speaks of.
spec fn held_by(s: Step, a: KernelContract, o: int, q: Port) -> bool {
    let out = a.outputs[o].view;
    let (c, d) = (out.cells[0], q.view.cells[0]);
    &&& s.ready() && read_form(q, s.x)
    &&& store_form(out, s.x, s.slots, s.pages) && all_at_slots(s, a, out)
    &&& c.buffer == d.buffer && c.dtype == d.dtype && out.codec == q.view.codec
    &&& out.lane == q.view.lane && out.lane == number(out.lane.constant).linear
    &&& alone_there(a, o)
    &&& s.x.wide == out.bounds[2] && s.x.at == piece_of(out).at && s.x.row_bytes == piece_of(
        out,
    ).row
    &&& s.x.step == d.dtype.width
    &&& a.outputs[o].pin.get() == stores_by(s.x, s.slots, s.pages)
    &&& a.outputs[o].live == stores_where(s.x, s.slots)
}

/// `writes_at_slots`, closed.
#[verifier::opaque]
spec fn all_at_slots(s: Step, a: KernelContract, v: View) -> bool {
    writes_at_slots(a, v, s.x, s.slots, s.pages)
}

/// Unit `k` of write `i` of `a` is no other than the cell of a store at the slots, and where the
/// write is not the output's own, `one`, its piece shares no byte with that.
spec fn write_right(s: Step, a: KernelContract, out: View, one: int, i: int, k: int) -> bool {
    let v = a.events[0].writes[i];
    &&& store_form(v, s.x, s.slots, s.pages) && v.write_units[k] == v.cells[0]
    &&& if i == one {
        v == out
    } else {
        pieces_apart(piece_of(out), piece_of(v), s.x.each)
    }
}

/// Which write is the output's own, and that every write into the buffer is one at the slots.
proof fn lemma_writes(s: Step, a: KernelContract, out: View, b: BufferId) -> (one: int)
    requires
        store_form(out, s.x, s.slots, s.pages) && all_at_slots(s, a, out),
        out.cells[0].buffer == b,
    ensures
        0 <= one < a.events[0].writes.len() && a.events[0].writes[one] == out,
        forall|i: int, k: int|
            0 <= i < a.events[0].writes.len() && 0 <= k < a.events[0].writes[i].write_units.len()
                && (#[trigger] a.events[0].writes[i].write_units[k]).buffer == b ==> write_right(
                s,
                a,
                out,
                one,
                i,
                k,
            ),
{
    reveal(all_at_slots);
    let all = a.events[0].writes;
    let one = choose|one: int|
        0 <= one < all.len() && #[trigger] all[one] == out && forall|i: int|
            0 <= i < all.len() && i != one && (cells_in(
                (#[trigger] all[i]).cells,
                out.cells[0].buffer,
            ) || cells_in(all[i].write_units, out.cells[0].buffer)) ==> at_slots(
                all[i],
                s.x,
                s.slots,
                s.pages,
            ) && pieces_apart(piece_of(out), piece_of(all[i]), s.x.each);
    assert forall|i: int, k: int|
        0 <= i < all.len() && 0 <= k < all[i].write_units.len() && (
        #[trigger] all[i].write_units[k]).buffer == b implies write_right(s, a, out, one, i, k) by {
        if i != one {
            assert(cells_in(all[i].write_units, b));
            reveal(store_form);
        }
        lemma_store_terms(all[i], s.x, s.slots, s.pages);
    }
    one
}

/// The numbers of a cell of the read that a store may meet.
spec fn read_stands(s: Step, a: KernelContract, o: int, q: Port, pt: Point) -> bool {
    let (x, c, out) = (s.x, q.view.cells[0], a.outputs[o].view);
    let (u, wide) = (piece_of(out), out.bounds[2].constant);
    &&& 0 <= pt[2] < wide && 0 <= pt[5] < x.each
    &&& u.fits(x.each, x.page_bytes) && u.span == c.dtype.width * wide
    &&& val(s.m, s.args, pt, c.offset) == Some(
        x.page_bytes * s.rows().page_of(pt[3], pt[4]) + u.at + u.row * pt[5] + c.dtype.width
            * pt[2],
    )
}

proof fn lemma_read_place(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        held_by(s, a, o, q),
        reads_at(s.rows(), a.outputs[o].view.bounds[2].constant, pt),
    ensures
        read_stands(s, a, o, q, pt),
{
    s.lemma_read_cell(q, pt);
    lemma_store_terms(a.outputs[o].view, s.x, s.slots, s.pages);
    s.rows().lemma_known();
}

/// The slot that the member has which the read shows at `pt`: that of its last position.
spec fn read_row(s: Step, pt: Point) -> int {
    s.rows().row(s.rows().page_of(pt[3], pt[4]), s.rows().ends(pt[5]))
}

/// Old rows stay.
proof fn lemma_old(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        held_by(s, a, o, q),
        reads_at(s.rows(), a.outputs[o].view.bounds[2].constant, pt),
        pt[1] < s.rows().old_members(pt[3], pt[0]),
    ensures
        written_only(s.m, s.args, a, pt, q.view.cells[0], None),
{
    reveal(written_only);
    let (n, all, out) = (s.rows(), a.events[0].writes, a.outputs[o].view);
    let (wide, c) = (out.bounds[2].constant, q.view.cells[0]);
    lemma_read_place(s, a, o, q, pt);
    let one = lemma_writes(s, a, out, c.buffer);
    assert forall|i: int, w: Point, k: int|
        #![trigger point_ok(s.m, s.args, all[i], w), all[i].write_units[k]]
        0 <= i < all.len() && point_ok(s.m, s.args, all[i], w) && 0 <= k < all[i].write_units.len()
            && all[i].write_units[k].buffer == c.buffer implies cell_bytes(
        s.m,
        s.args,
        pt,
        c,
    ).disjoint(cell_bytes(s.m, s.args, w, all[i].write_units[k])) by {
        assert(write_right(s, a, out, one, i, k));
        s.lemma_store_point(all[i], w);
        n.lemma_known();
        n.lemma_ends(pt[5]);
        n.lemma_was_there(pt[0], pt[3], pt[1]);
        n.lemma_old_row_stays(pt[3], pt[4], n.ends(pt[5]), w[0]);
        let on = (n.page_of(pt[3], pt[4]), pt[5], pt[2]);
        s.lemma_other_place((pt, c), (piece_of(out), wide), on, all[i], w);
    }
}

/// The output's own write at the row that the read has, but another number of it.
proof fn lemma_other_number(
    s: Step,
    a: KernelContract,
    o: int,
    q: Port,
    pt: Point,
    own: Point,
    w: Point,
)
    requires
        held_by(s, a, o, q) && read_stands(s, a, o, q, pt),
        puts_at(s, a.outputs[o].view.bounds[2].constant, own) && own[2] == pt[2],
        puts_at(s, a.outputs[o].view.bounds[2].constant, w) && w != own && w[0] == own[0],
        s.rows().at(own[0]) == read_row(s, pt),
    ensures
        cell_bytes(s.m, s.args, pt, q.view.cells[0]).disjoint(
            cell_bytes(s.m, s.args, w, a.outputs[o].view.cells[0]),
        ),
{
    let (x, v, c, el) = (s.x, a.outputs[o].view, q.view.cells[0], pt[2]);
    let (page, h) = (s.rows().page_of(pt[3], pt[4]), c.dtype.width as int);
    s.lemma_store_cell(v, w);
    let ((p, i), (e, f)) = (page_and_row(w), page_and_row(own));
    s.rows().lemma_one_row(page, pt[5], p, i);
    s.rows().lemma_one_row(page, pt[5], e, f);
    if w[2] == el {
        assert(w =~= own);
    } else if w[2] < el {
        lemma_elements_apart(0, h, w[2], el);
    } else {
        lemma_elements_apart(0, h, el, w[2]);
    }
    lemma_cells_apart(s.m, s.args, (pt, c), (w, v.cells[0]));
}

/// The item that stores what the read has at `pt`.
spec fn own_item(n: StepRows, pt: Point) -> int {
    extended_item(n.last(pt[3], pt[0]), n.every as nat, n.members(pt[3], pt[0]), pt[1])
}

/// The point where it stores it, in the numbers of the step.
#[verifier::opaque]
spec fn own_point(s: Step, pt: Point) -> Point {
    let n = s.rows();
    let (u, p) = (own_item(n, pt), n.page_of(pt[3], pt[4]));
    if s.x.blocks is Some {
        seq![u, 0, pt[2], n.each * p + pt[5] + 1, p, pt[5]]
    } else {
        seq![u, 0, pt[2], p, pt[5]]
    }
}

/// What the numbers of that point are.
proof fn lemma_own_shape(s: Step, pt: Point)
    ensures
        ({
            let (n, own) = (s.rows(), own_point(s, pt));
            &&& own.len() == if s.x.blocks is Some {
                6nat
            } else {
                5
            }
            &&& own[0] == own_item(n, pt) && own[1] == 0 && own[2] == pt[2]
            &&& page_and_row(own) == (n.page_of(pt[3], pt[4]), pt[5])
            &&& s.x.blocks is Some ==> own[3] == n.each * n.page_of(pt[3], pt[4]) + pt[5] + 1
        }),
{
    reveal(own_point);
}

/// Own rows are the stored ones, in the numbers of the step alone; and no other item stores there.
proof fn lemma_own_numbers(n: StepRows, wide: int, pt: Point)
    requires
        n.facts() && reads_at(n, wide, pt) && n.old_members(pt[3], pt[0]) <= pt[1],
    ensures
        0 <= own_item(n, pt) <= pt[0] && 0 <= n.page_of(pt[3], pt[4]) < n.pages,
        0 <= n.at(own_item(n, pt)),
        n.at(own_item(n, pt)) == n.row(n.page_of(pt[3], pt[4]), n.ends(pt[5])),
        forall|v: int|
            0 <= v < n.items && v != own_item(n, pt) && 0 <= #[trigger] n.at(v) ==> n.at(v)
                != n.row(n.page_of(pt[3], pt[4]), n.ends(pt[5])),
{
    n.lemma_own_row(pt[0], pt[3], pt[1], pt[4], pt[5]);
}

/// The item's point is one of the store, in the row that the read has.
proof fn lemma_own_point(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        held_by(s, a, o, q),
        reads_at(s.rows(), a.outputs[o].view.bounds[2].constant, pt),
        s.rows().old_members(pt[3], pt[0]) <= pt[1],
    ensures
        0 <= own_point(s, pt)[0] <= pt[0] && own_point(s, pt)[0] == own_item(s.rows(), pt),
        puts_at(s, a.outputs[o].view.bounds[2].constant, own_point(s, pt)),
        s.rows().at(own_point(s, pt)[0]) == read_row(s, pt),
        page_and_row(own_point(s, pt)) == (s.rows().page_of(pt[3], pt[4]), pt[5]),
{
    lemma_own_shape(s, pt);
    lemma_own_numbers(s.rows(), a.outputs[o].view.bounds[2].constant, pt);
}

/// Its cell begins where that of the read does.
proof fn lemma_own_offset(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        held_by(s, a, o, q) && read_stands(s, a, o, q, pt),
    ensures
        val(s.m, s.args, own_point(s, pt), a.outputs[o].view.cells[0].offset) == val(
            s.m,
            s.args,
            pt,
            q.view.cells[0].offset,
        ),
{
    lemma_own_shape(s, pt);
    let own = own_point(s, pt);
    assert(own[2] == pt[2] && page_and_row(own) == (s.rows().page_of(pt[3], pt[4]), pt[5]));
    s.lemma_store_cell(a.outputs[o].view, own);
}

/// A write `v` at `w` in another row of the pool than the read has at `pt`, or of another piece of
/// a row, writes elsewhere.
proof fn lemma_elsewhere(
    s: Step,
    a: KernelContract,
    o: int,
    q: Port,
    pt: Point,
    (v, w): (View, Point),
)
    requires
        held_by(s, a, o, q) && read_stands(s, a, o, q, pt),
        store_form(v, s.x, s.slots, s.pages) && puts_at(s, v.bounds[2].constant, w),
        v.cells[0].buffer == q.view.cells[0].buffer,
        pieces_apart(piece_of(a.outputs[o].view), piece_of(v), s.x.each) || (piece_of(
            a.outputs[o].view,
        ) == piece_of(v) && s.rows().at(w[0]) != read_row(s, pt)),
    ensures
        cell_bytes(s.m, s.args, pt, q.view.cells[0]).disjoint(
            cell_bytes(s.m, s.args, w, v.cells[0]),
        ),
{
    let (u, wide) = (piece_of(a.outputs[o].view), a.outputs[o].view.bounds[2].constant);
    let on = (s.rows().page_of(pt[3], pt[4]), pt[5], pt[2]);
    s.lemma_other_place((pt, q.view.cells[0]), (u, wide), on, v, w);
}

/// A write `v` at the row that the read has, at another point `w` than the item's own `own`, writes
/// elsewhere.
proof fn lemma_same_item(
    s: Step,
    a: KernelContract,
    o: int,
    q: Port,
    pt: Point,
    (own, v, w): (Point, View, Point),
)
    requires
        held_by(s, a, o, q) && read_stands(s, a, o, q, pt),
        puts_at(s, a.outputs[o].view.bounds[2].constant, own) && own[2] == pt[2],
        s.rows().at(own[0]) == read_row(s, pt) && w[0] == own[0],
        store_form(v, s.x, s.slots, s.pages) && puts_at(s, v.bounds[2].constant, w),
        v.cells[0].buffer == q.view.cells[0].buffer,
        (v == a.outputs[o].view && w != own) || pieces_apart(
            piece_of(a.outputs[o].view),
            piece_of(v),
            s.x.each,
        ),
    ensures
        cell_bytes(s.m, s.args, pt, q.view.cells[0]).disjoint(
            cell_bytes(s.m, s.args, w, v.cells[0]),
        ),
{
    if v == a.outputs[o].view && w != own {
        lemma_other_number(s, a, o, q, pt, own, w);
    } else {
        lemma_elsewhere(s, a, o, q, pt, (v, w));
    }
}

/// Unit `k` of write `i` of `a`, at another point than the item's own, writes elsewhere.
proof fn lemma_own_apart(
    s: Step,
    a: KernelContract,
    o: int,
    q: Port,
    pt: Point,
    one: int,
    (i, w, k): (int, Point, int),
)
    requires
        held_by(s, a, o, q) && read_stands(s, a, o, q, pt),
        write_right(s, a, a.outputs[o].view, one, i, k),
        point_ok(s.m, s.args, a.events[0].writes[i], w) && (i, w) != (one, own_point(s, pt)),
        a.events[0].writes[i].cells[0].buffer == q.view.cells[0].buffer,
        puts_at(s, a.outputs[o].view.bounds[2].constant, own_point(s, pt)),
        s.rows().at(own_point(s, pt)[0]) == read_row(s, pt),
        forall|v: int|
            0 <= v < s.rows().items && v != own_point(s, pt)[0] && 0 <= #[trigger] s.rows().at(v)
                ==> s.rows().at(v) != read_row(s, pt),
    ensures
        cell_bytes(s.m, s.args, pt, q.view.cells[0]).disjoint(
            cell_bytes(s.m, s.args, w, a.events[0].writes[i].write_units[k]),
        ),
{
    lemma_own_shape(s, pt);
    let (v, own) = (a.events[0].writes[i], own_point(s, pt));
    s.lemma_store_point(v, w);
    if w[0] != own[0] {
        assert(0 <= s.rows().at(w[0]));
        lemma_elsewhere(s, a, o, q, pt, (v, w));
    } else {
        lemma_same_item(s, a, o, q, pt, (own, v, w));
    }
}

/// The read has at `pt` a member from the step's own rows.
#[verifier::opaque]
spec fn own_here(s: Step, a: KernelContract, o: int, q: Port, pt: Point) -> bool {
    &&& held_by(s, a, o, q) && reads_at(s.rows(), a.outputs[o].view.bounds[2].constant, pt)
    &&& s.rows().old_members(pt[3], pt[0]) <= pt[1]
}

/// Nothing else of `a` writes there.
proof fn lemma_own_alone(s: Step, a: KernelContract, o: int, q: Port, pt: Point) -> (one: int)
    requires
        own_here(s, a, o, q, pt),
    ensures
        0 <= one < a.events[0].writes.len() && a.events[0].writes[one] == a.outputs[o].view,
        written_only(s.m, s.args, a, pt, q.view.cells[0], Some((one, own_point(s, pt)))),
{
    lemma_own_shape(s, pt);
    reveal(own_here);
    let (all, out, c, own) = (
        a.events[0].writes,
        a.outputs[o].view,
        q.view.cells[0],
        own_point(s, pt),
    );
    lemma_read_place(s, a, o, q, pt);
    lemma_own_point(s, a, o, q, pt);
    lemma_own_numbers(s.rows(), out.bounds[2].constant, pt);
    let one = lemma_writes(s, a, out, c.buffer);
    assert(written_only(s.m, s.args, a, pt, c, Some((one, own)))) by {
        reveal(written_only);
        assert forall|i: int, w: Point, k: int|
            #![trigger point_ok(s.m, s.args, all[i], w), all[i].write_units[k]]
            0 <= i < all.len() && point_ok(s.m, s.args, all[i], w) && 0 <= k
                < all[i].write_units.len() && all[i].write_units[k].buffer == c.buffer && Some(
                (one, own),
            ) != Some((i, w)) implies cell_bytes(s.m, s.args, pt, c).disjoint(
            cell_bytes(s.m, s.args, w, all[i].write_units[k]),
        ) by {
            assert(write_right(s, a, out, one, i, k));
            lemma_own_apart(s, a, o, q, pt, one, (i, w, k));
        }
    }
    one
}

/// The item does store.
proof fn lemma_live(s: Step, a: KernelContract, o: int, q: Port, u: int, (p, i): (int, int))
    requires
        held_by(s, a, o, q),
        0 <= u < s.rows().items && 0 <= s.rows().at(u),
        0 <= p < s.rows().pages && 0 <= i < s.x.each,
        s.rows().at(u) == s.rows().row(p, s.rows().ends(i)),
    ensures
        live_at(s.m, s.args, a.outputs[o], u),
{
    let out = a.outputs[o];
    if s.x.blocks is Some {
        s.lemma_block_live(out, u, p, i);
    } else {
        s.lemma_slot(u);
        s.lemma_slot_term(u);
        reveal(val);
        assert(live_eval(s.m, s.args, out, slot_at(s.slots), u) == Some(s.rows().at(u)));
    }
}

/// Two cells of one buffer at one offset are one address.
proof fn lemma_same_address(m: Mem, args: Args, x: (Point, Cell), y: (Point, Cell))
    requires
        x.1.buffer == y.1.buffer,
        val(m, args, x.0, x.1.offset) is Some,
        val(m, args, x.0, x.1.offset) == val(m, args, y.0, y.1.offset),
    ensures
        cell_addr(m, args, x.0, x.1) == cell_addr(m, args, y.0, y.1),
        args.base.contains_key(y.1.buffer) ==> cell_addr(m, args, y.0, y.1) is Some,
{
    reveal(val);
}

/// The read and the store take the cell for the same number.
proof fn lemma_alike(s: Step, a: KernelContract, o: int, q: Port, pt: Point, w: Point)
    requires
        held_by(s, a, o, q),
    ensures
        reads_alike(s.args, q.view, pt, a.outputs[o].view, w),
{
    let out = a.outputs[o].view;
    lemma_read_terms(q, s.x);
    lemma_store_terms(out, s.x, s.slots, s.pages);
    lemma_number_linear(s.args, pt, out.lane.constant);
    lemma_number_linear(s.args, w, out.lane.constant);
}

/// `stored_by`, from the write view and the point that it speaks of.
proof fn lemma_stored_by(
    m: Mem,
    args: Args,
    a: KernelContract,
    o: int,
    q: Port,
    pt: Point,
    (one, w): (int, Point),
)
    requires
        0 <= one < a.events[0].writes.len() && a.events[0].writes[one] == a.outputs[o].view,
        point_ok(m, args, a.outputs[o].view, w) && w.len() >= 3 && w[1] == 0 && w[2] == pt[2],
        args.base.contains_key(a.outputs[o].view.cells[0].buffer) ==> cell_addr(
            m,
            args,
            w,
            a.outputs[o].view.cells[0],
        ) is Some,
        cell_addr(m, args, pt, q.view.cells[0]) == cell_addr(
            m,
            args,
            w,
            a.outputs[o].view.cells[0],
        ),
        reads_alike(args, q.view, pt, a.outputs[o].view, w),
        written_only(m, args, a, pt, q.view.cells[0], Some((one, w))),
    ensures
        stored_by(m, args, a, o, q, pt, (w[0], pt[2])),
{
    reveal(stored_by);
    let on = (w[0], pt[2]);
    assert(on.0 == w[0] && on.1 == pt[2]);
    assert(at_ije(m, args, a.outputs[o].view, on.0, 0, on.1, w));
}

/// The item stores at its own point.
proof fn lemma_own_stores(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        own_here(s, a, o, q, pt),
    ensures
        ({
            let own = own_point(s, pt);
            &&& own.len() >= 3 && own[1] == 0 && own[2] == pt[2]
            &&& point_ok(s.m, s.args, a.outputs[o].view, own)
        }),
{
    lemma_own_shape(s, pt);
    reveal(own_here);
    lemma_own_point(s, a, o, q, pt);
    s.lemma_store_point(a.outputs[o].view, own_point(s, pt));
}

/// The read has at `pt` the cell that the item stores there, and takes it for the same number.
proof fn lemma_own_cell(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        own_here(s, a, o, q, pt),
    ensures
        ({
            let (own, d) = (own_point(s, pt), a.outputs[o].view.cells[0]);
            let at = cell_addr(s.m, s.args, own, d);
            &&& cell_addr(s.m, s.args, pt, q.view.cells[0]) == at
            &&& s.args.base.contains_key(d.buffer) ==> at is Some
            &&& reads_alike(s.args, q.view, pt, a.outputs[o].view, own)
        }),
{
    lemma_own_shape(s, pt);
    reveal(own_here);
    let own = own_point(s, pt);
    lemma_read_place(s, a, o, q, pt);
    lemma_own_offset(s, a, o, q, pt);
    lemma_same_address(s.m, s.args, (pt, q.view.cells[0]), (own, a.outputs[o].view.cells[0]));
    lemma_alike(s, a, o, q, pt, own);
}

/// Own rows are the stored ones: what stands there.
proof fn lemma_own_stored(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        own_here(s, a, o, q, pt),
    ensures
        stored_by(s.m, s.args, a, o, q, pt, (own_point(s, pt)[0], pt[2])),
{
    lemma_own_shape(s, pt);
    lemma_own_stores(s, a, o, q, pt);
    lemma_own_cell(s, a, o, q, pt);
    let one = lemma_own_alone(s, a, o, q, pt);
    lemma_stored_by(s.m, s.args, a, o, q, pt, (one, own_point(s, pt)));
}

/// Which item it is, and that it does store.
proof fn lemma_own_item(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        own_here(s, a, o, q, pt),
    ensures
        0 <= own_point(s, pt)[0] <= pt[0],
        live_at(s.m, s.args, a.outputs[o], own_point(s, pt)[0]),
{
    lemma_own_shape(s, pt);
    reveal(own_here);
    lemma_own_point(s, a, o, q, pt);
    lemma_own_numbers(s.rows(), a.outputs[o].view.bounds[2].constant, pt);
    let p = s.rows().page_of(pt[3], pt[4]);
    lemma_live(s, a, o, q, own_point(s, pt)[0], (p, pt[5]));
}

/// Own rows are the stored ones.
proof fn lemma_own(s: Step, a: KernelContract, o: int, q: Port, pt: Point)
    requires
        own_here(s, a, o, q, pt),
    ensures
        ({
            let u = own_item(s.rows(), pt);
            &&& 0 <= u <= pt[0] && live_at(s.m, s.args, a.outputs[o], u)
            &&& stored_by(s.m, s.args, a, o, q, pt, (u, pt[2]))
        }),
{
    lemma_own_shape(s, pt);
    lemma_own_item(s, a, o, q, pt);
    lemma_own_stored(s, a, o, q, pt);
}

/// Number `el` of member `j` has a point, in the numbers of the step alone.
proof fn lemma_member_point(n: StepRows, wide: int, (t, r): (int, int), j: int, el: int) -> (pt:
    Point)
    requires
        n.facts() && 0 <= t < n.items && n.of_request(t, r),
        0 <= j < n.members(r, t) && 0 <= el < wide,
    ensures
        reads_at(n, wide, pt) && pt[0] == t && pt[1] == j && pt[2] == el,
{
    let (p, i) = n.lemma_member(t, r, j);
    seq![t, j, el, r, p, i]
}

/// The read has a point for each number of each member.
proof fn lemma_has(s: Step, a: KernelContract, o: int, q: Port, (t, j): (int, int), r: int, el: int)
    requires
        held_by(s, a, o, q),
        0 <= t < s.rows().items && s.rows().of_request(t, r),
        0 <= j < s.rows().members(r, t),
        0 <= el < a.outputs[o].view.bounds[2].constant,
    ensures
        has_point(s.m, s.args, q.view, t, j, el),
{
    let wide = a.outputs[o].view.bounds[2].constant;
    let pt = lemma_member_point(s.rows(), wide, (t, r), j, el);
    lemma_store_terms(a.outputs[o].view, s.x, s.slots, s.pages);
    s.lemma_read_point(q, wide, pt);
    assert(at_ije(s.m, s.args, q.view, t, j, el, pt));
}

/// What is kept of a list has each member that is to be kept.
pub(super) proof fn lemma_kept<A>(s: Seq<A>, keep: spec_fn(A) -> bool, n: nat, j: int)
    requires
        0 <= j < n <= s.len() && keep(s[j]),
    ensures
        sift(s, keep, n).contains(s[j]),
    decreases n,
{
    let before = sift(s, keep, (n - 1) as nat);
    if j < n - 1 {
        lemma_kept(s, keep, (n - 1) as nat, j);
        let i = choose|i: int| 0 <= i < before.len() && before[i] == s[j];
        assert(sift(s, keep, n)[i] == s[j]);
    } else {
        assert(sift(s, keep, n)[before.len() as int] == s[j]);
    }
}

/// A fact that `a` asks for holds where the facts of the joined contract do.
proof fn lemma_store_said(m: Mem, args: Args, a: KernelContract, k: KernelContract, f: MemAssert)
    requires
        ints_hold(event(behind(a, k)).int_pre, m, args),
        asked(a, f),
    ensures
        said(m, args, f),
{
    reveal(said);
    let (all, own) = (event(behind(a, k)).int_pre, event(a).int_pre);
    let i = choose|i: int| 0 <= i < own.len() && own[i] == f;
    assert(all[i] == f);
}

/// So does one that `k` still asks for: it is among those that `k` adds, or `a` asks for it too.
proof fn lemma_read_said(m: Mem, args: Args, a: KernelContract, k: KernelContract, f: MemAssert)
    requires
        ints_hold(event(behind(a, k)).int_pre, m, args),
        still_asked(a, k, f),
    ensures
        said(m, args, f),
{
    reveal(said);
    let (all, own) = (event(behind(a, k)).int_pre, event(a).int_pre);
    if asks_it(a, f) {
        let i = choose|i: int| 0 <= i < own.len() && #[trigger] own[i] == f;
        assert(all[i] == f);
    } else {
        let (asks, keep) = (event(k).int_pre, |g: MemAssert| !leaves_it(a, g) && !asks_it(a, g));
        let j = choose|j: int| 0 <= j < asks.len() && asks[j] == f;
        lemma_kept(asks, keep, asks.len(), j);
        let i = choose|i: int| 0 <= i < kept_asks(a, k).len() && kept_asks(a, k)[i] == f;
        assert(all[own.len() + i] == f);
    }
}

/// `s` is a step that `goes_on` speaks of.
spec fn is_step_of(s: Step, a: KernelContract, k: KernelContract, o: int, q: Port) -> bool {
    let out = a.outputs[o];
    &&& s.x == rows_of(k, q) && s.slots == out.live[0].words[0].1
    &&& s.pages == out.view.bounds[page_at(s.x)].terms[0].1
    &&& read_asks(a, k, s.x, s.most, s.held)
}

/// Its facts hold.
proof fn lemma_all_said(s: Step, a: KernelContract, k: KernelContract, o: int, q: Port)
    requires
        goes_on(a, k, o, q) && is_step_of(s, a, k, o, q),
        ints_hold(event(behind(a, k)).int_pre, s.m, s.args),
    ensures
        s.store_said() && s.read_said(),
{
    reveal(goes_on);
    assert forall|f: MemAssert| #[trigger] asked(a, f) implies said(s.m, s.args, f) by {
        lemma_store_said(s.m, s.args, a, k, f);
    }
    assert(s.store_said()) by {
        reveal(Step::store_said);
    }
    assert forall|f: MemAssert| #[trigger] still_asked(a, k, f) implies said(s.m, s.args, f) by {
        lemma_read_said(s.m, s.args, a, k, f);
    }
    assert(s.read_said()) by {
        reveal(Step::read_said);
    }
}

/// What the names of a read say of its sizes, wherever they come from.
pub(super) proof fn lemma_rows_sized(k: KernelContract, q: Port)
    ensures
        ({
            let x = rows_of(k, q);
            &&& x.page == every(x) * x.each && (x.slid is None || x.blocks is None)
            &&& x.had is Some ==> x.slid is Some || x.blocks is Some
        }),
{
    reveal(rows_in);
    reveal(slid_of);
    let x = rows_of(k, q);
    vstd::arithmetic::mul::lemma_mul_is_commutative(x.each, every(x));
}

/// Its sizes have values, where an item has a request.
proof fn lemma_all_sized(
    s: Step,
    a: KernelContract,
    k: KernelContract,
    o: int,
    q: Port,
    t: int,
    r: int,
)
    requires
        goes_on(a, k, o, q) && is_step_of(s, a, k, o, q),
        0 <= t < item_count(s.m, s.args, k),
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        s.sized() && read_form(q, s.x),
        0 < s.rows().requests && s.rows().items == item_count(s.m, s.args, k),
{
    reveal(goes_on);
    reveal(read_form);
    lemma_rows_sized(k, q);
    lemma_read_terms(q, s.x);
    lemma_pinned_at(s.m, s.args, q.pin.get()->Some_0, t, r);
    reveal(bound);
    reveal(Step::sized);
}

/// It has all that `goes_on` gives.
proof fn lemma_step(s: Step, a: KernelContract, k: KernelContract, o: int, q: Port, t: int, r: int)
    requires
        goes_on(a, k, o, q) && is_step_of(s, a, k, o, q),
        ints_hold(event(behind(a, k)).int_pre, s.m, s.args),
        0 <= t < item_count(s.m, s.args, k),
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        held_by(s, a, o, q),
        s.rows().items == item_count(s.m, s.args, k),
{
    lemma_all_said(s, a, k, o, q);
    lemma_all_sized(s, a, k, o, q, t, r);
    s.lemma_facts();
    reveal(goes_on);
    reveal(store_form);
    reveal(all_at_slots);
}

/// The members that the cut port shows are those of the read from before the step.
proof fn lemma_true_cut(s: Step, a: KernelContract, o: int, q: Port, t: int, r: int)
    requires
        held_by(s, a, o, q),
        0 <= t < s.rows().items,
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        forall|j: int, el: int, pt: Point| #[trigger]
            at_ije(s.m, s.args, cut(q, s.x).view, t, j, el, pt) <==> at_ije(
                s.m,
                s.args,
                q.view,
                t,
                j,
                el,
                pt,
            ) && j < s.rows().old_members(r, t),
{
    let wide = a.outputs[o].view.bounds[2].constant;
    lemma_store_terms(a.outputs[o].view, s.x, s.slots, s.pages);
    s.lemma_request(q, t, r);
    assert forall|j: int, el: int, pt: Point| #[trigger]
        at_ije(s.m, s.args, cut(q, s.x).view, t, j, el, pt) <==> at_ije(
            s.m,
            s.args,
            q.view,
            t,
            j,
            el,
            pt,
        ) && j < s.rows().old_members(r, t) by {
        s.lemma_read_point(q, wide, pt);
    }
}

/// `a` writes on none of them.
proof fn lemma_true_old(s: Step, a: KernelContract, o: int, q: Port, t: int, r: int)
    requires
        held_by(s, a, o, q),
        0 <= t < s.rows().items,
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        forall|j: int, el: int, pt: Point|
            j < s.rows().old_members(r, t) && #[trigger] at_ije(s.m, s.args, q.view, t, j, el, pt)
                ==> written_only(s.m, s.args, a, pt, q.view.cells[0], None),
{
    let wide = a.outputs[o].view.bounds[2].constant;
    lemma_store_terms(a.outputs[o].view, s.x, s.slots, s.pages);
    s.lemma_request(q, t, r);
    assert forall|j: int, el: int, pt: Point|
        j < s.rows().old_members(r, t) && #[trigger] at_ije(
            s.m,
            s.args,
            q.view,
            t,
            j,
            el,
            pt,
        ) implies written_only(s.m, s.args, a, pt, q.view.cells[0], None) by {
        s.lemma_read_point(q, wide, pt);
        lemma_old(s, a, o, q, pt);
    }
}

/// The others are what the items store.
proof fn lemma_true_own(s: Step, a: KernelContract, o: int, q: Port, t: int, r: int)
    requires
        held_by(s, a, o, q),
        0 <= t < s.rows().items,
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        forall|j: int, el: int, pt: Point|
            s.rows().old_members(r, t) <= j && #[trigger] at_ije(s.m, s.args, q.view, t, j, el, pt)
                ==> {
                let u = extended_item(
                    s.rows().last(r, t),
                    s.rows().every as nat,
                    s.rows().members(r, t),
                    j,
                );
                &&& j < s.rows().members(r, t) && 0 <= u <= t && live_at(
                    s.m,
                    s.args,
                    a.outputs[o],
                    u,
                )
                &&& stored_by(s.m, s.args, a, o, q, pt, (u, el))
            },
{
    let wide = a.outputs[o].view.bounds[2].constant;
    lemma_store_terms(a.outputs[o].view, s.x, s.slots, s.pages);
    s.lemma_request(q, t, r);
    assert forall|j: int, el: int, pt: Point|
        s.rows().old_members(r, t) <= j && #[trigger] at_ije(
            s.m,
            s.args,
            q.view,
            t,
            j,
            el,
            pt,
        ) implies {
        let u = extended_item(
            s.rows().last(r, t),
            s.rows().every as nat,
            s.rows().members(r, t),
            j,
        );
        &&& j < s.rows().members(r, t) && 0 <= u <= t && live_at(s.m, s.args, a.outputs[o], u)
        &&& stored_by(s.m, s.args, a, o, q, pt, (u, el))
    } by {
        s.lemma_read_point(q, wide, pt);
        assert(own_here(s, a, o, q, pt)) by {
            reveal(own_here);
        }
        lemma_own(s, a, o, q, pt);
    }
}

/// How many numbers a member of the read has.
proof fn lemma_wide(s: Step, a: KernelContract, o: int, q: Port, t: int, j: int)
    requires
        held_by(s, a, o, q),
    ensures
        member_len(s.args, q.view, t, j) == a.outputs[o].view.bounds[2].constant,
{
    let wide = a.outputs[o].view.bounds[2].constant;
    lemma_store_terms(a.outputs[o].view, s.x, s.slots, s.pages);
    lemma_read_terms(q, s.x);
    assert(q.view.bounds[2] == s.x.wide);
    lemma_number_linear(s.args, seq![t, j], wide);
}

/// No member lacks a number.
proof fn lemma_true_has(s: Step, a: KernelContract, o: int, q: Port, t: int, r: int)
    requires
        held_by(s, a, o, q),
        0 <= t < s.rows().items,
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        forall|j: int, el: int|
            0 <= j < s.rows().members(r, t) && 0 <= el < member_len(s.args, q.view, t, j)
                ==> #[trigger] has_point(s.m, s.args, q.view, t, j, el),
{
    s.lemma_request(q, t, r);
    assert forall|j: int, el: int|
        0 <= j < s.rows().members(r, t) && 0 <= el < member_len(
            s.args,
            q.view,
            t,
            j,
        ) implies #[trigger] has_point(s.m, s.args, q.view, t, j, el) by {
        lemma_wide(s, a, o, q, t, j);
        lemma_has(s, a, o, q, (t, j), r, el);
    }
}

/// The statement for an item of a step of which all is known.
proof fn lemma_true(s: Step, a: KernelContract, o: int, q: Port, t: int, r: int)
    requires
        held_by(s, a, o, q),
        0 <= t < s.rows().items,
        q.pin.get() matches Some(pin) && pinned_at(s.m, s.args, pin, t) == Some(r),
    ensures
        goes_on_true(s.m, s.args, a, o, (q, s.x), t),
{
    assert(own_of(s.x).every == s.rows().every) by {
        lemma_up_to_reader_form();
        s.lemma_sized();
    }
    assert(q.zero.len() == 0) by {
        reveal(read_form);
    }
    s.lemma_request(q, t, r);
    s.lemma_members(q, t, r);
    s.rows().lemma_counts(t, r);
    lemma_true_cut(s, a, o, q, t, r);
    lemma_true_old(s, a, o, q, t, r);
    lemma_true_own(s, a, o, q, t, r);
    lemma_true_has(s, a, o, q, t, r);
}

/// **A port may go on with the values of the step** (`goes_on`): for every memory at the unit's
/// entry and all arguments where the facts of the joined contract hold, and every item with its
/// request, the join says what the store and the read do one after the other (`goes_on_true`).
pub(super) proof fn lemma_goes_on(
    m: Mem,
    args: Args,
    a: KernelContract,
    k: KernelContract,
    o: int,
    q: Port,
    (t, r): (int, int),
)
    requires
        goes_on(a, k, o, q),
        ints_hold(event(behind(a, k)).int_pre, m, args),
        0 <= t < item_count(m, args, k),
        q.pin.get() matches Some(pin) && pinned_at(m, args, pin, t) == Some(r),
    ensures
        goes_on_true(m, args, a, o, (q, rows_of(k, q)), t),
{
    let (x, out) = (rows_of(k, q), a.outputs[o]);
    assert(exists|most: int, held: Var| #[trigger] read_asks(a, k, x, most, held)) by {
        reveal(goes_on);
    }
    let (most, held) = choose|most: int, held: Var| #[trigger] read_asks(a, k, x, most, held);
    let (slots, pages) = (out.live[0].words[0].1, out.view.bounds[page_at(x)].terms[0].1);
    let s = Step { m, args, x, slots, pages, most, held };
    lemma_step(s, a, k, o, q, t, r);
    lemma_true(s, a, o, q, t, r);
}

} // verus!
