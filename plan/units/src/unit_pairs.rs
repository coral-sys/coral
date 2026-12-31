//! **Two outputs of one unit never store in one place** (`lemma_pair_apart`): when a pair passes
//! (`pair_fits`) and the check that asks each pair of a unit's outputs (`check_outputs_apart`).
//! What one output needs by itself is `unit_out`'s.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::bindings::*;
use crate::counts::*;
use crate::unit::*;
use crate::one_output::*;
use crate::unit_out::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::words::*;
use coral_plan_analysis::coverage::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::{
    cell_fits, cells_fit_pre, lemma_view_fits_pre, view_fits, view_fits_pre,
};
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_analysis::overlap::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::place::*;
use coral_plan_ir::refusal::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::buffer_bytes;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The buffer output `o` stores in.
// verus-lint: allow(no-new-open-spec): a name for one field
pub open spec fn write_buffer(k: KernelContract, o: int) -> BufferId {
    k.outputs[o].view.write_units[0].buffer
}

/// Outputs `x` and `y` never meet, whichever items store them: they store through one write unit
/// each in different tiles; or all their write units lie in one buffer, and the unit's entry facts
/// and the ranges of the parameters keep each two of them apart (`overlap::meet_only`). A copy's
/// leaf has no write unit (`copy_leaf`): it claims no byte.
// verus-lint: allow(no-new-open-spec): the quick look at the tiles, and the one rule
pub open spec fn pair_fits(f: FrameData, kd: ContractData, x: int, y: int) -> bool {
    let k = kd.den();
    let (v, w) = (k.outputs[x].view, k.outputs[y].view);
    ||| v.write_units.len() == 0 || w.write_units.len() == 0
    ||| v.write_units.len() == 1 && w.write_units.len() == 1 && tiles_apart(
        f.den(),
        write_buffer(k, x),
        write_buffer(k, y),
    )
    ||| keeps_views_apart(f.params@, entry_facts(kd.events@), v, w)
}

/// No two outputs meet.
#[verifier::opaque]
pub open spec fn outs_apart(f: FrameData, k: ContractData) -> bool {
    forall|x: int, y: int| 0 <= x < y < k.outputs@.len() ==> #[trigger] pair_fits(f, k, x, y)
}

// ---------------------------------------------------------------- Why such a pair never meets
/// An output that passes stays in its buffers at the unit's entry, where the first event's facts
/// hold.
proof fn lemma_stored_fits(f: FrameData, k: ContractData, b: BindingData, o: int, len: u64)
    requires
        out_fits(f, k, b, o, len),
    ensures
        view_fits_pre(f, k.outputs@[o].view, entry_facts(k.events@)),
{
    reveal(out_exact);
}

/// The one write unit of a view that stays in its buffers stores in its buffer alone.
pub(crate) proof fn lemma_unit_in_buffer(
    a: FrameArgs,
    m: Mem,
    v: ViewData,
    pre: Seq<AssertData>,
    pt: Point,
)
    requires
        a.ok(),
        view_fits_pre(a.f, v, pre),
        ints_hold(asserts_den(pre), m, a.args),
        v.den().write_units.len() == 1,
        point_ok(m, a.args, v.den(), pt),
    ensures
        cell_bytes(m, a.args, pt, v.den().write_units[0]).subset_of(
            buffer_bytes(a.args, a.f.den(), v.den().write_units[0].buffer),
        ),
        a.f.den().buffers.contains_key(v.den().write_units[0].buffer),
{
    let u = v.write_units@[0];
    assert(v.den().write_units[0] == u.den()) by {
        reveal(ViewData::den);
    }
    assert(v.rank == v.bounds@.len() && cell_fits(a.f, u, linears_den(v.bounds@), v, pre)) by {
        reveal(view_fits_pre);
        reveal(cells_fit_pre);
        reveal(ViewData::den);
    }
    lemma_fitting_cell_in(a, m, v, pre, pt, u);
    reveal(FrameData::den);
}

/// Which of two views comes first does not matter.
proof fn lemma_separate_back(m: Mem, args: Args, v1: View, v2: View)
    requires
        views_separate(m, args, v1, v2),
    ensures
        views_separate(m, args, v2, v1),
{
    assert forall|p2: Point, p1: Point, k2: int, k1: int|
        #![trigger cell_bytes(m, args, p2, v2.write_units[k2]), cell_bytes(m, args, p1, v1.write_units[k1])]
        point_ok(m, args, v2, p2) && point_ok(m, args, v1, p1) && 0 <= k2 < v2.write_units.len()
            && 0 <= k1 < v1.write_units.len() implies units_separate(
        m,
        args,
        v2,
        p2,
        k2,
        v1,
        p1,
        k1,
    ) by {
        assert(units_separate(m, args, v1, p1, k1, v2, p2, k2));
    }
}

/// The one write unit of each of two such outputs, at a point of each: in different tiles they
/// share no byte.
proof fn lemma_units_in_other_tiles(
    a: FrameArgs,
    m: Mem,
    x: (ViewData, Point),
    y: (ViewData, Point),
    pre: Seq<AssertData>,
)
    requires
        a.ok(),
        view_fits_pre(a.f, x.0, pre) && view_fits_pre(a.f, y.0, pre),
        ints_hold(asserts_den(pre), m, a.args),
        x.0.den().write_units.len() == 1 && y.0.den().write_units.len() == 1,
        tiles_apart(a.f.den(), x.0.den().write_units[0].buffer, y.0.den().write_units[0].buffer),
        point_ok(m, a.args, x.0.den(), x.1) && point_ok(m, a.args, y.0.den(), y.1),
    ensures
        cell_bytes(m, a.args, x.1, x.0.den().write_units[0]).disjoint(
            cell_bytes(m, a.args, y.1, y.0.den().write_units[0]),
        ),
{
    lemma_unit_in_buffer(a, m, x.0, pre, x.1);
    lemma_unit_in_buffer(a, m, y.0, pre, y.1);
    lemma_tiles_disjoint(
        a.d,
        a.q,
        a.args,
        x.0.den().write_units[0].buffer,
        y.0.den().write_units[0].buffer,
    );
}

/// Two outputs that stay in their buffers and store in different tiles are separate.
proof fn lemma_other_tiles(a: FrameArgs, m: Mem, v: ViewData, w: ViewData, pre: Seq<AssertData>)
    requires
        a.ok(),
        view_fits_pre(a.f, v, pre) && view_fits_pre(a.f, w, pre),
        ints_hold(asserts_den(pre), m, a.args),
        v.den().write_units.len() == 1 && w.den().write_units.len() == 1,
        tiles_apart(a.f.den(), v.den().write_units[0].buffer, w.den().write_units[0].buffer),
    ensures
        views_separate(m, a.args, v.den(), w.den()),
{
    let (vd, wd) = (v.den(), w.den());
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, a.args, p1, vd.write_units[k1]), cell_bytes(m, a.args, p2, wd.write_units[k2])]
        point_ok(m, a.args, vd, p1) && point_ok(m, a.args, wd, p2) && 0 <= k1 < vd.write_units.len()
            && 0 <= k2 < wd.write_units.len() implies units_separate(
        m,
        a.args,
        vd,
        p1,
        k1,
        wd,
        p2,
        k2,
    ) by {
        assert(k1 == 0 && k2 == 0);
        lemma_units_in_other_tiles(a, m, (v, p1), (w, p2), pre);
    }
}

/// **Two outputs that pass never store in one place.**
pub proof fn lemma_pair_apart(h: Here, x: UnitIn, o: (int, int), len: (u64, u64))
    requires
        x.at(h),
        0 <= o.0 < o.1 < x.k.outputs@.len() && o.1 < x.b.outputs@.len(),
        out_fits(x.a.f, x.k, x.b, o.0, len.0) && out_fits(x.a.f, x.k, x.b, o.1, len.1),
        pair_fits(x.a.f, x.k, o.0, o.1),
    ensures
        views_separate(h.m, h.args, h.k.outputs[o.0].view, h.k.outputs[o.1].view),
        views_separate(h.m, h.args, h.k.outputs[o.1].view, h.k.outputs[o.0].view),
{
    lemma_unit_in(h, x);
    lemma_out_data(x.k, x.b, o.0);
    lemma_out_data(x.k, x.b, o.1);
    let (f, pre) = (x.a.f, entry_facts(x.k.events@));
    let (v, w) = (x.k.outputs@[o.0].view, x.k.outputs@[o.1].view);
    if v.den().write_units.len() == 0 || w.den().write_units.len() == 0 {
        // Separation speaks of two write units, one of each.
    } else if keeps_views_apart(f.params@, pre, v.den(), w.den()) {
        lemma_views_apart(f.params@, pre, v.den(), w.den(), h.m, h.args);
    } else {
        lemma_stored_fits(f, x.k, x.b, o.0, len.0);
        lemma_stored_fits(f, x.k, x.b, o.1, len.1);
        lemma_other_tiles(x.a, h.m, v, w, pre);
    }
    lemma_separate_back(h.m, h.args, v.den(), w.den());
}

// ---------------------------------------------------------------- Executable
/// `stores_in_one_buffer`.
pub(crate) fn check_stores_in_one_buffer(v: &ViewData) -> (ok: bool)
    ensures
        ok ==> stores_in_one_buffer(v.den()) && v.write_units@.len() > 0,
{
    if v.rank != v.bounds.len() as u64 || v.write_units.is_empty() {
        return false;
    }
    let b = v.write_units[0].buffer.0;
    let mut c: usize = 0;
    while c < v.write_units.len()
        invariant
            c <= v.write_units@.len(),
            forall|k: int|
                0 <= k < c ==> (#[trigger] v.write_units@[k]).buffer.0 == b
                    && v.write_units@[k].width > 0,
        decreases v.write_units@.len() - c,
    {
        if v.write_units[c].buffer.0 != b || v.write_units[c].width == 0 {
            return false;
        }
        c += 1;
    }
    proof {
        reveal(stores_in_one_buffer);
        reveal(ViewData::den);
    }
    true
}

/// `keeps_views_apart`, soundly, with the facts `pre`.
pub fn check_keeps_views_apart(
    ps: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    v: &ViewData,
    w: &ViewData,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> keeps_views_apart(ps@, listed(pre@), v.den(), w.den()),
{
    if !check_stores_in_one_buffer(v) || !check_stores_in_one_buffer(w) || v.write_units[0].buffer.0
        != w.write_units[0].buffer.0 {
        return false;
    }
    let ghost (x, y) = (v.den(), w.den());
    assert(x.write_units == cells_den(v.write_units@) && y.write_units == cells_den(w.write_units@))
        by {
        reveal(ViewData::den);
    }
    let mut c: usize = 0;
    while c < v.write_units.len()
        invariant
            c <= v.write_units@.len() && x == v.den() && y == w.den(),
            x.write_units == cells_den(v.write_units@) && y.write_units == cells_den(
                w.write_units@,
            ),
            forall|k: int, j: int|
                0 <= k < c && 0 <= j < y.write_units.len() ==> #[trigger] meet_only(
                    ps@,
                    listed(pre@),
                    cell_access(x, x.write_units[k], 0),
                    cell_access(y, y.write_units[j], 0),
                    Meeting::Never,
                ),
        decreases v.write_units@.len() - c,
    {
        let mut e: usize = 0;
        while e < w.write_units.len()
            invariant
                c < v.write_units@.len() && e <= w.write_units@.len() && x == v.den() && y
                    == w.den(),
                x.write_units == cells_den(v.write_units@) && y.write_units == cells_den(
                    w.write_units@,
                ),
                forall|j: int|
                    0 <= j < e ==> #[trigger] meet_only(
                        ps@,
                        listed(pre@),
                        cell_access(x, x.write_units[c as int], 0),
                        cell_access(y, y.write_units[j], 0),
                        Meeting::Never,
                    ),
            decreases w.write_units@.len() - e,
        {
            let (a, b) = (
                cell_access_ref(v, &v.write_units[c], 0),
                cell_access_ref(w, &w.write_units[e], 0),
            );
            if !asked.meet_only(ps, pre, (a, b), MeetingRef::Never, steps) {
                return false;
            }
            e += 1;
        }
        c += 1;
    }
    proof {
        reveal(keeps_views_apart);
    }
    true
}

/// `pair_fits`, soundly, with the unit's entry facts `pre`.
fn check_output_pair_apart(
    f: &FrameData,
    k: &ContractData,
    pre: &Vec<&AssertData>,
    x: usize,
    y: usize,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    requires
        x < k.outputs@.len() && y < k.outputs@.len() && listed(pre@) == entry_facts(k.events@),
    ensures
        ok ==> pair_fits(*f, *k, x as int, y as int),
{
    let (v, w) = (&k.outputs[x].view, &k.outputs[y].view);
    proof {
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(k.den().outputs[x as int] == k.outputs@[x as int].den());
        assert(k.den().outputs[y as int] == k.outputs@[y as int].den());
    }
    if v.write_units.is_empty() || w.write_units.is_empty() {
        return true;
    }
    proof {
        assert(write_buffer(k.den(), x as int) == BufferId(v.write_units@[0].buffer.0 as nat));
        assert(write_buffer(k.den(), y as int) == BufferId(w.write_units@[0].buffer.0 as nat));
    }
    if v.write_units.len() == 1 && w.write_units.len() == 1 && check_tiles_apart(
        f,
        v.write_units[0].buffer.0,
        w.write_units[0].buffer.0,
    ) {
        return true;
    }
    // Where no table says where the two lie, the unit's facts seldom matter: and a question without
    // them is the same for all units that store so.

    if stores_by_no_table(v) && stores_by_no_table(w) {
        let none: Vec<&AssertData> = Vec::new();
        if check_keeps_views_apart(&f.params, &none, v, w, asked, steps) {
            proof {
                assert(listed(none@) =~= Seq::<AssertData>::empty());
                lemma_apart_by_no_fact(f.params@, listed(pre@), v.den(), w.den());
            }
            return true;
        }
    }
    check_keeps_views_apart(&f.params, pre, v, w, asked, steps)
}

/// Where the view stores is said without a word of a table. No proof reads the answer.
fn stores_by_no_table(v: &ViewData) -> bool {
    let mut i: usize = 0;
    while i < v.guards.len()
        decreases v.guards@.len() - i,
    {
        if !v.guards[i].words.is_empty() {
            return false;
        }
        i += 1;
    }
    let mut c: usize = 0;
    while c < v.write_units.len()
        decreases v.write_units@.len() - c,
    {
        if !v.write_units[c].offset.words.is_empty() {
            return false;
        }
        c += 1;
    }
    true
}

/// Two views that never meet by no fact at all never meet by any.
proof fn lemma_apart_by_no_fact(ps: Seq<Ivl>, pre: Seq<AssertData>, v: View, w: View)
    requires
        keeps_views_apart(ps, Seq::empty(), v, w),
    ensures
        keeps_views_apart(ps, pre, v, w),
{
    reveal(keeps_views_apart);
    assert forall|a: Access, b: Access|
        meet_only(ps, Seq::empty(), a, b, Meeting::Never) implies #[trigger] meet_only(
        ps,
        pre,
        a,
        b,
        Meeting::Never,
    ) by {
        reveal(meet_only);
        assert(asserts_den(Seq::<AssertData>::empty()) =~= Seq::<MemAssert>::empty());
    }
}

/// `outs_apart`. Quadratic in one kernel's outputs.
pub(crate) fn check_outputs_apart(
    f: &FrameData,
    k: &ContractData,
    at: Site,
    asked: &mut Answers,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        k.events@.len() > 0,
    ensures
        r is Ok ==> forall|x: int, y: int|
            0 <= x < y < k.outputs@.len() ==> #[trigger] pair_fits(*f, *k, x, y),
{
    let pre = refs_of(&k.events[0].int_pre);
    let mut y: usize = 0;
    while y < k.outputs.len()
        invariant
            y <= k.outputs@.len() && listed(pre@) == entry_facts(k.events@),
            forall|a: int, c: int| 0 <= a < c < y ==> #[trigger] pair_fits(*f, *k, a, c),
        decreases k.outputs@.len() - y,
    {
        let mut x: usize = 0;
        while x < y
            invariant
                x <= y < k.outputs@.len() && listed(pre@) == entry_facts(k.events@),
                forall|a: int| 0 <= a < x ==> #[trigger] pair_fits(*f, *k, a, y as int),
            decreases y - x,
        {
            *steps = steps.saturating_add(1);
            if !check_output_pair_apart(f, k, &pre, x, y, asked, steps) {
                return Err(refuse(OUTPUTS_TOUCH, at, None, vec![x as i64, y as i64]));
            }
            x += 1;
        }
        y += 1;
    }
    Ok(())
}

} // verus!
