//! **Does an event write a byte that is read?** Asked of an event that runs between the place where
//! a value or an integer fact was made and the place where it is read. One question for every
//! layout: each write unit of the event against each place that is read (`read_places`), by the
//! overlap rule (`overlap::meet_only`, never).
//!
//! **A write unit spares a place** (`place_spared`) in one of two ways:
//! - *Other tiles.* The two buffers share no tile, and the event's own start facts keep the write
//!   in its buffer. Without the second half a page number out of a table could carry a write from
//!   its own pool into the next one.
//! - *Other bytes.* The two buffers lie a fixed number of bytes apart, and the write never meets
//!   the place where the facts `pre` hold.
//!
//! **`pre` is the caller's to justify**: facts that hold when the event starts, which are its own
//! start facts and facts that the reader carries whose source ran before. A fact about a later
//! moment would let a write pass that the memory of its own moment does not keep apart.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::bytes_apart::bufs_apart;
use crate::inside::*;
use crate::overlap::*;
use crate::read_places::*;
use crate::shared_answers::SharedAnswers;
#[cfg(verus_keep_ghost)]
use crate::touch::ready;
use crate::tiles::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::ids::*;
use coral_plan_ir::place::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// One write unit of an event.
pub ghost struct WriteUnit {
    /// The write view.
    pub view: ViewData,
    /// Which of its write units.
    pub unit: int,
    /// The event's start facts, which keep the write in its buffer.
    pub own: Seq<AssertData>,
}

/// Write unit `k` of write view `j` of event `e`.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn unit_of(e: EventData, j: int, k: int) -> WriteUnit {
    WriteUnit { view: e.writes@[j], unit: k, own: e.int_pre@ }
}

/// The write unit `w` stays in its buffer where the event's start facts hold, and that buffer
/// shares no tile with `buf`.
#[verifier::opaque]
pub open spec fn tiles_spared(f: FrameData, w: WriteUnit, buf: BufferIx) -> bool {
    view_fits_pre(f, w.view, w.own) && bufs_apart(f, w.view.write_units@[w.unit].buffer, buf)
}

/// The two buffers lie a fixed number of bytes apart, and the write unit `w` never meets the place
/// `r` where the facts `pre` hold.
#[verifier::opaque]
pub open spec fn bytes_spared(
    f: FrameData,
    w: WriteUnit,
    pre: Seq<AssertData>,
    r: ReadPlace,
) -> bool {
    let c = w.view.write_units@[w.unit];
    exists|s: int| #[trigger]
        shift_ok(f, c.buffer, r.buf, s) && meet_only(
            f.params@,
            pre,
            cell_access(w.view.den(), c.den(), s),
            r.at,
            Meeting::Never,
        )
}

/// **The write unit `w` shares no byte with the place `r`**, where the facts `pre` hold.
// verus-lint: allow(no-new-open-spec): two cases
pub open spec fn place_spared(
    f: FrameData,
    w: WriteUnit,
    pre: Seq<AssertData>,
    r: ReadPlace,
) -> bool {
    tiles_spared(f, w, r.buf) || bytes_spared(f, w, pre, r)
}

/// **Event `e` writes no byte of the places `rs`**, where the facts `pre` hold.
#[verifier::opaque]
pub open spec fn event_spares_places(
    f: FrameData,
    e: EventData,
    pre: Seq<AssertData>,
    rs: Seq<ReadPlace>,
) -> bool {
    forall|j: int, k: int, i: int|
        0 <= j < e.writes@.len() && 0 <= k < e.writes@[j].write_units@.len() && 0 <= i < rs.len()
            ==> place_spared(f, #[trigger] unit_of(e, j, k), pre, #[trigger] rs[i])
}

/// It does so for its tiles alone, whatever else holds: each of its writes stays in its buffer, and
/// that shares no tile with a buffer of the places.
#[verifier::opaque]
pub open spec fn event_on_other_tiles(f: FrameData, e: EventData, rs: Seq<ReadPlace>) -> bool {
    forall|j: int, k: int, i: int|
        0 <= j < e.writes@.len() && 0 <= k < e.writes@[j].write_units@.len() && 0 <= i < rs.len()
            ==> tiles_spared(f, #[trigger] unit_of(e, j, k), (#[trigger] rs[i]).buf)
}

/// **Each write of event `e` stays in its buffers where the event's start facts hold.** Shown once
/// for an event, it serves every read that is held against it.
#[verifier::opaque]
pub open spec fn writes_stay(f: FrameData, e: EventData) -> bool {
    forall|j: int|
        0 <= j < e.writes@.len() ==> view_fits_pre(f, #[trigger] e.writes@[j], e.int_pre@)
}

/// No fact is needed then.
pub proof fn lemma_on_other_tiles(
    f: FrameData,
    e: EventData,
    pre: Seq<AssertData>,
    rs: Seq<ReadPlace>,
)
    requires
        event_on_other_tiles(f, e, rs),
    ensures
        event_spares_places(f, e, pre, rs),
{
    reveal(event_on_other_tiles);
    reveal(event_spares_places);
}

// ---------------------------------------------------------------- What it gives
/// Write unit `w` stores byte `y` at point `p`.
spec fn stored(m: Mem, args: Args, w: WriteUnit, p: Point, y: Addr) -> bool {
    &&& 0 <= w.unit < w.view.write_units@.len()
    &&& point_ok(m, args, w.view.den(), p)
    &&& cell_bytes(m, args, p, w.view.write_units@[w.unit].den()).contains(y)
}

/// A plan invocation's plan, its arguments, and the frame of the plan.
type Ran = (Deployment, nat, Args, FrameData);

/// The arguments are the frame's.
spec fn ran_ok(at: Ran) -> bool {
    args_ok(at.0, at.1, at.2) && at.0.plans[at.1 as int].frame == at.3.den()
}

/// The arguments of a plan invocation are ready for the byte lemmas.
pub proof fn lemma_ready(d: Deployment, q: nat, args: Args, f: FrameData)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
    ensures
        ready(args, f),
{
    lemma_frame_params(d, q, args, f);
    reveal(ready);
}

/// **No byte that the write unit stores is read at a place that it spares.**
proof fn lemma_place_spared(
    at: Ran,
    m: Mem,
    w: WriteUnit,
    pre: Seq<AssertData>,
    r: ReadPlace,
    p: Point,
    y: Addr,
)
    requires
        ran_ok(at),
        ints_hold(asserts_den(w.own), m, at.2) && ints_hold(asserts_den(pre), m, at.2),
        place_spared(at.3, w, pre, r),
        stored(m, at.2, w, p, y),
    ensures
        !taken(m, at.2, at.3, r, y),
{
    let (d, pl, args, f) = at;
    let c = w.view.write_units@[w.unit];
    let (b, rb) = (BufferId(c.buffer.0 as nat), BufferId(r.buf.0 as nat));
    lemma_ready(d, pl, args, f);
    reveal(taken);
    if tiles_spared(f, w, r.buf) {
        reveal(tiles_spared);
        assert(cell_fits(f, c, linears_den(w.view.bounds@), w.view, w.own)) by {
            reveal(view_fits_pre);
            reveal(cells_fit_pre);
        }
        lemma_cell_stays((m, args, f), w.view, w.own, c, p);
        reveal(bufs_apart);
        reveal(FrameData::den);
        lemma_tiles_disjoint(d, pl, args, b, rb);
        assert(buffer_bytes(args, f.den(), b).contains(y));
    } else if taken(m, args, f, r, y) {
        let q = choose|q: Point| #[trigger] taken_at(m, args, r, q, y);
        reveal(bytes_spared);
        let v = w.view.den();
        let s = choose|s: int| #[trigger]
            shift_ok(f, c.buffer, r.buf, s) && meet_only(
                f.params@,
                pre,
                cell_access(v, c.den(), s),
                r.at,
                Meeting::Never,
            );
        lemma_shift((d, pl, args, f), c.buffer, r.buf, s);
        lemma_frame_params(d, pl, args, f);
        let a = cell_access(v, c.den(), s);
        assert(counts(m, args, a, p));
        assert(share(m, args, a, p, r.at, q));
        reveal(meet_only);
    }
}

/// A byte that an event writes is stored by one of its write units, at one of its points.
proof fn lemma_stored(m: Mem, args: Args, e: EventData, y: Addr) -> (r: (int, int, Point))
    requires
        views_write_bytes(m, args, e.den().writes).contains(y),
    ensures
        0 <= r.0 < e.writes@.len() && 0 <= r.1 < e.writes@[r.0].write_units@.len(),
        stored(m, args, unit_of(e, r.0, r.1), r.2, y),
{
    reveal(EventData::den);
    let ws = e.den().writes;
    let j = choose|j: int|
        0 <= j < ws.len() && #[trigger] view_write_bytes(m, args, ws[j]).contains(y);
    let v = e.writes@[j];
    assert(ws[j] == v.den());
    let p = choose|p: Point| #[trigger]
        point_ok(m, args, v.den(), p) && cells_bytes(m, args, p, v.den().write_units).contains(y);
    let us = v.den().write_units;
    let k = choose|k: int|
        0 <= k < us.len() && #[trigger] cell_bytes(m, args, p, us[k]).contains(y);
    assert(us.len() == v.write_units@.len() && us[k] == v.write_units@[k].den()) by {
        reveal(ViewData::den);
    }
    (j, k, p)
}

/// **An event that spares an assertion's places writes no byte of its footprint**: what it writes
/// in the memory `ms.0` where it starts, against what is read in `ms.1`. The two are one memory, or
/// the places hang on none.
pub proof fn lemma_event_spares_places(
    at: (Deployment, nat, Args, FrameData),
    ms: (Mem, Mem),
    e: EventData,
    pres: (Seq<AssertData>, Seq<AssertData>),
    rs: Seq<ReadPlace>,
    a: MemAssert,
)
    requires
        args_ok(at.0, at.1, at.2) && at.0.plans[at.1 as int].frame == at.3.den(),
        event_spares_places(at.3, e, pres.0, rs),
        reads_all(at.3, rs, a, pres.1),
        ms.0 == ms.1 || fixed(rs),
        ints_hold(e.den().int_pre, ms.0, at.2) && ints_hold(asserts_den(pres.0), ms.0, at.2),
        ints_hold(asserts_den(pres.1), ms.1, at.2),
    ensures
        views_write_bytes(ms.0, at.2, e.den().writes).disjoint(footprint(ms.1, at.2, a)),
{
    let (args, f) = (at.2, at.3);
    assert(e.den().int_pre == asserts_den(e.int_pre@)) by {
        reveal(EventData::den);
    }
    lemma_ready(at.0, at.1, args, f);
    assert forall|y: Addr| #[trigger]
        views_write_bytes(ms.0, args, e.den().writes).contains(y) implies !footprint(
        ms.1,
        args,
        a,
    ).contains(y) by {
        if footprint(ms.1, args, a).contains(y) {
            let (j, k, p) = lemma_stored(ms.0, args, e, y);
            reveal(reads_all);
            let i = choose|i: int| 0 <= i < rs.len() && #[trigger] taken(ms.1, args, f, rs[i], y);
            if ms.0 != ms.1 {
                lemma_fixed(rs, i, (ms.1, ms.0), args, f, y);
            }
            let w = unit_of(e, j, k);
            assert(place_spared(f, w, pres.0, rs[i])) by {
                reveal(event_spares_places);
            }
            lemma_place_spared(at, ms.0, w, pres.0, rs[i], p, y);
        }
    }
}

// ---------------------------------------------------------------- An assertion that needs no fact
// to be read
/// **Event `e` writes nothing that assertion `a` reads, in any two memories**: where its own start
/// facts hold it spares every place that `a` reads, and these hang on no memory.
#[verifier::opaque]
pub open spec fn event_spares_always(f: FrameData, e: EventData, a: MemAssert) -> bool {
    exists|rs: Seq<ReadPlace>| #[trigger]
        event_spares_places(f, e, e.int_pre@, rs) && fixed(rs) && reads_all(f, rs, a, Seq::empty())
}

/// It gives the core's `writes_disjoint_from_fact`.
pub proof fn lemma_event_spares_always(
    at: (Deployment, nat, Args, FrameData),
    e: EventData,
    a: MemAssert,
)
    requires
        args_ok(at.0, at.1, at.2) && at.0.plans[at.1 as int].frame == at.3.den(),
        event_spares_always(at.3, e, a),
    ensures
        writes_disjoint_from_fact(e.den(), at.2, a),
{
    reveal(event_spares_always);
    let args = at.2;
    let own = e.int_pre@;
    let none = Seq::<AssertData>::empty();
    let rs = choose|rs: Seq<ReadPlace>| #[trigger]
        event_spares_places(at.3, e, own, rs) && fixed(rs) && reads_all(at.3, rs, a, none);
    assert(e.den().int_pre == asserts_den(own)) by {
        reveal(EventData::den);
    }
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.den().int_pre, m1, args) implies views_write_bytes(
        m1,
        args,
        e.den().writes,
    ).disjoint(#[trigger] footprint(m2, args, a)) by {
        assert(ints_hold(asserts_den(none), m2, args));
        lemma_event_spares_places(at, (m1, m2), e, (own, none), rs, a);
    }
}

// ---------------------------------------------------------------- Decided
/// `tiles_spared`, soundly; `stays` says that the event's start facts keep the view in its buffers.
fn check_tiles_spared(
    f: &FrameData,
    w: Ghost<WriteUnit>,
    b: BufferIx,
    stays: bool,
    buf: BufferIx,
) -> (r: bool)
    requires
        b == w@.view.write_units@[w@.unit].buffer,
        stays ==> view_fits_pre(*f, w@.view, w@.own),
    ensures
        r ==> tiles_spared(*f, w@, buf),
{
    proof {
        reveal(tiles_spared);
        reveal(bufs_apart);
    }
    stays && b.0 < f.buffers.len() as u64 && buf.0 < f.buffers.len() as u64 && check_tiles_apart(
        f,
        b.0,
        buf.0,
    )
}

/// `place_spared` of each place by write unit `jk.1` of write view `jk.0`, soundly: other tiles
/// first, which is quick and enough for most; `jk.2` says that the event's start facts keep the
/// view in its buffers.
fn check_unit_spares(
    f: &FrameData,
    e: &EventData,
    jk: (usize, usize, bool),
    pre: &Vec<&AssertData>,
    rs: &Vec<ReadRef<'_>>,
    answers: &SharedAnswers,
    steps: &mut u64,
) -> (r: bool)
    requires
        jk.0 < e.writes@.len() && jk.1 < e.writes@[jk.0 as int].write_units@.len(),
        jk.2 ==> view_fits_pre(*f, e.writes@[jk.0 as int], e.int_pre@),
    ensures
        r ==> forall|i: int|
            0 <= i < places_den(rs@).len() ==> place_spared(
                *f,
                unit_of(*e, jk.0 as int, jk.1 as int),
                listed(pre@),
                #[trigger] places_den(rs@)[i],
            ),
{
    count(steps, rs.len() as u64);
    let stays = jk.2;
    let v = &e.writes[jk.0];
    let c = &v.write_units[jk.1];
    let ghost w = unit_of(*e, jk.0 as int, jk.1 as int);
    let mut i: usize = 0;
    while i < rs.len()
        invariant
            i <= rs@.len(),
            w == unit_of(*e, jk.0 as int, jk.1 as int),
            jk.1 < v.write_units@.len(),
            *v == w.view && *c == v.write_units@[jk.1 as int] && w.unit == jk.1,
            stays ==> view_fits_pre(*f, w.view, w.own),
            forall|j: int|
                0 <= j < i ==> place_spared(*f, w, listed(pre@), #[trigger] places_den(rs@)[j]),
        decreases rs@.len() - i,
    {
        proof {
            lemma_place_at(rs@, i as int);
        }
        let r = &rs[i];
        let buf = r.buffer();
        if !check_tiles_spared(f, Ghost(w), c.buffer, stays, buf) {
            let s = match find_buffer_shift(f, c.buffer, buf) {
                Some(s) => s,
                None => return false,
            };
            if !r.check_never_met(&f.params, pre, cell_access_ref(v, c, s), answers, steps) {
                return false;
            }
            assert(bytes_spared(*f, w, listed(pre@), r.den())) by {
                reveal(bytes_spared);
                assert(shift_ok(*f, c.buffer, buf, s as int));
            }
        }
        i += 1;
    }
    proof {
        reveal(places_den);
    }
    true
}

/// `event_on_other_tiles`, soundly: enough for all but a few events in a thousand, and no list of
/// facts has to be made for it. `stay` says that `writes_stay` is shown already; without it each
/// write is asked.
pub fn check_event_on_other_tiles(
    f: &FrameData,
    e: &EventData,
    stay: bool,
    rs: &Vec<ReadRef<'_>>,
    steps: &mut u64,
) -> (r: bool)
    requires
        stay ==> writes_stay(*f, *e),
    ensures
        r ==> event_on_other_tiles(*f, *e, places_den(rs@)),
{
    let mut j: usize = 0;
    while j < e.writes.len()
        invariant
            j <= e.writes@.len(),
            stay ==> writes_stay(*f, *e),
            forall|j2: int, k: int, i: int|
                0 <= j2 < j && 0 <= k < e.writes@[j2].write_units@.len() && 0 <= i < places_den(
                    rs@,
                ).len() ==> tiles_spared(
                    *f,
                    #[trigger] unit_of(*e, j2, k),
                    (#[trigger] places_den(rs@)[i]).buf,
                ),
        decreases e.writes@.len() - j,
    {
        let v = &e.writes[j];
        if !check_view_on_other_tiles(f, v, rs, steps) || !(stay || check_view_fits_given_facts(
            f,
            v,
            &e.int_pre,
            steps,
        )) {
            return false;
        }
        proof {
            reveal(tiles_spared);
            reveal(writes_stay);
        }
        j += 1;
    }
    proof {
        reveal(event_on_other_tiles);
    }
    true
}

/// No write unit of `v` shares a tile with a buffer of the places.
fn check_view_on_other_tiles(
    f: &FrameData,
    v: &ViewData,
    rs: &Vec<ReadRef<'_>>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> forall|k: int, i: int|
            0 <= k < v.write_units@.len() && 0 <= i < places_den(rs@).len() ==> bufs_apart(
                *f,
                (#[trigger] v.write_units@[k]).buffer,
                (#[trigger] places_den(rs@)[i]).buf,
            ),
{
    let nb = f.buffers.len() as u64;
    let mut k: usize = 0;
    while k < v.write_units.len()
        invariant
            k <= v.write_units@.len(),
            nb == f.buffers@.len(),
            forall|k2: int, i: int|
                0 <= k2 < k && 0 <= i < places_den(rs@).len() ==> bufs_apart(
                    *f,
                    (#[trigger] v.write_units@[k2]).buffer,
                    (#[trigger] places_den(rs@)[i]).buf,
                ),
        decreases v.write_units@.len() - k,
    {
        count(steps, rs.len() as u64);
        let b = v.write_units[k].buffer;
        let mut i: usize = 0;
        while i < rs.len()
            invariant
                i <= rs@.len(),
                nb == f.buffers@.len(),
                forall|i2: int|
                    0 <= i2 < i ==> bufs_apart(*f, b, (#[trigger] places_den(rs@)[i2]).buf),
            decreases rs@.len() - i,
        {
            proof {
                lemma_place_at(rs@, i as int);
                reveal(bufs_apart);
            }
            let r = rs[i].buffer();
            if b.0 >= nb || r.0 >= nb || !check_tiles_apart(f, b.0, r.0) {
                return false;
            }
            i += 1;
        }
        proof {
            reveal(places_den);
        }
        k += 1;
    }
    true
}

/// **`event_spares_places`, soundly**; `stay` as above.
pub fn check_event_spares_places(
    f: &FrameData,
    e: &EventData,
    stay: bool,
    pre: &Vec<&AssertData>,
    rs: &Vec<ReadRef<'_>>,
    answers: &SharedAnswers,
    steps: &mut u64,
) -> (r: bool)
    requires
        stay ==> writes_stay(*f, *e),
    ensures
        r ==> event_spares_places(*f, *e, listed(pre@), places_den(rs@)),
{
    let ghost ps = places_den(rs@);
    let mut j: usize = 0;
    while j < e.writes.len()
        invariant
            j <= e.writes@.len(),
            stay ==> writes_stay(*f, *e),
            ps == places_den(rs@),
            forall|j2: int, k: int, i: int|
                0 <= j2 < j && 0 <= k < e.writes@[j2].write_units@.len() && 0 <= i < ps.len()
                    ==> place_spared(
                    *f,
                    #[trigger] unit_of(*e, j2, k),
                    listed(pre@),
                    #[trigger] ps[i],
                ),
        decreases e.writes@.len() - j,
    {
        let v = &e.writes[j];
        let stays = stay || check_view_fits_given_facts(f, v, &e.int_pre, steps);
        proof {
            reveal(writes_stay);
        }
        let mut k: usize = 0;
        while k < v.write_units.len()
            invariant
                j < e.writes@.len(),
                *v == e.writes@[j as int],
                stays ==> view_fits_pre(*f, *v, e.int_pre@),
                k <= v.write_units@.len(),
                ps == places_den(rs@),
                forall|k2: int, i: int|
                    0 <= k2 < k && 0 <= i < ps.len() ==> place_spared(
                        *f,
                        #[trigger] unit_of(*e, j as int, k2),
                        listed(pre@),
                        #[trigger] ps[i],
                    ),
            decreases v.write_units@.len() - k,
        {
            if !check_unit_spares(f, e, (j, k, stays), pre, rs, answers, steps) {
                return false;
            }
            k += 1;
        }
        j += 1;
    }
    proof {
        reveal(event_spares_places);
    }
    true
}

/// **`event_spares_always`, soundly**: `rs` are the places of `a` that hang on no memory
/// (`reads_of_value`, `reads_of_fact`).
pub fn check_event_spares_always(
    f: &FrameData,
    e: &EventData,
    a: Ghost<MemAssert>,
    rs: &Vec<ReadRef<'_>>,
    answers: &SharedAnswers,
    steps: &mut u64,
) -> (r: bool)
    requires
        fixed(places_den(rs@)) && reads_all(*f, places_den(rs@), a@, Seq::empty()),
    ensures
        r ==> event_spares_always(*f, *e, a@),
{
    proof {
        reveal(event_spares_always);
    }
    if check_event_on_other_tiles(f, e, false, rs, steps) {
        proof {
            lemma_on_other_tiles(*f, *e, e.int_pre@, places_den(rs@));
        }
        return true;
    }
    check_event_spares_places(f, e, false, &refs_of(&e.int_pre), rs, answers, steps)
}

} // verus!
