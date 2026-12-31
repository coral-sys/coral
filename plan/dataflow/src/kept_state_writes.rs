//! **Every event of a plan stores into the units of a state's store where the plan's tables say, or
//! not at all** (`check_plan_by_unit`: `kept_unit_kind::plan_by_unit` of each listed state).
//!
//! An event that may store into a state's buffer (`cache_writers`) is held against that state view
//! by view: a write view has the form of a write into units, by the GPU's copy of the table `to`,
//! or its cells lie in other tiles than the state's. A kernel that makes a state writes its output
//! in the same event, so both kinds stand side by side. Such an event has to come after the upload
//! of the tables.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus reads a push, not the vec macro"
)]
use coral_plan_analysis::event_tiles::EventTiles;
use crate::cache_writers::{check_writers, faulty_event, AsksWriters, EventAt, Writer};
#[cfg(verus_keep_ghost)]
use crate::cache_writers::{at_plan, each_right, event_off_cache};
use crate::kept_state::StateWords;
#[cfg(verus_keep_ghost)]
use crate::kept_state::writes_by_tables;
use crate::kept_state_check::{check_has_write_guards, to_word_data, unit_view_x};
#[cfg(verus_keep_ghost)]
use crate::kept_state_check::view_fact;
use crate::kept_unit_kind::UnitWrites;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::*;
use crate::kept_cache_writes::PagedCacheLayoutData;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_graph_ir::steps::count;
use coral_plan_ir::place::*;
use coral_plan_analysis::int_pass::*;
use coral_plan_analysis::lists::*;
use coral_plan_analysis::reach_sound::*;
use coral_plan_analysis::tiles::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The word by which the plan's kernels are told where to write, and how the tables say it.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn writes_of_words(t: Option<StateWords>) -> Option<UnitWrites> {
    match t {
        Some(x) => Some(writes_by_tables(x)),
        None => None,
    }
}

/// Event `o` of plan `p` is as `plan_by_unit` asks for the state in units `c`.
#[verifier::opaque]
pub open spec fn event_right(
    d: Deployment,
    p: int,
    o: (int, int),
    c: PagedCacheLayoutData,
    t: Option<StateWords>,
) -> bool {
    let e = contract_of(d, p as nat, o.0).events[o.1];
    event_misses(d, p as nat, e, c.den()) || (writes_of_words(t) matches Some(x) && after_upload(
        x.by,
        o,
    ) && event_by_unit(d, p as nat, e, c.den(), x))
}

// ---------------------------------------------------------------- One view, one event
/// A view whose cells lie in other tiles than the state's stores into no unit.
pub(crate) fn check_view_misses_state(
    d: &DeploymentData,
    p: usize,
    ej: (&EventData, usize),
    c: &PagedCacheLayoutData,
    t: &Tiles,
    steps: &mut u64,
) -> (r: bool)
    requires
        at_plan(*d, p as int) && tiles_ok(d.plans@[p as int].frame, *t),
        ej.1 < ej.0.writes@.len() && event_fits(d.plans@[p as int].frame, *ej.0),
        buffer_wf(d.plans@[p as int].frame, c.layout.pool.0 as int),
    ensures
        r ==> view_misses(d.den(), p as nat, ej.0.den(), ej.1 as int, c.den()),
{
    proof {
        reveal(at_plan);
    }
    let f = &d.plans[p].frame;
    let v = &ej.0.writes[ej.1];
    let mut i: usize = 0;
    while i < v.write_units.len()
        invariant
            i <= v.write_units@.len(),
            forall|k: int|
                0 <= k < i ==> buffer_wf(*f, (#[trigger] v.write_units@[k]).buffer.0 as int),
        decreases v.write_units@.len() - i,
    {
        let b = v.write_units[i].buffer.0;
        if b >= f.buffers.len() as u64 || !buffer_ok(f, b as usize) {
            return false;
        }
        i += 1;
    }
    let (mut ws, mut ts): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    proof {
        reveal(tiles_ok);
        reveal(tiles_below);
    }
    list_cells(f, t, &v.write_units, &mut ws, steps);
    let (b, nb) = (c.layout.pool.0, f.buffers.len());
    assert(b < nb as u64);
    let b = b as usize;
    list_run(f, &t.bases, t.nt, b, &mut ts, steps);
    if !check_tile_lists_apart(&ws, &ts, steps) {
        return false;
    }
    proof {
        let (e, j) = (*ej.0, ej.1 as int);
        lemma_event_den(e);
        assert(write_view_ok(*f, e.int_pre@, ws@, e.writes@[j])) by {
            reveal(event_fits);
        }
        assert forall|at: (Mem, Args), u: int, y: Addr| #[trigger]
            stores_in(d.den(), p as nat, e.den(), c.den(), at, u, y) implies !view_write_bytes(
            at.0,
            at.1,
            e.den().writes[j],
        ).contains(y) by {
            reveal(stores_in);
            lemma_quiet_view(*d, p as int, (e, j), ws@, (ts@, b as int), at.1, at.0);
        }
        reveal(view_misses);
    }
    true
}

/// A view that writes elements of the state's units, by a word of the copy's table `to`. A view
/// into another buffer than the state's writes none, whatever word it goes by, so none is tried: a
/// kernel that leaves nine states of a layer writes each into one of the model's many buffers.
fn check_writes_by_unit(
    v: &ViewData,
    c: &PagedCacheLayoutData,
    t: &StateWords,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> writes_by_unit(v.den(), c.den(), writes_by_tables(*t)),
{
    if v.write_units.len() != 1 || v.write_units[0].buffer.0 != c.layout.pool.0 {
        return false;
    }
    let mut j: u32 = 0;
    while j < t.keeps
        invariant
            j <= t.keeps,
        decreases t.keeps - j,
    {
        count(steps, 1);
        if check_writes_by_word(v, c, t, j) {
            proof {
                reveal(writes_by_unit);
            }
            return true;
        }
        j += 1;
    }
    false
}

/// By word `j` of a batched request.
fn check_writes_by_word(v: &ViewData, c: &PagedCacheLayoutData, t: &StateWords, j: u32) -> (r: bool)
    requires
        j < t.keeps,
    ensures
        r ==> writes_by_word(v.den(), c.den(), writes_by_tables(*t), j as int),
{
    let unit = match to_word_data(t, j) {
        Some(unit) if check_has_write_guards(v, t, j) => unit,
        _ => return false,
    };
    match unit_view_x(v, &v.write_units, &unit, t.live, Ghost(arbitrary())) {
        Some(x) => {
            let r = x.same(c);
            proof {
                reveal(ViewData::den);
                if r {
                    assert(as_fact(v.den(), c.den(), writes_by_tables(*t), j as int) == view_fact(
                        *v,
                        v.write_units@,
                        arbitrary(),
                        x,
                        unit.den(),
                        t.live,
                    ));
                }
            }
            r
        },
        None => false,
    }
}

/// An event with a write into some state's buffer, against one state.
fn check_event_by_unit(
    d: &DeploymentData,
    p: usize,
    e: &EventData,
    c: &PagedCacheLayoutData,
    w: &StateWords,
    t: &Tiles,
    steps: &mut u64,
) -> (r: bool)
    requires
        at_plan(*d, p as int) && tiles_ok(d.plans@[p as int].frame, *t),
        event_fits(d.plans@[p as int].frame, *e) && buffer_wf(
            d.plans@[p as int].frame,
            c.layout.pool.0 as int,
        ),
    ensures
        r ==> event_by_unit(d.den(), p as nat, e.den(), c.den(), writes_by_tables(*w)),
{
    proof {
        lemma_event_den(*e);
    }
    let mut j: usize = 0;
    while j < e.writes.len()
        invariant
            j <= e.writes@.len(),
            e.den().writes.len() == e.writes@.len(),
            forall|i: int|
                0 <= i < e.writes@.len() ==> #[trigger] e.den().writes[i] == e.writes@[i].den(),
            at_plan(*d, p as int) && tiles_ok(d.plans@[p as int].frame, *t),
            event_fits(d.plans@[p as int].frame, *e) && buffer_wf(
                d.plans@[p as int].frame,
                c.layout.pool.0 as int,
            ),
            forall|i: int|
                0 <= i < j ==> writes_by_unit(
                    #[trigger] e.den().writes[i],
                    c.den(),
                    writes_by_tables(*w),
                ) || view_misses(d.den(), p as nat, e.den(), i, c.den()),
        decreases e.writes@.len() - j,
    {
        if !check_writes_by_unit(&e.writes[j], c, w, steps) && !check_view_misses_state(
            d,
            p,
            (e, j),
            c,
            t,
            steps,
        ) {
            return false;
        }
        assert(e.den().writes[j as int] == e.writes@[j as int].den());
        j += 1;
    }
    proof {
        lemma_event_by_unit(d.den(), p as nat, e.den(), c.den(), writes_by_tables(*w));
    }
    true
}

// ---------------------------------------------------------------- One plan
/// The words by which each state goes.
struct ByWords<'a>(&'a Vec<Option<StateWords>>);

impl AsksWriters for ByWords<'_> {
    closed spec fn right(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) -> bool {
        event_right(d, p, o, c, self.0@[i])
    }

    closed spec fn has(&self, c: PagedCacheLayoutData, i: int) -> bool {
        i < self.0@.len()
    }

    proof fn lemma_off(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) {
        reveal(event_off_cache);
        reveal(stores_in);
        reveal(event_misses);
        reveal(event_right);
    }

    /// After the upload of the copy that the state goes by: another GPU's may be sent earlier.
    fn check(&self, d: &DeploymentData, w: &Writer<'_>, t: &Tiles, steps: &mut u64) -> (r: bool) {
        let ((u, j), s) = (
            w.at,
            match &self.0[w.value] {
                Some(s) => s,
                None => return false,
            },
        );
        let (bu, bj) = (s.upload.0 as usize, s.upload.1 as usize);
        proof {
            reveal(Writer::is_there);
            reveal(event_right);
        }
        (bu < u || (bu == u && bj < j)) && check_event_by_unit(
            d,
            w.plan,
            w.event,
            w.cells,
            s,
            t,
            steps,
        )
    }
}

/// **Every event of plan `p` stores into the units of each state of `cs` where the tables that the
/// state goes by say (`ws`, one entry a state), or not at all.** `Err`: the event that does not, or
/// `None` where the plan has not all the buffers.
pub fn check_plan_by_unit(
    d: &DeploymentData,
    p: usize,
    cs: &Vec<PagedCacheLayoutData>,
    ws: &Vec<Option<StateWords>>,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), Option<EventAt>>)
    requires
        den_ok(*d, p as int) && ws@.len() == cs@.len() && lists.are_of(
            d.plans@[p as int],
            d.contracts@,
        ),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < cs@.len() ==> plan_by_unit(
                d.den(),
                p as int,
                (#[trigger] cs@[i]).den(),
                writes_of_words(ws@[i]),
            ),
{
    let k = ByWords(ws);
    if let Err(x) = check_writers(&k, d, p, cs, lists, steps) {
        return Err(faulty_event(x));
    }
    proof {
        assert forall|i: int| 0 <= i < cs@.len() implies plan_by_unit(
            d.den(),
            p as int,
            (#[trigger] cs@[i]).den(),
            writes_of_words(ws@[i]),
        ) by {
            let (dn, c, w) = (d.den(), cs@[i], writes_of_words(ws@[i]));
            assert(each_right(k, dn, p as int, c, i));
            reveal(each_right);
            assert forall|u: int, j: int|
                0 <= u < dn.plans[p as int].units.len() && 0 <= j < contract_of(
                    dn,
                    p as nat,
                    u,
                ).events.len() implies {
                let e = #[trigger] contract_of(dn, p as nat, u).events[j];
                event_misses(dn, p as nat, e, c.den()) || (w matches Some(x) && after_upload(
                    x.by,
                    (u, j),
                ) && event_by_unit(dn, p as nat, e, c.den(), x))
            } by {
                assert(k.right(dn, p as int, (u, j), c, i));
                reveal(event_right);
            }
            reveal(plan_by_unit);
        }
    }
    Ok(())
}

} // verus!
