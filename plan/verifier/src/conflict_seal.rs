//! The conflict check of one plan, run: fill every event's and every unit's tile lists, then ask
//! that clashes are ordered, between units by the plan's order and inside a unit by direct
//! predecessors. When it answers yes, `conflict_lemmas` gives the core's
//! `unordered_spare_index_words` and `unordered_writes_disjoint` on the plan data
//! (`conflicts_ordered` carries them to the deployment).
//!
//! Cost: one pass over the units; each event is listed once and its tiles renumbered inside its
//! kernel (`renum`), then one pass of the ordering check (`order`). A view whose offset loads a
//! page number is accepted with its event's range facts on that page word (`paged`); its access
//! lists the whole pool buffer.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::conflict_lemmas::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::{listing_of, tile_count};
use coral_plan_analysis::events::*;
use coral_plan_analysis::hb::check_waits_earlier;
use coral_plan_analysis::lists::*;
use coral_plan_analysis::order::*;
use coral_plan_analysis::renum::*;
use coral_graph_ir::steps::add_steps;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The plan has lists that name everything and pass the ordering checks, and its waits and
/// predecessors point back.
#[verifier::opaque]
pub open spec fn conflicts_pass(p: PlanData, cs: Seq<ContractData>) -> bool {
    &&& waits_back(p.units@)
    &&& exists|k: CheckedLists| k.p == p && k.cs == cs && lists_ok(k) && #[trigger] lists_pass(k)
}

/// Why the conflict check refused a plan, and the unit it was at (if any).
pub struct ConflictRefusal {
    /// A fixed phrase naming the cause.
    pub cause: &'static str,
    /// The unit, when the cause is one unit's; for two unordered units, the later one.
    pub unit: Option<u64>,
    /// For two unordered units: both units and the tile they share.
    pub clash: Option<Clash>,
}

fn refuse(cause: &'static str, unit: Option<u64>) -> (r: Result<(), ConflictRefusal>)
    ensures
        r is Err,
{
    Err(ConflictRefusal { cause, unit, clash: None })
}

/// The cause of two units the plan leaves unordered that touch one tile, one of them writing it.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNORDERED_UNITS: &'static str =
    "two units the plan leaves unordered touch one tile, one of them writing it";

/// One unit's outcome: its events' lists (ghost) and its own list, or the refusal.
pub type UnitLists = Result<(Ghost<Seq<Access>>, Access), &'static str>;

/// One unit: its events' lists, checked against each other, and the unit's own list.
fn check_unit_access_lists(
    p: &PlanData,
    cs: &Vec<ContractData>,
    lists: &EventTiles,
    u: usize,
    nos: &mut LocalTileNumbers,
    steps: &mut u64,
) -> (r: UnitLists)
    requires
        lists.are_of(*p, cs@),
        u < p.units@.len(),
        fresh_for(*old(nos), tile_count(p.frame), u + 1),
        u + 1 < usize::MAX,
    ensures
        fresh_for(*final(nos), tile_count(p.frame), u + 2),
        r matches Ok(x) ==> {
            &&& unit_lists_ok(*p, cs@, x.0@, x.1, u as int)
            &&& events_ordered(unit_contract(*p, cs@, u as int).events@, x.0@)
            &&& tiles_below(x.1.reads@, tile_count(p.frame)) && tiles_below(
                x.1.writes@,
                tile_count(p.frame),
            )
        },
{
    proof {
        reveal(fresh_for);
        reveal(tiles_below);
        reveal(grows);
        reveal(within_list);
        reveal(unit_lists_ok);
        assert forall|k: int| 0 <= k < tile_count(p.frame) implies #[trigger] nos.stamp@[k] < u
            + 2 by {
            assert(nos.stamp@[k] < u + 1);
        }
    }
    let ci = p.units[u].contract.0;
    if ci >= cs.len() as u64 {
        return Err(coral_plan_ir::bounds::CAUSE_NO_CONTRACT);
    }
    let es = &cs[ci as usize].events;
    let mut ev: Vec<Access> = Vec::new();
    let mut rs: Vec<usize> = Vec::new();
    let mut ws: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < es.len()
        invariant
            j <= es@.len(),
            lists.are_of(*p, cs@),
            u < p.units@.len(),
            ci == p.units@[u as int].contract.0 && *es == cs@[ci as int].events,
            fresh_for(*nos, tile_count(p.frame), u + 1),
            fresh_for(*nos, tile_count(p.frame), u + 2),
            ev@.len() == j,
            tiles_below(rs@, tile_count(p.frame)),
            tiles_below(ws@, tile_count(p.frame)),
            forall|k: int| 0 <= k < j ==> event_fits(p.frame, #[trigger] es@[k]),
            forall|k: int| 0 <= k < j ==> event_listed(p.frame, #[trigger] ev@[k], es@[k]),
            forall|k: int|
                0 <= k < j ==> tiles_below((#[trigger] ev@[k]).reads@, tile_count(p.frame))
                    && tiles_below(ev@[k].writes@, tile_count(p.frame)),
            forall|k: int|
                0 <= k < j ==> grows((#[trigger] ev@[k]).reads@, rs@) && grows(ev@[k].writes@, ws@),
        decreases es@.len() - j,
    {
        proof {
            reveal(grows);
        }
        let a = match lists.get((u, j), Ghost(*p), Ghost(cs@)) {
            Some(a) => a,
            None => return Err("an event names a view, word or fact outside its buffer"),
        };
        let ghost (r0, w0) = (rs@, ws@);
        append_list(&mut rs, &a.reads, steps, Ghost(tile_count(p.frame)));
        append_list(&mut ws, &a.writes, steps, Ghost(tile_count(p.frame)));
        proof {
            reveal(grows);
            assert forall|k: int| 0 <= k < j implies grows((#[trigger] ev@[k]).reads@, rs@)
                && grows(ev@[k].writes@, ws@) by {
                assert(grows(ev@[k].reads@, r0) && grows(ev@[k].writes@, w0));
            }
        }
        let (mut reads, mut writes): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        proof {
            reveal(tiles_below);
        }
        append_list(&mut reads, &a.reads, steps, Ghost(tile_count(p.frame)));
        append_list(&mut writes, &a.writes, steps, Ghost(tile_count(p.frame)));
        assert(reads@ =~= a.reads@ && writes@ =~= a.writes@);
        ev.push(Access { reads, writes });
        j += 1;
    }
    proof {
        reveal(fresh_for);
        reveal(tiles_below);
        assert forall|v: int, i: int|
            0 <= v < ev@.len() && 0 <= i < ev@[v].reads@.len() implies #[trigger] ev@[v].reads@[i]
            < nos.stamp@.len() by {
            assert(tiles_below(ev@[v].reads@, tile_count(p.frame)));
        }
        assert forall|v: int, i: int|
            0 <= v < ev@.len() && 0 <= i < ev@[v].writes@.len() implies #[trigger] ev@[v].writes@[i]
            < nos.stamp@.len() by {
            assert(tiles_below(ev@[v].writes@, tile_count(p.frame)));
        }
    }
    match check_events(es, &ev, nos, u + 1, steps) {
        Some(true) => {},
        Some(false) => return Err(
            "two events of one kernel touch one tile, one of them writing it, and neither lists the other",
        ),
        // verus-lint: allow(refusal-causes-asserted): renumbering stops only at usize::MAX numbers, more than a kernel's tiles
        None => return Err("a kernel's tiles do not fit the renumbering arrays"),
    }
    let un = Access { reads: rs, writes: ws };
    proof {
        reveal(grows);
        reveal(within_list);
        reveal(unit_lists_ok);
        assert forall|k: int| 0 <= k < es@.len() implies within_list(#[trigger] ev@[k], un) by {
            assert(grows(ev@[k].reads@, rs@) && grows(ev@[k].writes@, ws@));
        }
        assert(unit_lists_ok(*p, cs@, ev@, un, u as int));
    }
    Ok((Ghost(ev@), un))
}

/// Every unit's stream number is below the plan's; the result is one more than the largest stream a
/// unit is on (the table width the ordering check needs), or `None` when a stream is out of range.
pub(crate) fn count_streams(us: &Vec<UnitData>, streams: u64, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r matches Some(ns) ==> forall|u: nat|
            u < us@.len() ==> #[trigger] stream(us@, u) < streams && stream(us@, u) < ns,
{
    let mut ns: usize = 1;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            u <= us@.len(),
            1 <= ns,
            forall|v: nat| v < u ==> #[trigger] stream(us@, v) < streams && stream(us@, v) < ns,
        decreases us@.len() - u,
    {
        *steps = add_steps(*steps, 1);
        let s = us[u].stream.0;
        if s >= streams || s >= usize::MAX as u64 {
            return None;
        }
        if s as usize >= ns {
            ns = s as usize + 1;
        }
        u += 1;
    }
    Some(ns)
}

/// **The conflict check of one plan**, sound: success gives `conflicts_pass`; a refusal names its
/// cause and unit. `lists` say what each event touches.
pub fn check_plan_conflicts(
    p: &PlanData,
    cs: &Vec<ContractData>,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), ConflictRefusal>)
    requires
        lists.are_of(*p, cs@),
    ensures
        r is Ok ==> conflicts_pass(*p, cs@),
{
    // The ordering check's tables are one column a stream a unit is on, so their width follows the
    // plan.
    let ns = match count_streams(&p.units, p.streams, steps) {
        Some(ns) => ns,
        None => return refuse("a unit's stream is not below the plan's stream count", None),
    };
    if !check_waits_earlier(&p.units, steps) {
        return refuse("a unit waits for a later unit", None);
    }
    let t = lists.tiles(Ghost(*p), Ghost(cs@));
    *steps = add_steps(*steps, add_steps(t.nt as u64, p.frame.allocs.len() as u64));
    // The numbering arrays (`new_local_tile_numbers`) are filled once for the plan.
    *steps = add_steps(*steps, t.nt as u64);
    let mut nos = new_local_tile_numbers(t.nt);
    let ghost mut ev: spec_fn(int) -> Seq<Access> = |w: int| Seq::<Access>::empty();
    let mut un: Vec<Access> = Vec::new();
    let n = p.units.len();
    if n >= usize::MAX - 2 {
        // verus-lint: allow(refusal-causes-asserted): a plan in memory cannot hold usize::MAX - 2 units
        return refuse("the plan has too many units to number", None);
    }
    let mut u: usize = 0;
    while u < n
        invariant
            n == p.units@.len(),
            n < usize::MAX - 2,
            u <= n,
            lists.are_of(*p, cs@) && t.nt == tile_count(p.frame),
            fresh_for(nos, t.nt as int, u + 1),
            un@.len() == u,
            forall|k: int| 0 <= k < u ==> #[trigger] unit_lists_ok(*p, cs@, ev(k), un@[k], k),
            forall|k: int|
                0 <= k < u ==> events_ordered(unit_contract(*p, cs@, k).events@, #[trigger] ev(k)),
            forall|k: int|
                0 <= k < u ==> tiles_below((#[trigger] un@[k]).reads@, t.nt as int) && tiles_below(
                    un@[k].writes@,
                    t.nt as int,
                ),
        decreases n - u,
    {
        *steps = add_steps(*steps, 1);
        let (e, a) = match check_unit_access_lists(p, cs, lists, u, &mut nos, steps) {
            Ok(x) => x,
            Err(cause) => return refuse(cause, Some(u as u64)),
        };
        let ghost old_ev = ev;
        proof {
            ev =
            |w: int|
                if w == u as int {
                    e@
                } else {
                    old_ev(w)
                };
        }
        un.push(a);
        u += 1;
    }
    proof {
        reveal(tiles_below);
        assert forall|v: int, i: int|
            0 <= v < un@.len() && 0 <= i < un@[v].reads@.len() implies #[trigger] un@[v].reads@[i]
            < t.nt by {
            assert(tiles_below(un@[v].reads@, t.nt as int));
        }
        assert forall|v: int, i: int|
            0 <= v < un@.len() && 0 <= i < un@[v].writes@.len() implies #[trigger] un@[v].writes@[i]
            < t.nt by {
            assert(tiles_below(un@[v].writes@, t.nt as int));
        }
    }
    let (ok, s, clash) = check_order_steps(&p.units, &un, ns, t.nt);
    *steps = add_steps(*steps, s);
    if !ok {
        #[allow(clippy::manual_map, reason = "Verus reads the explicit match")]
        let unit = match clash {
            Some(k) => Some(k.later as u64),
            None => None,
        };
        return Err(ConflictRefusal { cause: UNORDERED_UNITS, unit, clash });
    }
    proof {
        let k = CheckedLists { p: *p, cs: cs@, ev, un: un@ };
        reveal(lists_ok);
        reveal(lists_pass);
        assert(lists_ok(k));
        assert(lists_pass(k));
        reveal(conflicts_pass);
        assert(conflicts_pass(*p, cs@));
    }
    Ok(())
}

} // verus!
