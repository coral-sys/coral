//! **The tiles that each event of a plan touches, each event listed once** ([`EventTiles`]): for a
//! check that holds many buffers of a plan against all of its events. An event's lists are dear to
//! make, for every fact that it asks is walked for the words that it loads; to look at them is
//! cheap. So a start lists the events of all plans once ([`list_events`]), and every check that
//! asks what an event touches is given those lists.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::int_pass::*;
use crate::lists::*;
use crate::order::Access;
use crate::tiles::*;
#[cfg(verus_keep_ghost)]
use crate::touch::*;
use coral_collections::nested_lists::NestedLists;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The tile lists of the events of a plan's units.
pub struct EventTiles {
    /// The frame's tiles.
    tiles: Tiles,
    /// Of each unit the lists of its contract's events, `None` for an event that cannot be listed:
    /// it names a view, a word or a fact outside its buffer.
    of: NestedLists<Option<Access>>,
}

/// The number of the frame's tiles.
pub closed spec fn tile_count(f: FrameData) -> int {
    first_tile_index(f.allocs@, f.allocs@.len()) as int
}

/// `a` lists what event `e` touches, all of it in bounds.
// verus-lint: allow(no-new-open-spec): three facts of one list by one name, read where a list is used
pub open spec fn listing_of(f: FrameData, a: Access, e: EventData) -> bool {
    &&& event_listed(f, a, e) && event_fits(f, e)
    &&& tiles_below(a.reads@, tile_count(f)) && tiles_below(a.writes@, tile_count(f))
}

/// `of` has the lists of the first `n` events of contract `k`, or `None` for one.
spec fn events_listed(f: FrameData, k: ContractData, of: Seq<Option<Access>>, n: int) -> bool {
    &&& of.len() == n
    &&& forall|j: int|
        0 <= j < n ==> (#[trigger] of[j] matches Some(a) ==> listing_of(f, a, k.events@[j]))
}

/// `t` has the lists of the events of the first `n` units of plan `p`.
spec fn units_listed(p: PlanData, ks: Seq<ContractData>, t: EventTiles, n: int) -> bool {
    &&& tiles_ok(p.frame, t.tiles)
    &&& t.of@.len() == n
    &&& forall|u: int|
        0 <= u < n ==> events_listed(
            p.frame,
            ks[p.units@[u].contract.0 as int],
            #[trigger] t.of@[u],
            ks[p.units@[u].contract.0 as int].events@.len() as int,
        )
}

/// The lists of the events of contract `k`.
fn list_contract(f: &FrameData, t: &Tiles, k: &ContractData, steps: &mut u64) -> (of: Vec<
    Option<Access>,
>)
    requires
        tiles_ok(*f, *t),
    ensures
        events_listed(*f, *k, of@, k.events@.len() as int),
{
    let mut of: Vec<Option<Access>> = Vec::new();
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            tiles_ok(*f, *t),
            j <= k.events@.len(),
            events_listed(*f, *k, of@, j as int),
        decreases k.events@.len() - j,
    {
        let ghost had = of@;
        proof {
            reveal(tiles_ok);
        }
        of.push(event_lists(f, t, &k.events[j], steps));
        assert(forall|i: int| 0 <= i < j ==> #[trigger] of@[i] == had[i]);
        j += 1;
    }
    of
}

impl EventTiles {
    /// They are lists of events of plan `p`.
    pub closed spec fn are_of(self, p: PlanData, ks: Seq<ContractData>) -> bool {
        units_listed(p, ks, self, p.units@.len() as int)
    }

    /// **The lists of every event of plan `p`**, or `None` where its tiles cannot be numbered or a
    /// unit has no contract. An event that cannot be listed has no lists here, and who asks for it
    /// is told so.
    pub fn of_plan(p: &PlanData, ks: &Vec<ContractData>, steps: &mut u64) -> (r: Option<Self>)
        ensures
            r matches Some(t) ==> t.are_of(*p, ks@),
    {
        let (bases, nt) = tile_bases(&p.frame)?;
        let mut t = EventTiles { tiles: Tiles { bases, nt }, of: NestedLists::new() };
        assert(tiles_ok(p.frame, t.tiles)) by {
            reveal(tiles_ok);
        }
        let mut u: usize = 0;
        while u < p.units.len()
            invariant
                u <= p.units@.len(),
                units_listed(*p, ks@, t, u as int),
            decreases p.units@.len() - u,
        {
            let c = p.units[u].contract.0;
            if c >= ks.len() as u64 {
                return None;
            }
            let ghost had = t.of@;
            let of = list_contract(&p.frame, &t.tiles, &ks[c as usize], steps);
            let at = t.of.push_list();
            t.of.put_list(at, of);
            assert(forall|v: int| 0 <= v < u ==> #[trigger] t.of@[v] == had[v]);
            u += 1;
        }
        Some(t)
    }

    /// The first event that has no lists, by its unit and its place there. A hint for a refusal.
    pub fn first_unlisted(&self) -> (r: Option<(usize, usize)>) {
        let mut u: usize = 0;
        while let Some(of) = self.of.list(u)
            decreases self.of@.len() - u,
        {
            let mut j: usize = 0;
            while j < of.len()
                decreases of@.len() - j,
            {
                if of[j].is_none() {
                    return Some((u, j));
                }
                j += 1;
            }
            proof {
                self.of.lemma_list_len_fits();
            }
            u += 1;
        }
        None
    }

    /// The lists of event `j` of unit `u`, if it has any.
    pub fn get(
        &self,
        (u, j): (usize, usize),
        Ghost(p): Ghost<PlanData>,
        Ghost(ks): Ghost<Seq<ContractData>>,
    ) -> (r: Option<&Access>)
        requires
            self.are_of(p, ks),
            u < p.units@.len(),
            j < ks[p.units@[u as int].contract.0 as int].events@.len(),
        ensures
            r matches Some(a) ==> listing_of(
                p.frame,
                *a,
                ks[p.units@[u as int].contract.0 as int].events@[j as int],
            ),
    {
        assert(events_listed(
            p.frame,
            ks[p.units@[u as int].contract.0 as int],
            self.of@[u as int],
            ks[p.units@[u as int].contract.0 as int].events@.len() as int,
        ));
        match self.of.get(u, j) {
            Some(Some(a)) => Some(a),
            Some(None) | None => None,
        }
    }

    /// The numbers of the frame's tiles.
    pub fn tiles(&self, Ghost(p): Ghost<PlanData>, Ghost(ks): Ghost<Seq<ContractData>>) -> (r:
        &Tiles)
        requires
            self.are_of(p, ks),
        ensures
            tiles_ok(p.frame, *r) && r.nt == tile_count(p.frame),
    {
        proof {
            reveal(tiles_ok);
        }
        &self.tiles
    }

    /// **Event `j` of unit `u` writes no tile of `ts`**, by its lists.
    pub fn check_quiet(
        &self,
        (u, j): (usize, usize),
        ts: &Vec<usize>,
        steps: &mut u64,
        Ghost(p): Ghost<PlanData>,
        Ghost(ks): Ghost<Seq<ContractData>>,
    ) -> (r: bool)
        requires
            self.are_of(p, ks),
            u < p.units@.len(),
            j < ks[p.units@[u as int].contract.0 as int].events@.len(),
        ensures
            r ==> event_quiet(p.frame, ks[p.units@[u as int].contract.0 as int], j as int, ts@),
    {
        match self.get((u, j), Ghost(p), Ghost(ks)) {
            Some(acc) => {
                proof {
                    reveal(event_quiet);
                }
                check_tile_lists_apart(&acc.writes, ts, steps)
            },
            None => false,
        }
    }
}

/// Why a plan has no lists at all: a unit without a contract, or a frame whose tiles outnumber a
/// machine word.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_UNLISTED_PLAN: &'static str = "the plan's events cannot be listed";

/// `ts` has the lists of every plan.
#[verifier::opaque]
pub open spec fn plans_listed(d: DeploymentData, ts: Seq<EventTiles>) -> bool {
    &&& ts.len() == d.plans@.len()
    &&& forall|q: int|
        0 <= q < d.plans@.len() ==> (#[trigger] ts[q]).are_of(d.plans@[q], d.contracts@)
}

/// `EventTiles::of_plan`, asked of each plan.
struct PlanEvents<'a> {
    d: &'a DeploymentData,
}

impl PerPartCheck for PlanEvents<'_> {
    type Output = EventTiles;

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        true
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: EventTiles) -> bool {
        yes.are_of(self.d.plans@[p], self.d.contracts@)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<EventTiles, Refusal>) {
        match EventTiles::of_plan(&self.d.plans[p], &self.d.contracts, steps) {
            Some(t) => Ok(t),
            None => {
                let site = Site {
                    plan: Some(p as u64),
                    unit: None,
                    contract: None,
                    buffer: None,
                    port: None,
                    node: None,
                };
                Err(
                    Refusal::Failed {
                        rule: Rule::Conflicts,
                        cause: CAUSE_UNLISTED_PLAN,
                        site,
                        values: Vec::new(),
                    },
                )
            },
        }
    }
}

/// **The lists of all events of all plans**, each event listed once. `hands` ask the plans for
/// theirs.
pub fn list_events<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<Arc<Vec<EventTiles>>, Refusal>)
    ensures
        r matches Ok(ts) ==> plans_listed(*d, ts@),
{
    let question = PlanEvents { d };
    let ghost asked = question;
    let ts = hands.every(question, d.plans.len(), steps)?;
    proof {
        reveal(all_answered);
        reveal(plans_listed);
        assert forall|q: int| 0 <= q < d.plans@.len() implies (#[trigger] ts@[q]).are_of(
            d.plans@[q],
            d.contracts@,
        ) by {
            assert(asked.answered(q, ts@[q]));
        }
    }
    Ok(Arc::new(ts))
}

} // verus!
