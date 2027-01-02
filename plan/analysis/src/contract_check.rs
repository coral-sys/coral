//! One contract of a plan, checked against its frame (`check_contract`, run across every unit by
//! `accesses_in_frame::check_accesses_in_frame`). What a pass gives is
//! `contract_safe`: for every argument the plan's frame admits and every memory where an event's
//! integer facts hold, each view of the event is defined and stays inside **the buffers it names**
//! (not only inside the plan's buffers). A buffer the unit writes shares no storage with another
//! buffer of the unit (`storage`).
//!
//! It says nothing about the order of launches, conflicts between them, or values; a plan needs
//! `verify_plan` for those. The integer facts are assumptions here: who runs the kernel must check
//! them on the real tables.
//!
//! A contract that would pass because its assumptions never hold is refused: no event, a parameter
//! with an empty range, or an integer fact that is a `Stores` fact.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use crate::defined::check_linear_known;
use crate::evaluates::*;
use coral_plan_ir::ids::*;
use crate::inside::*;
use crate::paged::*;
use coral_plan_ir::place::*;
use crate::ranges::*;
use coral_plan_ir::refusal::*;
use crate::room::*;
use crate::storage::*;
use crate::view_own::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What a pass gives
/// Every view is defined and stays in the buffers it names.
#[verifier::opaque]
pub open spec fn views_safe(m: Mem, args: Args, f: ArgFrame, vs: Seq<View>) -> bool {
    forall|k: int|
        0 <= k < vs.len() ==> view_own(m, args, f, #[trigger] vs[k]) && view_defined(m, args, vs[k])
}

/// The event's reads and writes are safe.
// verus-lint: allow(no-new-open-spec): the conjunction of its two opaque halves
pub open spec fn event_safe(m: Mem, args: Args, f: ArgFrame, e: AtomicEvent) -> bool {
    views_safe(m, args, f, e.reads) && views_safe(m, args, f, e.writes)
}

/// No integer fact of the event is a `Stores` fact, which `ints_hold` never satisfies.
#[verifier::opaque]
pub open spec fn facts_are_integer(e: AtomicEvent) -> bool {
    &&& forall|i: int| 0 <= i < e.int_pre.len() ==> !(#[trigger] e.int_pre[i] is Stores)
    &&& forall|i: int| 0 <= i < e.int_post.len() ==> !(#[trigger] e.int_post[i] is Stores)
}

/// Every parameter of the frame has a value in its range.
#[verifier::opaque]
pub open spec fn ranges_nonempty(f: ArgFrame) -> bool {
    forall|p: ParamId| #[trigger] f.params.contains_key(p) ==> f.params[p].lo <= f.params[p].hi
}

/// **The contract of unit `u` of plan `q`, alone** (module doc).
#[verifier::opaque]
pub open spec fn contract_safe(d: Deployment, q: nat, u: nat) -> bool {
    let k = contract_of(d, q, u as int);
    let f = d.plans[q as int].frame;
    &&& q < d.plans.len() && u < d.plans[q as int].units.len()
    &&& d.contracts.contains_key(plan_unit(d, q, u as int).contract)
    &&& ranges_nonempty(f)
    &&& k.events.len() > 0
    &&& storage_apart(f, k)
    &&& forall|j: int| 0 <= j < k.events.len() ==> facts_are_integer(#[trigger] k.events[j])
    &&& forall|j: int, args: Args, m: Mem|
        #![trigger event_safe(m, args, f, k.events[j])]
        0 <= j < k.events.len() && args_ok(d, q, args) && ints_hold(k.events[j].int_pre, m, args)
            ==> event_safe(m, args, f, k.events[j])
}

// ---------------------------------------------------------------- What the check decides
/// View `v` passes under the facts `pre`.
// verus-lint: allow(no-new-open-spec): the conjunction of its two checks, each opaque
pub open spec fn view_passes(f: FrameData, v: ViewData, pre: Seq<AssertData>) -> bool {
    view_fits_pre(f, v, pre) && view_evaluates(f, v, pre)
}

/// Every view of `vs` passes.
#[verifier::opaque]
pub open spec fn views_pass(f: FrameData, vs: Seq<ViewData>, pre: Seq<AssertData>) -> bool {
    forall|k: int| 0 <= k < vs.len() ==> view_passes(f, #[trigger] vs[k], pre)
}

/// Event `e` passes: integer facts only, and its views pass.
#[verifier::opaque]
pub open spec fn event_passes(f: FrameData, e: EventData) -> bool {
    &&& forall|i: int| 0 <= i < e.int_pre@.len() ==> !(#[trigger] e.int_pre@[i] is Stores)
    &&& forall|i: int| 0 <= i < e.int_post@.len() ==> !(#[trigger] e.int_post@[i] is Stores)
    &&& views_pass(f, e.reads@, e.int_pre@)
    &&& views_pass(f, e.writes@, e.int_pre@)
}

// ---------------------------------------------------------------- Soundness
/// Views that pass are safe wherever the facts hold.
proof fn lemma_views_safe(
    d: Deployment,
    q: nat,
    args: Args,
    m: Mem,
    f: FrameData,
    vs: Seq<ViewData>,
    pre: Seq<AssertData>,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        ints_hold(asserts_den(pre), m, args),
        views_pass(f, vs, pre),
    ensures
        views_safe(m, args, f.den(), views_den(vs)),
{
    lemma_frame_known(d, q, args, f);
    reveal(view_fits);
    reveal(view_fits_pre);
    reveal(view_own);
    reveal(views_pass);
    reveal(views_safe);
    assert forall|k: int| 0 <= k < views_den(vs).len() implies view_own(
        m,
        args,
        f.den(),
        #[trigger] views_den(vs)[k],
    ) && view_defined(m, args, views_den(vs)[k]) by {
        assert(view_passes(f, vs[k], pre));
        lemma_view_own(d, q, args, m, f, vs[k], pre);
        lemma_view_evaluates(m, args, f, vs[k], pre);
    }
}

/// An event that passes is safe.
proof fn lemma_event_safe(d: Deployment, q: nat, args: Args, m: Mem, f: FrameData, e: EventData)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        ints_hold(e.den().int_pre, m, args),
        event_passes(f, e),
    ensures
        event_safe(m, args, f.den(), e.den()),
{
    reveal(event_passes);
    assert(e.den().int_pre == asserts_den(e.int_pre@) && e.den().reads == views_den(e.reads@)
        && e.den().writes == views_den(e.writes@)) by {
        reveal(EventData::den);
    }
    lemma_views_safe(d, q, args, m, f, e.reads@, e.int_pre@);
    lemma_views_safe(d, q, args, m, f, e.writes@, e.int_pre@);
}

/// The integer facts of an event that passes are integer facts in the core.
proof fn lemma_facts_are_integer(f: FrameData, e: EventData)
    requires
        event_passes(f, e),
    ensures
        facts_are_integer(e.den()),
{
    reveal(event_passes);
    reveal(facts_are_integer);
    reveal(EventData::den);
    reveal(AssertData::den);
    assert forall|i: int| 0 <= i < e.den().int_pre.len() implies !(
    #[trigger] e.den().int_pre[i] is Stores) by {
        assert(e.den().int_pre[i] == e.int_pre@[i].den());
    }
    assert forall|i: int| 0 <= i < e.den().int_post.len() implies !(
    #[trigger] e.den().int_post[i] is Stores) by {
        assert(e.den().int_post[i] == e.int_post@[i].den());
    }
}

/// **What the check decides gives `contract_safe`.**
proof fn lemma_contract_safe(d: DeploymentData, q: nat, u: nat)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
        ({
            let p = d.plans@[q as int];
            let k = d.contracts@[p.units@[u as int].contract.0 as int];
            &&& forall|i: int|
                0 <= i < p.frame.params@.len() ==> (#[trigger] p.frame.params@[i]).0
                    <= p.frame.params@[i].1
            &&& k.events@.len() > 0
            &&& storage_apart(p.frame.den(), k.den())
            &&& forall|j: int|
                0 <= j < k.events@.len() ==> event_passes(p.frame, #[trigger] k.events@[j])
        }),
    ensures
        contract_safe(d.den(), q, u),
{
    reveal(contract_safe);
    reveal(event_passes);
    reveal(facts_are_integer);
    reveal(ranges_nonempty);
    reveal(storage_apart);
    let p = d.plans@[q as int];
    let k = d.contracts@[p.units@[u as int].contract.0 as int];
    let (dd, f) = (d.den(), p.frame);
    assert(dd.plans[q as int] == p.den());
    assert(p.den().frame == f.den() && p.den().units.len() == p.units@.len()
        && p.den().units[u as int] == p.units@[u as int].den()) by {
        reveal(PlanData::den);
    }
    assert(contract_of(dd, q, u as int) == k.den());
    assert(k.den().events.len() == k.events@.len() && forall|j: int|
        0 <= j < k.events@.len() ==> #[trigger] k.den().events[j] == k.events@[j].den()) by {
        reveal(ContractData::den);
    }
    assert(ranges_nonempty(f.den())) by {
        reveal(FrameData::den);
        assert forall|x: ParamId| #[trigger]
            f.den().params.contains_key(x) implies f.den().params[x].lo <= f.den().params[x].hi by {
            assert(f.params@[x.0 as int].0 <= f.params@[x.0 as int].1);
        }
    }
    assert forall|j: int| 0 <= j < k.den().events.len() implies facts_are_integer(
        #[trigger] k.den().events[j],
    ) by {
        assert(event_passes(f, k.events@[j]));
        lemma_facts_are_integer(f, k.events@[j]);
    }
    assert forall|j: int, args: Args, m: Mem|
        #![trigger event_safe(m, args, f.den(), k.den().events[j])]
        0 <= j < k.den().events.len() && args_ok(dd, q, args) && ints_hold(
            k.den().events[j].int_pre,
            m,
            args,
        ) implies event_safe(m, args, f.den(), k.den().events[j]) by {
        assert(event_passes(f, k.events@[j]));
        lemma_event_safe(dd, q, args, m, f, k.events@[j]);
    }
}

// ---------------------------------------------------------------- The check
/// Why one contract is refused.
pub const NO_PLAN: &'static str = "the deployment has no such plan";

/// See `NO_PLAN`.
pub const NO_UNIT: &'static str = "the plan has no such unit";

/// See `NO_PLAN`.
pub const NO_CONTRACT: &'static str = "the unit names a contract the deployment does not list";

/// `values`: the parameter and its range.
pub const EMPTY_RANGE: &'static str = "a parameter's range is empty";

/// See `NO_PLAN`.
pub const NO_EVENT: &'static str = "the contract has no event";

/// `values`: the event and the fact.
pub const STORES_FACT: &'static str = "an integer fact of an event is a stores fact";

/// `values`: the event, 0 for a read and 1 for a write, the view.
pub const LEAVES_BUFFER: &'static str = "an access may leave the buffer it names";

/// `values` as for `LEAVES_BUFFER`.
pub const UNWRITTEN_WORD: &'static str =
    "a view may load an index word that no integer fact says is written";

/// `values` as for `LEAVES_BUFFER`.
pub const UNDEFINED: &'static str = "a view names an unknown coordinate, parameter or buffer";

/// `values`: the written buffer and the other one.
pub const SHARED_STORAGE: &'static str =
    "a buffer the unit writes shares storage with another buffer of the unit";

fn refuse(cause: &'static str, site: Site, values: Vec<i64>) -> (r: Refusal) {
    Refusal::Failed { rule: Rule::Contract, cause, site, values }
}

/// Why a view that stays in its buffers does not evaluate: a term names something unknown, or else
/// a word may be unwritten. For the message only; no proof reads it.
fn undefined_cause(f: &FrameData, v: &ViewData) -> (c: &'static str) {
    let np = f.params.len() as u64;
    let mut known = check_linear_known(&v.lane, v.rank, np);
    let mut g: usize = 0;
    while g < v.guards.len()
        decreases v.guards@.len() - g,
    {
        known = known && check_linear_known(&v.guards[g].linear, v.rank, np);
        g += 1;
    }
    if known {
        UNWRITTEN_WORD
    } else {
        UNDEFINED
    }
}

/// The first cell of `cs` that does not fit: its buffer. For the message only; no proof reads it.
fn blame(f: &FrameData, cs: &Vec<CellData>, v: &ViewData, pre: &Vec<AssertData>) -> (b: Option<
    BufferIx,
>) {
    let mut steps: u64 = 0;
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
        decreases cs@.len() - k,
    {
        proof {
            reveal(views_pass);
        }
        let c = &cs[k];
        let ok = if c.offset.words.is_empty() {
            check_range_in_buffer(
                f,
                c.buffer.0,
                &c.offset.linear,
                &v.bounds,
                1,
                c.width,
                &mut steps,
            )
        } else {
            check_paged_cell_fits(f, c, &v.bounds, v, pre, &mut steps)
        };
        if !ok {
            return Some(c.buffer);
        }
        k += 1;
    }
    None
}

/// Where a list of views sits in its contract.
struct ViewList {
    at: Site,
    event: usize,
    kind: i64,
}

fn check_views(
    f: &FrameData,
    vs: &Vec<ViewData>,
    pre: &Vec<AssertData>,
    l: &ViewList,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> views_pass(*f, vs@, pre@),
{
    proof {
        reveal(views_pass);
    }
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            forall|i: int| 0 <= i < k ==> view_passes(*f, #[trigger] vs@[i], pre@),
        decreases vs@.len() - k,
    {
        proof {
            reveal(views_pass);
        }
        *steps = steps.saturating_add(1);
        let v = &vs[k];
        if !check_view_fits_given_facts(f, v, pre, steps) {
            let b = match blame(f, &v.cells, v, pre) {
                Some(b) => Some(b),
                None => blame(f, &v.write_units, v, pre),
            };
            return Err(
                refuse(
                    LEAVES_BUFFER,
                    Site { buffer: b, ..l.at },
                    vec![l.event as i64, l.kind, k as i64],
                ),
            );
        }
        if !check_view_evaluates(f, v, pre, steps) {
            return Err(refuse(undefined_cause(f, v), l.at, vec![l.event as i64, l.kind, k as i64]));
        }
        k += 1;
    }
    Ok(())
}

/// No fact of `fs` is a `Stores` fact.
fn check_facts(fs: &Vec<AssertData>, at: Site, j: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> forall|i: int| 0 <= i < fs@.len() ==> !(#[trigger] fs@[i] is Stores),
{
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            i <= fs@.len(),
            forall|x: int| 0 <= x < i ==> !(#[trigger] fs@[x] is Stores),
        decreases fs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::Stores { .. } = &fs[i] {
            return Err(refuse(STORES_FACT, at, vec![j as i64, i as i64]));
        }
        i += 1;
    }
    Ok(())
}

fn check_event(f: &FrameData, e: &EventData, at: Site, j: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> event_passes(*f, *e),
{
    proof {
        reveal(event_passes);
    }
    check_facts(&e.int_pre, at, j, steps)?;
    check_facts(&e.int_post, at, j, steps)?;
    check_views(f, &e.reads, &e.int_pre, &ViewList { at, event: j, kind: 0 }, steps)?;
    check_views(f, &e.writes, &e.int_pre, &ViewList { at, event: j, kind: 1 }, steps)?;
    Ok(())
}

fn check_ranges(f: &FrameData, at: Site, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < f.params@.len() ==> (#[trigger] f.params@[i]).0 <= f.params@[i].1,
{
    let mut i: usize = 0;
    while i < f.params.len()
        invariant
            i <= f.params@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] f.params@[x]).0 <= f.params@[x].1,
        decreases f.params@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let (lo, hi) = f.params[i];
        if lo > hi {
            return Err(refuse(EMPTY_RANGE, at, vec![i as i64, lo, hi]));
        }
        i += 1;
    }
    Ok(())
}

/// **The check of one contract**: `contract_safe`, soundly. Its cost grows with this contract, the
/// plan's parameters and the buffers it names, not with the plan's units.
pub fn check_contract(d: &DeploymentData, plan: PlanIx, unit: UnitIx, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    ensures
        r is Ok ==> contract_safe(d.den(), plan.0 as nat, unit.0 as nat),
{
    let at = Site { plan: Some(plan.0), unit: Some(unit), ..Site::none() };
    if plan.0 >= d.plans.len() as u64 {
        return Err(refuse(NO_PLAN, at, Vec::new()));
    }
    let p = &d.plans[plan.0 as usize];
    if unit.0 >= p.units.len() as u64 {
        return Err(refuse(NO_UNIT, at, Vec::new()));
    }
    let c = p.units[unit.0 as usize].contract;
    let at = Site { contract: Some(c), ..at };
    if c.0 >= d.contracts.len() as u64 {
        return Err(refuse(NO_CONTRACT, at, Vec::new()));
    }
    let k = &d.contracts[c.0 as usize];
    check_ranges(&p.frame, at, steps)?;
    if k.events.is_empty() {
        return Err(refuse(NO_EVENT, at, Vec::new()));
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int| 0 <= x < j ==> event_passes(p.frame, #[trigger] k.events@[x]),
        decreases k.events@.len() - j,
    {
        check_event(&p.frame, &k.events[j], at, j, steps)?;
        j += 1;
    }
    if let Err((x, y)) = check_storage(&p.frame, k, steps) {
        return Err(
            refuse(
                SHARED_STORAGE,
                Site { buffer: Some(BufferIx(x)), ..at },
                vec![x as i64, y as i64],
            ),
        );
    }
    proof {
        lemma_contract_safe(*d, plan.0 as nat, unit.0 as nat);
    }
    Ok(())
}

} // verus!
