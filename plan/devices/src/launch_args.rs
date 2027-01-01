//! What a launch passes and what its event touches match:
//!
//! - every pointer a launch passes points into a buffer that its own event accesses (it loads from
//!   it, stores into it or loads an index word of it by a view, or an integer fact loads a word of
//!   it), on the launch's own device or its peer. So what a launch may read stands where the check
//!   of conflicts looks for it, scratch of another event of the contract too;
//! - every buffer an event reads or writes is passed, as a pointer, to a launch on that buffer's
//!   device, or to one whose peer it is. So each GPU of a collective gets its own pointers. An
//!   event with a launch on a host is exempt: that is our own code, which receives no vendor
//!   argument list;
//! - no grid, block, scalar or offset term of a launch loads a memory word. The host computes these
//!   terms when it submits, while the work that writes the memory may still be running;
//! - a copy from or to a host is the only launch of its event.
//!
//! With the rule on communicators (`launch_comm`) these are the core's rules for an event's
//! launches, `event_launches_ok`. An event also has at least one launch. Beside them, every
//! pointer's offset lies between 0 and its buffer's size, for every argument the frame admits. (The
//! end itself is allowed, so a pointer into an empty buffer passes; what the kernel touches there
//! is the views' business.)
//!
//! Which argument means what to the kernel is not checked: two pointers of one launch could still
//! be swapped.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_analysis::contract_check::NO_CONTRACT;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use crate::devices::from_near;
use crate::launch_comm::*;
use coral_plan_ir::refusal::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statement
/// Argument `a` is a pointer that stays inside its buffer, a number, or an unused slot.
// verus-lint: allow(no-new-open-spec): one case per form of argument, over the opaque `fits`
pub open spec fn arg_inside(f: FrameData, a: ArgData) -> bool {
    match a {
        ArgData::Ptr { buffer, offset } => offset.words@.len() == 0 && fits(
            f,
            buffer.0 as int,
            offset.linear.den(),
            Seq::empty(),
            1,
            0,
        ),
        ArgData::Scalar { .. } | ArgData::Null => true,
    }
}

/// Every argument of every launch of `e` is one of those.
#[verifier::opaque]
pub open spec fn event_args_inside(f: FrameData, e: EventData) -> bool {
    forall|l: int, s: int|
        #![trigger e.launches@[l].args@[s]]
        0 <= l < e.launches@.len() && 0 <= s < e.launches@[l].args@.len() ==> arg_inside(
            f,
            e.launches@[l].args@[s],
        )
}

/// **The rules for event `e`**: the core's, at least one launch, and offsets inside their buffers.
// verus-lint: allow(no-new-open-spec): the core's opaque rule, a length and one more opaque rule
pub open spec fn event_args_ok(devices: Seq<DeviceInfo>, f: FrameData, e: EventData) -> bool {
    event_launches_ok(devices, f.den(), e.den()) && e.den().launches.len() > 0 && event_args_inside(
        f,
        e,
    )
}

/// The rules, for every event of the contract. `lemma_contract_args` opens it.
#[verifier::opaque]
pub open spec fn contract_args_ok(devices: Seq<DeviceInfo>, f: FrameData, k: ContractData) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> event_args_ok(devices, f, #[trigger] k.events@[j])
}

/// **Every launch argument of unit `u` of plan `q` is accounted for, and every buffer the unit
/// touches is passed to it.**
// verus-lint: allow(no-new-open-spec): names the unit's frame and contract; the rule itself is opaque
pub open spec fn unit_args_ok(d: DeploymentData, q: nat, u: nat) -> bool {
    let p = d.plans@[q as int];
    contract_args_ok(d.den().devices, p.frame, d.contracts@[p.units@[u as int].contract.0 as int])
}

/// The rules at event `j`.
pub proof fn lemma_contract_args(devices: Seq<DeviceInfo>, f: FrameData, k: ContractData, j: int)
    requires
        contract_args_ok(devices, f, k),
        0 <= j < k.events@.len(),
    ensures
        event_args_ok(devices, f, k.events@[j]),
{
    reveal(contract_args_ok);
}

// ---------------------------------------------------------------- What the data denotes
pub(crate) proof fn lemma_event_parts(e: EventData)
    ensures
        e.den().launches.len() == e.launches@.len(),
        forall|l: int|
            0 <= l < e.launches@.len() ==> #[trigger] e.den().launches[l] == e.launches@[l].den(),
        e.den().reads == views_den(e.reads@),
        e.den().writes == views_den(e.writes@),
        e.den().int_pre == asserts_den(e.int_pre@),
        e.den().int_post == asserts_den(e.int_post@),
{
    reveal(EventData::den);
}

pub(crate) proof fn lemma_launch_parts(l: LaunchData)
    ensures
        l.den().device == DeviceId(l.device as nat),
        l.den().peer == (match l.peer {
            Some(p) => Some(DeviceId(p as nat)),
            None => None,
        }),
        l.den().grid == affines_den(l.grid@),
        l.den().block == affines_den(l.block@),
        l.den().slots.len() == l.args@.len(),
        forall|s: int| 0 <= s < l.args@.len() ==> #[trigger] l.den().slots[s] == l.args@[s].den(),
{
    reveal(LaunchData::den);
}

// ---------------------------------------------------------------- Does the event access this
// buffer?
/// `a` loads a word of buffer `b`.
fn affine_has(a: &AffineData, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> affine_uses_buffer(a.den(), BufferId(b as nat)),
{
    let ghost d = a.den().words;
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            d == a.den().words,
            d.len() == a.words@.len(),
        decreases a.words@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if a.words[i].1.buffer.0 == b {
            proof {
                assert(d[i as int].1 == a.words@[i as int].1.den());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// A guard of the list loads a word of buffer `b`.
fn guards_have(gs: &Vec<AffineData>, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> exists|i: int|
            0 <= i < affines_den(gs@).len() && affine_uses_buffer(
                #[trigger] affines_den(gs@)[i],
                BufferId(b as nat),
            ),
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
        decreases gs@.len() - i,
    {
        if affine_has(&gs[i], b, steps) {
            proof {
                assert(affines_den(gs@)[i as int] == gs@[i as int].den());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// An integer fact of the list loads a word of buffer `b`.
fn facts_have(s: &Vec<AssertData>, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> exists|i: int|
            0 <= i < asserts_den(s@).len() && fact_loads(
                #[trigger] asserts_den(s@)[i],
                BufferId(b as nat),
            ),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
        decreases s@.len() - i,
    {
        let has = match &s[i] {
            AssertData::AllHold { rank: _, bounds: _, guards, conclusion } => affine_has(
                conclusion,
                b,
                steps,
            ) || guards_have(guards, b, steps),
            AssertData::Distinct { rank: _, bounds: _, guards, value } => affine_has(
                value,
                b,
                steps,
            ) || guards_have(guards, b, steps),
            AssertData::Apart { left, right } => affine_has(&left.value, b, steps) || affine_has(
                &right.value,
                b,
                steps,
            ) || guards_have(&left.guards, b, steps) || guards_have(&right.guards, b, steps),
            AssertData::Stores { .. } => false,
        };
        if has {
            proof {
                reveal(AssertData::den);
                assert(asserts_den(s@)[i as int] == s@[i as int].den());
                match s@[i as int] {
                    AssertData::AllHold { rank, bounds, guards, conclusion } => {
                        assert(s@[i as int].den()->AllHold_guards == affines_den(guards@));
                    },
                    AssertData::Distinct { rank, bounds, guards, value } => {
                        assert(s@[i as int].den()->Distinct_guards == affines_den(guards@));
                    },
                    AssertData::Apart { left, right } => {
                        assert(s@[i as int].den()->Apart_left == left.den());
                        assert(s@[i as int].den()->Apart_right == right.den());
                        assert(left.den().guards == affines_den(left.guards@) && left.den().value
                            == left.value.den());
                        assert(right.den().guards == affines_den(right.guards@) && right.den().value
                            == right.value.den());
                    },
                    AssertData::Stores { .. } => {},
                }
                assert(fact_loads(s@[i as int].den(), BufferId(b as nat)));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// A cell of the list is in buffer `b`.
fn cells_lie(cs: &Vec<CellData>, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> coral_spec::execution::plan_verifier::cells_in(cells_den(cs@), BufferId(b as nat)),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
        decreases cs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if cs[i].buffer.0 == b {
            proof {
                assert(cells_den(cs@)[i as int] == cs@[i as int].den());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// The offset of a cell of the list loads a word of buffer `b`.
fn offsets_have(cs: &Vec<CellData>, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> exists|i: int|
            0 <= i < cells_den(cs@).len() && affine_uses_buffer(
                (#[trigger] cells_den(cs@)[i]).offset,
                BufferId(b as nat),
            ),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
        decreases cs@.len() - i,
    {
        if affine_has(&cs[i].offset, b, steps) {
            proof {
                assert(cells_den(cs@)[i as int] == cs@[i as int].den());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// View `v` accesses buffer `b`: `stores`, a write view, by a write unit, else by a cell; or it
/// loads an index word of it.
fn view_has(v: &ViewData, stores: bool, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> coral_spec::execution::plan_verifier::cells_in(
            if stores {
                v.den().write_units
            } else {
                v.den().cells
            },
            BufferId(b as nat),
        ) || view_loads(v.den(), BufferId(b as nat)),
{
    proof {
        reveal(ViewData::den);
        assert(v.den().guards == affines_den(v.guards@));
    }
    let lies = if stores {
        cells_lie(&v.write_units, b, steps)
    } else {
        cells_lie(&v.cells, b, steps)
    };
    proof {
        assert(v.den().cells == cells_den(v.cells@) && v.den().write_units == cells_den(
            v.write_units@,
        ));
        assert(lies ==> coral_spec::execution::plan_verifier::cells_in(
            if stores {
                v.den().write_units
            } else {
                v.den().cells
            },
            BufferId(b as nat),
        ));
    }
    lies || offsets_have(&v.cells, b, steps) || offsets_have(&v.write_units, b, steps)
        || guards_have(&v.guards, b, steps)
}

/// A view of the list does, looked for from view `near` on, which becomes the one that is found.
fn views_have(vs: &Vec<ViewData>, stores: bool, b: u64, near: &mut usize, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> exists|i: int|
            0 <= i < views_den(vs@).len() && (coral_spec::execution::plan_verifier::cells_in(
                if stores {
                    (#[trigger] views_den(vs@)[i]).write_units
                } else {
                    views_den(vs@)[i].cells
                },
                BufferId(b as nat),
            ) || view_loads(views_den(vs@)[i], BufferId(b as nat))),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
        decreases vs@.len() - i,
    {
        let at = from_near(*near, i, vs.len());
        if view_has(&vs[at], stores, b, steps) {
            proof {
                assert(views_den(vs@)[at as int] == vs@[at as int].den());
            }
            *near = at;
            return true;
        }
        i += 1;
    }
    false
}

/// Event `e` accesses buffer `b` (`event_accesses`): a view of it loads from there or stores there,
/// or a fact of it is about a word there. It is looked for where the last one was found (`near`:
/// among the writes, and at which view), since arguments stand in the order of what they point to.
fn event_has(e: &EventData, b: u64, near: &mut (bool, usize), steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> event_accesses(e.den(), BufferId(b as nat)),
{
    proof {
        lemma_event_parts(*e);
        reveal(event_accesses);
    }
    let stores = near.0;
    let (first, second) = if stores {
        (&e.writes, &e.reads)
    } else {
        (&e.reads, &e.writes)
    };
    if views_have(first, stores, b, &mut near.1, steps) {
        return true;
    }
    if views_have(second, !stores, b, &mut near.1, steps) {
        near.0 = !stores;
        return true;
    }
    facts_have(&e.int_pre, b, steps) || facts_have(&e.int_post, b, steps)
}

// ---------------------------------------------------------------- Is this buffer behind a pointer
// argument?
/// `reaches`, for the device of buffer `b`.
fn check_launch_reaches(f: &FrameData, l: &LaunchData, b: u64) -> (ok: bool)
    ensures
        ok ==> reaches(l.den(), buffer_device(f.den(), BufferId(b as nat))),
{
    let dev = match device_of(f, b) {
        Some(dev) => dev,
        None => return false,
    };
    proof {
        lemma_launch_parts(*l);
    }
    l.device == dev || match l.peer {
        Some(p) => p == dev,
        None => false,
    }
}

/// `slot_names`, soundly; looked for from argument `near` on, which becomes the one that is found.
fn check_slot_names_buffer(
    f: &FrameData,
    e: &EventData,
    b: u64,
    near: &mut usize,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> slot_names(e.den(), f.den(), BufferId(b as nat)),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
        decreases e.launches@.len() - l,
    {
        let args = &e.launches[l].args;
        let mut i: usize = 0;
        while i < args.len()
            invariant
                l < e.launches@.len(),
                args@ == e.launches@[l as int].args@,
                i <= args@.len(),
            decreases args@.len() - i,
        {
            *steps = steps.saturating_add(1);
            let s = from_near(*near, i, args.len());
            if let ArgData::Ptr { buffer, offset: _ } = &args[s] {
                if buffer.0 == b && check_launch_reaches(f, &e.launches[l], b) {
                    proof {
                        reveal(slot_names);
                        lemma_event_parts(*e);
                        lemma_launch_parts(e.launches@[l as int]);
                        assert(e.den().launches[l as int].slots[s as int] == args@[s as int].den());
                    }
                    *near = s;
                    return true;
                }
            }
            i += 1;
        }
        l += 1;
    }
    false
}

/// A table `a` loads that is not passed to `e` (`slot_names`); `None` when there is none.
fn affine_missing(
    f: &FrameData,
    e: &EventData,
    a: &AffineData,
    near: &mut usize,
    steps: &mut u64,
) -> (r: Option<u64>)
    ensures
        r is None ==> forall|b: BufferId| #[trigger]
            affine_uses_buffer(a.den(), b) ==> slot_names(e.den(), f.den(), b),
{
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            forall|x: int|
                0 <= x < i ==> slot_names(e.den(), f.den(), (#[trigger] a.den().words[x]).1.buffer),
        decreases a.words@.len() - i,
    {
        let b = a.words[i].1.buffer.0;
        if !check_slot_names_buffer(f, e, b, near, steps) {
            return Some(b);
        }
        proof {
            assert(a.den().words[i as int].1 == a.words@[i as int].1.den());
        }
        i += 1;
    }
    None
}

/// The same for a list of guards.
fn guards_missing(
    f: &FrameData,
    e: &EventData,
    gs: &Vec<AffineData>,
    near: &mut usize,
    steps: &mut u64,
) -> (r: Option<u64>)
    ensures
        r is None ==> forall|i: int, b: BufferId|
            0 <= i < gs@.len() && #[trigger] affine_uses_buffer(affines_den(gs@)[i], b)
                ==> slot_names(e.den(), f.den(), b),
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            forall|x: int, b: BufferId|
                0 <= x < i && #[trigger] affine_uses_buffer(affines_den(gs@)[x], b) ==> slot_names(
                    e.den(),
                    f.den(),
                    b,
                ),
        decreases gs@.len() - i,
    {
        let r = affine_missing(f, e, &gs[i], near, steps);
        if r.is_some() {
            return r;
        }
        proof {
            assert(affines_den(gs@)[i as int] == gs@[i as int].den());
        }
        i += 1;
    }
    None
}

/// The same for a list of cells: their buffers, and the tables their offsets load.
fn cells_missing(
    f: &FrameData,
    e: &EventData,
    cs: &Vec<CellData>,
    near: &mut usize,
    steps: &mut u64,
) -> (r: Option<u64>)
    ensures
        r is None ==> forall|b: BufferId| #[trigger]
            cells_touch(cells_den(cs@), b) ==> slot_names(e.den(), f.den(), b),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|x: int|
                0 <= x < i ==> slot_names(e.den(), f.den(), (#[trigger] cells_den(cs@)[x]).buffer),
            forall|x: int, b: BufferId|
                0 <= x < i && #[trigger] affine_uses_buffer(cells_den(cs@)[x].offset, b)
                    ==> slot_names(e.den(), f.den(), b),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if !check_slot_names_buffer(f, e, c.buffer.0, near, steps) {
            return Some(c.buffer.0);
        }
        let r = affine_missing(f, e, &c.offset, near, steps);
        if r.is_some() {
            return r;
        }
        proof {
            assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        }
        i += 1;
    }
    None
}

/// The same for a list of views.
fn views_missing(
    f: &FrameData,
    e: &EventData,
    vs: &Vec<ViewData>,
    near: &mut usize,
    steps: &mut u64,
) -> (r: Option<u64>)
    ensures
        r is None ==> forall|i: int, b: BufferId|
            0 <= i < vs@.len() && #[trigger] view_touches(views_den(vs@)[i], b) ==> slot_names(
                e.den(),
                f.den(),
                b,
            ),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            forall|x: int, b: BufferId|
                0 <= x < i && #[trigger] view_touches(views_den(vs@)[x], b) ==> slot_names(
                    e.den(),
                    f.den(),
                    b,
                ),
        decreases vs@.len() - i,
    {
        let v = &vs[i];
        let r = match cells_missing(f, e, &v.cells, near, steps) {
            Some(b) => Some(b),
            None => match cells_missing(f, e, &v.write_units, near, steps) {
                Some(b) => Some(b),
                None => guards_missing(f, e, &v.guards, near, steps),
            },
        };
        if r.is_some() {
            return r;
        }
        proof {
            reveal(ViewData::den);
            assert(views_den(vs@)[i as int] == v.den());
        }
        i += 1;
    }
    None
}

/// Device `dev` is a host.
fn check_is_host(devices: &Vec<DeviceData>, dev: u64) -> (ok: bool)
    ensures
        ok == is_host(devices@.map_values(|x: DeviceData| x.den()), DeviceId(dev as nat)),
{
    if dev >= devices.len() as u64 {
        return false;
    }
    proof {
        assert(devices@.map_values(|x: DeviceData| x.den())[dev as int]
            == devices@[dev as int].den());
    }
    match &devices[dev as usize].kind {
        DeviceKindData::Host => true,
        DeviceKindData::Device { .. } => false,
    }
}

/// Some launch of `e` runs on a host.
fn check_launches_on_host(devices: &Vec<DeviceData>, e: &EventData) -> (ok: bool)
    ensures
        ok ==> launches_on_host(devices@.map_values(|x: DeviceData| x.den()), e.den()),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
        decreases e.launches@.len() - l,
    {
        if check_is_host(devices, e.launches[l].device) {
            proof {
                reveal(launches_on_host);
                lemma_event_parts(*e);
                lemma_launch_parts(e.launches@[l as int]);
                assert(is_host(
                    devices@.map_values(|x: DeviceData| x.den()),
                    e.den().launches[l as int].device,
                ));
            }
            return true;
        }
        l += 1;
    }
    false
}

/// No term of `ts` loads a memory word.
pub(crate) fn check_wordless(ts: &Vec<AffineData>, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|i: int|
            0 <= i < affines_den(ts@).len() ==> (#[trigger] affines_den(ts@)[i]).words.len() == 0,
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] affines_den(ts@)[x]).words.len() == 0,
        decreases ts@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if !ts[i].words.is_empty() {
            return false;
        }
        proof {
            assert(affines_den(ts@)[i as int] == ts@[i as int].den());
        }
        i += 1;
    }
    true
}

/// `launch_terms_static`, soundly.
fn check_launch_terms_static(l: &LaunchData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> launch_terms_static(l.den()),
{
    if !check_wordless(&l.grid, steps) || !check_wordless(&l.block, steps) {
        return false;
    }
    let mut s: usize = 0;
    while s < l.args.len()
        invariant
            s <= l.args@.len(),
            forall|x: int|
                0 <= x < s ==> match (#[trigger] l.args@[x]).den() {
                    ArgSlot::Ptr { offset, .. } => offset.words.len() == 0,
                    ArgSlot::Scalar { value, .. } => value.words.len() == 0,
                    ArgSlot::Null => true,
                },
        decreases l.args@.len() - s,
    {
        let plain = match &l.args[s] {
            ArgData::Ptr { buffer: _, offset } => offset.words.is_empty(),
            ArgData::Scalar { value, width: _ } => value.words.is_empty(),
            ArgData::Null => true,
        };
        if !plain {
            return false;
        }
        s += 1;
    }
    proof {
        reveal(launch_terms_static);
        lemma_launch_parts(*l);
    }
    true
}

/// The terms of every launch that is not host work read no memory word, and a launch with a host
/// peer is alone; or the first launch that breaks this, and why.
fn check_launches_plain(devices: &Vec<DeviceData>, e: &EventData, steps: &mut u64) -> (r: Result<
    (),
    (usize, &'static str),
>)
    ensures
        r is Ok ==> forall|l: int|
            0 <= l < e.den().launches.len() ==> (is_host(
                devices@.map_values(|x: DeviceData| x.den()),
                (#[trigger] e.den().launches[l]).device,
            ) || launch_terms_static(e.den().launches[l])) && ((
            e.den().launches[l].peer matches Some(h) && is_host(
                devices@.map_values(|x: DeviceData| x.den()),
                h,
            )) ==> e.den().launches.len() == 1),
{
    let ghost ds = devices@.map_values(|x: DeviceData| x.den());
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            ds == devices@.map_values(|x: DeviceData| x.den()),
            forall|x: int|
                0 <= x < l ==> (is_host(ds, (#[trigger] e.launches@[x]).den().device)
                    || launch_terms_static(e.launches@[x].den())) && ((
                e.launches@[x].den().peer matches Some(h) && is_host(ds, h)) ==> e.launches@.len()
                    == 1),
        decreases e.launches@.len() - l,
    {
        let a = &e.launches[l];
        proof {
            lemma_launch_parts(*a);
        }
        if !check_is_host(devices, a.device) && !check_launch_terms_static(a, steps) {
            return Err((l, LOADS_WORD));
        }
        if let Some(p) = a.peer {
            if check_is_host(devices, p) && e.launches.len() != 1 {
                return Err((l, HOST_COPY_NOT_ALONE));
            }
        }
        l += 1;
    }
    proof {
        lemma_event_parts(*e);
    }
    Ok(())
}

/// A buffer `e` reads or writes that is not passed to it, unless `e` is host work; `None` when
/// there is none.
fn event_missing(devices: &Vec<DeviceData>, f: &FrameData, e: &EventData, steps: &mut u64) -> (r:
    Option<u64>)
    ensures
        r is None && !launches_on_host(devices@.map_values(|x: DeviceData| x.den()), e.den())
            ==> forall|b: BufferId| #[trigger]
            event_touches(e.den(), b) ==> slot_names(e.den(), f.den(), b),
{
    proof {
        lemma_event_parts(*e);
    }
    if check_launches_on_host(devices, e) {
        return None;
    }
    let mut near: usize = 0;
    match views_missing(f, e, &e.reads, &mut near, steps) {
        Some(b) => Some(b),
        None => views_missing(f, e, &e.writes, &mut near, steps),
    }
}

// ---------------------------------------------------------------- The check
/// `values`: the event, the launch, the argument slot, the buffer.
pub const STRAY_POINTER: &'static str =
    "a launch argument points into a buffer that its event neither reads nor writes nor states a fact about";

/// `values` as for `STRAY_POINTER`.
pub const OFFSET_OUTSIDE: &'static str = "a launch argument's offset may lie outside its buffer";

/// `values` as for `STRAY_POINTER`.
pub const OFF_DEVICE: &'static str = "a launch argument points into a buffer on another device";

/// `values`: the event, the buffer.
pub const NOT_PASSED: &'static str =
    "an event touches a buffer that no launch on its device is passed";

/// `values`: the event, the launch.
pub const LOADS_WORD: &'static str =
    "a grid, block, scalar or offset term of a launch loads a memory word";

/// `values` as for `LOADS_WORD`.
pub const HOST_COPY_NOT_ALONE: &'static str =
    "a copy from or to a host shares its event with another launch";

/// The arguments of launch `l` of event `j`.
fn check_launch(
    f: &FrameData,
    k: &ContractData,
    j: usize,
    l: usize,
    at: Site,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        j < k.events@.len(),
        l < k.events@[j as int].launches@.len(),
    ensures
        r is Ok ==> forall|s: int|
            0 <= s < k.events@[j as int].launches@[l as int].args@.len() ==> arg_inside(
                *f,
                #[trigger] k.events@[j as int].launches@[l as int].args@[s],
            ) && (k.events@[j as int].launches@[l as int].args@[s] matches ArgData::Ptr {
                buffer,
                ..
            } ==> event_accesses(k.events@[j as int].den(), BufferId(buffer.0 as nat)) && reaches(
                k.events@[j as int].launches@[l as int].den(),
                buffer_device(f.den(), BufferId(buffer.0 as nat)),
            )),
{
    let launch = &k.events[j].launches[l];
    let args = &launch.args;
    let none: Vec<LinearData> = Vec::new();
    let mut near: (bool, usize) = (false, 0);
    let mut s: usize = 0;
    while s < args.len()
        invariant
            j < k.events@.len(),
            s <= args@.len(),
            *args == launch.args,
            none@.len() == 0,
            forall|x: int|
                0 <= x < s ==> arg_inside(*f, #[trigger] args@[x]) && (
                args@[x] matches ArgData::Ptr { buffer, .. } ==> event_accesses(
                    k.events@[j as int].den(),
                    BufferId(buffer.0 as nat),
                ) && reaches(launch.den(), buffer_device(f.den(), BufferId(buffer.0 as nat)))),
        decreases args@.len() - s,
    {
        *steps = steps.saturating_add(1);
        match &args[s] {
            ArgData::Ptr { buffer, offset } => {
                let cause = if !event_has(&k.events[j], buffer.0, &mut near, steps) {
                    STRAY_POINTER
                } else if !check_launch_reaches(f, launch, buffer.0) {
                    OFF_DEVICE
                } else if !offset.words.is_empty() || !check_range_in_buffer(
                    f,
                    buffer.0,
                    &offset.linear,
                    &none,
                    1,
                    0,
                    steps,
                ) {
                    OFFSET_OUTSIDE
                } else {
                    proof {
                        assert(linears_den(none@) =~= Seq::<Linear>::empty());
                    }
                    s += 1;
                    continue;
                };
                let site = Site { buffer: Some(*buffer), ..at };
                return Err(
                    Refusal::Failed {
                        rule: Rule::Contract,
                        cause,
                        site,
                        values: vec![j as i64, l as i64, s as i64, buffer.0 as i64],
                    },
                );
            },
            ArgData::Scalar { .. } | ArgData::Null => {},
        }
        s += 1;
    }
    Ok(())
}

/// The rules, for event `j`.
fn check_event_args(
    devices: &Vec<DeviceData>,
    f: &FrameData,
    k: &ContractData,
    j: usize,
    at: Site,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        j < k.events@.len(),
    ensures
        r is Ok ==> event_args_ok(
            devices@.map_values(|x: DeviceData| x.den()),
            *f,
            k.events@[j as int],
        ),
{
    let e = &k.events[j];
    if let Err((cause, l)) = check_comm(f, e, steps) {
        return Err(
            Refusal::Failed {
                rule: Rule::Contract,
                cause,
                site: at,
                values: vec![j as i64, l as i64],
            },
        );
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            j < k.events@.len(),
            *e == k.events@[j as int],
            l <= e.launches@.len(),
            forall|x: int, s: int|
                #![trigger e.launches@[x].args@[s]]
                0 <= x < l && 0 <= s < e.launches@[x].args@.len() ==> arg_inside(
                    *f,
                    e.launches@[x].args@[s],
                ) && (e.launches@[x].args@[s] matches ArgData::Ptr { buffer, .. }
                    ==> event_accesses(e.den(), BufferId(buffer.0 as nat)) && reaches(
                    e.launches@[x].den(),
                    buffer_device(f.den(), BufferId(buffer.0 as nat)),
                )),
        decreases e.launches@.len() - l,
    {
        check_launch(f, k, j, l, at, steps)?;
        l += 1;
    }
    if let Err((l, cause)) = check_launches_plain(devices, e, steps) {
        return Err(
            Refusal::Failed {
                rule: Rule::Contract,
                cause,
                site: at,
                values: vec![j as i64, l as i64],
            },
        );
    }
    if let Some(b) = event_missing(devices, f, e, steps) {
        let site = Site { buffer: Some(BufferIx(b)), ..at };
        return Err(
            Refusal::Failed {
                rule: Rule::Contract,
                cause: NOT_PASSED,
                site,
                values: vec![j as i64, b as i64],
            },
        );
    }
    proof {
        reveal(event_args_inside);
        reveal(event_launches_ok);
        lemma_event_parts(*e);
        let d = e.den();
        assert forall|x: int, s: int|
            0 <= x < d.launches.len() && 0 <= s
                < d.launches[x].slots.len() implies match #[trigger] d.launches[x].slots[s] {
            ArgSlot::Ptr { buffer, .. } => event_accesses(d, buffer) && reaches(
                d.launches[x],
                buffer_device(f.den(), buffer),
            ),
            ArgSlot::Scalar { .. } | ArgSlot::Null => true,
        } by {
            lemma_launch_parts(e.launches@[x]);
            assert(d.launches[x].slots[s] == e.launches@[x].args@[s].den());
            assert(arg_inside(*f, e.launches@[x].args@[s]));
        }
    }
    Ok(())
}

/// **`contract_args_ok`**, soundly.
pub fn check_args(
    devices: &Vec<DeviceData>,
    f: &FrameData,
    k: &ContractData,
    at: Site,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> contract_args_ok(devices@.map_values(|x: DeviceData| x.den()), *f, *k),
{
    let ghost ds = devices@.map_values(|x: DeviceData| x.den());
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            ds == devices@.map_values(|x: DeviceData| x.den()),
            forall|x: int| 0 <= x < j ==> event_args_ok(ds, *f, #[trigger] k.events@[x]),
        decreases k.events@.len() - j,
    {
        check_event_args(devices, f, k, j, at, steps)?;
        j += 1;
    }
    proof {
        reveal(contract_args_ok);
    }
    Ok(())
}

/// The launch arguments of one unit, for a contract checked alone.
pub fn check_unit_args(d: &DeploymentData, plan: PlanIx, unit: UnitIx, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    ensures
        r is Ok ==> unit_args_ok(*d, plan.0 as nat, unit.0 as nat),
{
    let at = Site { plan: Some(plan.0), unit: Some(unit), ..Site::none() };
    if plan.0 < d.plans.len() as u64 && unit.0 < d.plans[plan.0 as usize].units.len() as u64 {
        let p = &d.plans[plan.0 as usize];
        let c = p.units[unit.0 as usize].contract;
        if c.0 < d.contracts.len() as u64 {
            proof {
                reveal(DeploymentData::den);
            }
            return check_args(
                &d.devices,
                &p.frame,
                &d.contracts[c.0 as usize],
                Site { contract: Some(c), ..at },
                steps,
            );
        }
    }
    Err(Refusal::Failed { rule: Rule::Contract, cause: NO_CONTRACT, site: at, values: Vec::new() })
}

} // verus!
