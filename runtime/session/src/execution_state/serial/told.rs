//! **A session that has read words from the host's memory has a run that covers its values**
//! (`CheckedExecution::covered_where_words_can`), if somebody says of each read what the memory has
//! to be on the way to it (`Aims`): the results before the read are then chosen so that the read
//! finds what it brought back.
//!
//! `values::theorem_values_covered` asks four conditions of somebody's results. (a) and (d), right
//! and finite, come from a rule about one unit at a time (`can::every_unit_can`). (c) asks nothing
//! of plans that send no kept slot back. (b), that each host read brought back what this run had
//! there, comes from the aims (`aims_lead`): from a memory as the aim before a unit says, the unit
//! can go on well to a memory as the aim after it says, and the last aim is that the slot holds the
//! bytes that the session read. A run does the units of a step one after the other, so nothing
//! comes between.
//!
//! The run is made from the words that the session read. It shows that what the claim assumes can
//! hold together beside them. It does not say that the kernels computed these words.
use super::super::checked_execution::CheckedExecution;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::{
    host::{lemma_ran_item, read_item},
    readouts_backed::boxed::lemma_read_source,
};
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::*;
#[cfg(verus_keep_ghost)]
use super::super::theorem::{checkpoint_of, last_collected, lemma_last_collected};
use super::super::theorem::startup_known;
use super::build::*;
use super::can::*;
use super::host::*;
use super::join::*;
use super::not_back::*;
use super::scene::*;
use super::units::*;
use super::values::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::runs_subs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::{listed_read, reads_ran};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_reads_all;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::look::lemma_read_was_whole;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned, unit_reads_copied_block,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::read_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::sem_of;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_units_launch_once;
use coral_spec::model::eval::*;

verus! {

// ---------------------------------------------------------------- What somebody says of a read
/// **One host read of a session**: the plan and the arguments of its step, its unit there, the slot
/// that it read, and the bytes that came back.
pub struct Told {
    /// The plan.
    pub plan: nat,
    /// The step's arguments.
    pub args: Args,
    /// The unit that reads.
    pub unit: int,
    /// The slot, in the host's memory.
    pub src: MemRange,
    /// What came back.
    pub bytes: Seq<u8>,
}

/// **What the memory has to be before each unit of the step of a read**, for the read to find what
/// it brought back.
pub type Aims = spec_fn(Told, int) -> spec_fn(Mem) -> bool;

/// Before unit `u` the memory `m` is as the aim says.
// verus-lint: allow(no-new-open-spec): one application, by a name that the prover can look for
pub open spec fn aimed(aims: Aims, t: Told, u: int, m: Mem) -> bool {
    aims(t, u)(m)
}

/// Any memory is as the aim before unit `u` says.
#[verifier::opaque]
pub open spec fn no_aim(aims: Aims, t: Told, u: int) -> bool {
    forall|m: Mem| #[trigger] aimed(aims, t, u, m)
}

/// Host read `q` of the session.
// verus-lint: allow(no-new-open-spec): the fields of a read, which whoever says something of the session's reads has to name
pub open spec fn told_at<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    q: int,
) -> Told {
    let y = h.lists.1[q];
    let x = h.lists.2[y.at.step as int];
    Told {
        plan: x.plan,
        args: x.args,
        unit: y.at.unit as int,
        src: y.src@,
        bytes: read_bytes(h.sides, y),
    }
}

/// **What a session gives of each of its reads**: the unit is its plan's host read, at arguments
/// that the plan admits, the slot is the block that the unit names, and as many bytes came back.
#[verifier::opaque]
pub open spec fn told_right(d: Deployment, t: Told) -> bool {
    let e = contract_of(d, t.plan, t.unit).events[0];
    &&& t.plan < d.plans.len() && args_ok(d, t.plan, t.args)
    &&& exists|v: coral_spec::execution::memory::View| #[trigger]
        host_read_unit(d, t.plan, t.unit, t.src.device(), v)
    &&& t.src.len > 0 && t.bytes.len() == t.src.len
    &&& forall|m: Mem| t.src.addrs() == #[trigger] view_footprint(m, t.args, e.reads[0])
}

/// From each memory as the aim before unit `u` says, the unit can go on well to one as the aim
/// after it says. Or that aim asks nothing.
#[verifier::opaque]
pub open(super) spec fn aim_kept(sem: Sem, d: Deployment, aims: Aims, t: Told, u: int) -> bool {
    ||| no_aim(aims, t, u + 1)
    ||| is_kernel_unit(d, t.plan, u) && contract_of(d, t.plan, u).events.len() == 1 && forall|
        m: Mem,
    | #[trigger]
        aimed(aims, t, u, m) ==> can_give(sem, d, t.plan, u, t.args, m, aims(t, u + 1))
}

/// **The aims lead to the read**: the first asks nothing, each unit takes one to the next, and the
/// last is that the slot holds what came back.
#[verifier::opaque]
pub open spec fn aims_lead(sem: Sem, d: Deployment, aims: Aims, t: Told) -> bool {
    &&& no_aim(aims, t, 0)
    &&& forall|u: int| 0 <= u < t.unit ==> #[trigger] aim_kept(sem, d, aims, t, u)
    &&& forall|m: Mem| #[trigger] aimed(aims, t, t.unit, m) ==> holds_at(m, t.src, t.bytes)
}

/// **Each plan `q` has one host read at most, unit `reads(q)`, and the aims lead to it** from
/// whatever bytes the condition `fits` admits.
#[verifier::opaque]
pub open spec fn words_can(
    sem: Sem,
    d: Deployment,
    reads: spec_fn(nat) -> int,
    aims: Aims,
    fits: spec_fn(Told) -> bool,
) -> bool {
    forall|t: Told| #[trigger]
        told_right(d, t) && fits(t) ==> t.unit == reads(t.plan) && aims_lead(sem, d, aims, t)
}

/// Each host read that the session has made is as `fits` says.
#[verifier::opaque]
pub open spec fn reads_fit<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    fits: spec_fn(Told) -> bool,
) -> bool {
    forall|q: int| 0 <= q < h.lists.1.len() ==> fits(#[trigger] told_at(h, q))
}

/// `aim_kept` of a kernel's unit of one event, for whoever shows it.
pub proof fn lemma_aim_kept(sem: Sem, d: Deployment, aims: Aims, t: Told, u: int)
    requires
        no_aim(aims, t, u + 1) || (is_gpu_unit(d, t.plan, u) && contract_of(
            d,
            t.plan,
            u,
        ).events.len() == 1 && forall|m: Mem| #[trigger]
            aimed(aims, t, u, m) ==> can_give(sem, d, t.plan, u, t.args, m, aims(t, u + 1))),
    ensures
        aim_kept(sem, d, aims, t, u),
{
    reveal(aim_kept);
}

// ---------------------------------------------------------------- The reads of a job
/// The host read at event `e`, by the job's records and its host's work.
spec fn told_from(c: SerialRunInputs, e: EventRef) -> Told {
    let (st, w) = (c.r.invocations[e.step as int], work_for(c, e)->0);
    Told {
        plan: st.plan,
        args: st.args,
        unit: e.unit as int,
        src: w->Read_src,
        bytes: w->Read_bytes,
    }
}

/// The host's work at `e` is a read.
spec fn is_read(c: SerialRunInputs, e: EventRef) -> bool {
    in_range(c.r.invocations, e) && work_for(c, e) matches Some(HostWorkEntry::Read { .. })
}

/// Each host read is the one of its plan, and the aims lead to it.
#[verifier::opaque]
spec fn reads_led(c: SerialRunInputs, reads: spec_fn(nat) -> int, aims: Aims) -> bool {
    forall|e: EventRef| #[trigger]
        is_read(c, e) ==> e.local == 0 && e.unit == reads(c.r.invocations[e.step as int].plan)
            && aims_lead(c.sem, c.d, aims, told_from(c, e))
}

/// The host read of record `k`, if it has one.
spec fn read_of_record(c: SerialRunInputs, reads: spec_fn(nat) -> int, k: nat) -> EventRef {
    EventRef { step: k, unit: reads(c.r.invocations[k as int].plan) as nat, local: 0 }
}

/// **What is wished of a unit's result**: where the session has read the record's words, and the
/// memory is as the aim before the unit says, it is afterwards as the aim after it says.
spec fn wish_of(c: SerialRunInputs, reads: spec_fn(nat) -> int, aims: Aims) -> Wish {
    |e: EventRef, m: Mem, did: UnitResult|
        {
            let x = read_of_record(c, reads, e.step);
            let t = told_from(c, x);
            is_read(c, x) && e.unit < t.unit && aimed(aims, t, e.unit as int, m) && !no_aim(
                aims,
                t,
                e.unit as int + 1,
            ) ==> gives(did, m, aims(t, e.unit as int + 1))
        }
}

/// **Every kernel can go on well and as wished from every good beginning.**
proof fn lemma_goes_on(c: SerialRunInputs, mem0: Mem, reads: spec_fn(nat) -> int, aims: Aims)
    requires
        every_unit_can(c.sem, c.d) && args_right(c.d, c.r) && reads_led(c, reads, aims),
        forall|e: EventRef| #[trigger]
            in_range(c.r.invocations, e) ==> (e.unit as int)
                < c.d.plans[c.r.invocations[e.step as int].plan as int].units.len(),
    ensures
        good_goes_on(c, mem0, wish_of(c, reads, aims)),
{
    lemma_run_events(c.r.invocations, c.r.invocations.len());
    let wish = wish_of(c, reads, aims);
    assert forall|b: Begun, n: nat|
        n < events_of(c).len() && #[trigger] good_beginning(c, mem0, b, wish, n)
            && starts_kernel_unit(c, events_of(c)[n as int]) implies can_wished(
        c,
        events_of(c)[n as int],
        b.mems[n as int],
        wish,
    ) by {
        let e = events_of(c)[n as int];
        assert(events_of(c).contains(e));
        lemma_wished(c, reads, aims, e, b.mems[n as int]);
    }
    reveal(good_goes_on);
}

/// One kernel's unit can go on as wished from the memory `m`.
proof fn lemma_wished(
    c: SerialRunInputs,
    reads: spec_fn(nat) -> int,
    aims: Aims,
    e: EventRef,
    m: Mem,
)
    requires
        every_unit_can(c.sem, c.d) && args_right(c.d, c.r) && reads_led(c, reads, aims),
        in_range(c.r.invocations, e) && starts_kernel_unit(c, e) && (e.unit as int)
            < c.d.plans[c.r.invocations[e.step as int].plan as int].units.len(),
    ensures
        can_wished(c, e, m, wish_of(c, reads, aims)),
{
    let (wish, st) = (wish_of(c, reads, aims), c.r.invocations[e.step as int]);
    let (u, g) = (e.unit as int, gpu_part(c.d, m));
    let x = read_of_record(c, reads, e.step);
    let t = told_from(c, x);
    assert(st.plan < c.d.plans.len() && args_ok(c.d, st.plan, st.args)) by {
        reveal(args_right);
    }
    if is_read(c, x) && e.unit < t.unit && aimed(aims, t, u, m) && !no_aim(aims, t, u + 1) {
        assert(aim_kept(c.sem, c.d, aims, t, u)) by {
            reveal(reads_led);
            reveal(aims_lead);
        }
        let next = aims(t, u + 1);
        assert(can_give(c.sem, c.d, st.plan, u, st.args, m, next)) by {
            reveal(aim_kept);
        }
        reveal(can_give);
        let did = choose|did: UnitResult|
            did_right(c.sem, c.d, st.plan, u, st.args, g, did) && did_finite(
                c.sem,
                c.d,
                st.plan,
                u,
                st.args,
                g,
                did,
            ) && #[trigger] gives(did, m, next);
        assert(wish(e, m, did));
        assert(good_from(c, e, m, did, wish));
    } else {
        assert(can_good(c.sem, c.d, st.plan, u, st.args, g)) by {
            reveal(every_unit_can);
        }
        reveal(can_good);
        let did = choose|did: UnitResult|
            did_right(c.sem, c.d, st.plan, u, st.args, g, did) && did_finite(
                c.sem,
                c.d,
                st.plan,
                u,
                st.args,
                g,
                did,
            );
        assert(wish(e, m, did));
        assert(good_from(c, e, m, did, wish));
    }
    reveal(can_wished);
}

// ---------------------------------------------------------------- The run of such results
/// Where unit `u` of a record starts, the event before it is the one event of unit `u - 1`.
proof fn lemma_event_before(c: SerialRunInputs, n: int)
    requires
        0 <= n < events_of(c).len() && events_of(c)[n].local == 0 && events_of(c)[n].unit > 0,
        ({
            let e = events_of(c)[n];
            c.r.invocations[e.step as int].units[e.unit - 1].events.len() == 1
        }),
    ensures
        n > 0 && events_of(c)[n - 1] == (EventRef {
            unit: (events_of(c)[n].unit - 1) as nat,
            ..events_of(c)[n]
        }) && in_range(c.r.invocations, events_of(c)[n - 1]),
{
    let (es, steps) = (events_of(c), c.r.invocations);
    lemma_run_events(steps, steps.len());
    let e = es[n];
    assert(es.contains(e));
    let y = EventRef { unit: (e.unit - 1) as nat, ..e };
    assert(in_range(steps, y));
    assert(es.contains(y));
    let p = choose|p: int| 0 <= p < es.len() && es[p] == y;
    if n < p {
        assert(ref_lt(es[n], es[p]));
    }
    assert(p < n);
    if p < n - 1 {
        let z = es[p + 1];
        assert(ref_lt(es[p], es[p + 1]) && ref_lt(es[p + 1], es[n]));
        assert(es.contains(z));
        assert(in_range(steps, z));
        assert(z.step == e.step && z.unit == y.unit);
    }
}

/// What the lemmas of this section take of a job: its kernels ran, its results are as wished, and
/// its reads are led to.
#[verifier::opaque]
spec fn ran_as_wished(
    c: SerialRunInputs,
    mem0: Mem,
    reads: spec_fn(nat) -> int,
    aims: Aims,
) -> bool {
    &&& reads_led(c, reads, aims) && results_wished(c, mem0, wish_of(c, reads, aims))
    &&& submitted_launches_ok(c.d, c.r)
    &&& forall|e: EventRef| #[trigger]
        in_range(c.r.invocations, e) ==> is_event(c.d, c.r, e) && (!unit_host_built(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ) ==> can_run(c.d, c.r)(e))
    &&& forall|k: int, u: int|
        0 <= k < c.r.invocations.len() && 0 <= u < c.r.invocations[k].units.len() ==> (
        #[trigger] c.r.invocations[k].units[u]).events.len() == contract_of(
            c.d,
            c.r.invocations[k].plan,
            u,
        ).events.len()
}

/// **The memory before each unit of a record that was read is as its aim says.**
proof fn lemma_aims_met(
    c: SerialRunInputs,
    mem0: Mem,
    reads: spec_fn(nat) -> int,
    aims: Aims,
    x: EventRef,
    n: int,
)
    requires
        ran_as_wished(c, mem0, reads, aims) && is_read(c, x),
        0 <= n < events_of(c).len() && events_of(c)[n].local == 0 && events_of(c)[n].step == x.step
            && events_of(c)[n].unit <= x.unit,
    ensures
        aimed(aims, told_from(c, x), events_of(c)[n].unit as int, stand_at(c, mem0, n as nat)),
    decreases events_of(c)[n].unit,
{
    let (t, e, m) = (told_from(c, x), events_of(c)[n], stand_at(c, mem0, n as nat));
    let u = e.unit as int;
    assert(x == read_of_record(c, reads, x.step) && aims_lead(c.sem, c.d, aims, t)) by {
        reveal(ran_as_wished);
        reveal(reads_led);
    }
    if u == 0 {
        reveal(aims_lead);
        reveal(no_aim);
    } else if !no_aim(aims, t, u) {
        assert(aim_kept(c.sem, c.d, aims, t, u - 1)) by {
            reveal(aims_lead);
        }
        assert(is_kernel_unit(c.d, t.plan, u - 1) && contract_of(c.d, t.plan, u - 1).events.len()
            == 1) by {
            reveal(aim_kept);
        }
        lemma_run_events(c.r.invocations, c.r.invocations.len());
        assert(events_of(c).contains(e));
        assert(c.r.invocations[e.step as int].units[u - 1].events.len() == 1) by {
            reveal(ran_as_wished);
        }
        lemma_event_before(c, n);
        let y = events_of(c)[n - 1];
        lemma_aims_met(c, mem0, reads, aims, x, n - 1);
        let m0 = stand_at(c, mem0, (n - 1) as nat);
        assert(is_event(c.d, c.r, y) && can_run(c.d, c.r)(y) && submitted_launches_ok(c.d, c.r))
            by {
            reveal(ran_as_wished);
            reveal(is_kernel_unit);
        }
        lemma_kernel_event(c, y);
        assert(starts_kernel_unit(c, y));
        let did = result_of(c, y);
        assert(gives(did, m0, aims(t, u))) by {
            reveal(ran_as_wished);
            reveal(results_wished);
            assert(wish_of(c, reads, aims)(y, m0, did));
        }
        assert(m == apply(m0, did.events[0])) by {
            reveal(effect);
            reveal(event_if_complete);
        }
    } else {
        reveal(no_aim);
    }
}

/// **(b) Each host read brought back what this run had there.**
proof fn lemma_reads_match(c: SerialRunInputs, mem0: Mem, reads: spec_fn(nat) -> int, aims: Aims)
    requires
        ran_as_wished(c, mem0, reads, aims),
    ensures
        host_reads_match_run(c, mem0),
{
    lemma_run_events(c.r.invocations, c.r.invocations.len());
    assert forall|n: int|
        0 <= n < events_of(c).len() && can_run(c.d, c.r)(
            #[trigger] events_of(c)[n],
        ) implies host_read_matches(c, stand_at(c, mem0, n as nat), events_of(c)[n]) by {
        let e = events_of(c)[n];
        assert(events_of(c).contains(e));
        if is_read(c, e) {
            assert(e.local == 0 && aims_lead(c.sem, c.d, aims, told_from(c, e))) by {
                reveal(ran_as_wished);
                reveal(reads_led);
            }
            let (t, m) = (told_from(c, e), stand_at(c, mem0, n as nat));
            lemma_aims_met(c, mem0, reads, aims, e, n);
            assert(aimed(aims, t, t.unit, m));
            assert(holds_at(m, t.src, t.bytes)) by {
                reveal(aims_lead);
            }
            assert(work_for(c, e) == Some(HostWorkEntry::Read { src: t.src, bytes: t.bytes }));
        }
    }
    reveal(host_reads_match_run);
}

// ---------------------------------------------------------------- The reads of a session
/// **Read `q` of a session is as `told_right` says**, and its host's log has it.
proof fn lemma_listed_told<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r) && runs_subs(r, p.lists.2) && args_right(d, r) && p.sides.live(),
        readout_facts(p.opened.1.raw) && copies_ok(p.opened.1.raw) && events_touch_own_devices(d)
            && p.opened.1.raw.den() == d,
        0 <= q < p.lists.1.len(),
    ensures
        ({
            let y = p.lists.1[q];
            let x = p.lists.2[y.at.step as int];
            &&& y.at.local == 0 && y.at.step < r.invocations.len()
            &&& y.j < p.sides.hosts().len() && y.n < p.sides.hosts()[y.j as int].log().len()
            &&& p.sides.hosts()[y.j as int].ran()[y.n as int] == (HostWorkEntry::Read {
                src: y.src@,
                bytes: read_bytes(p.sides, y),
            })
            &&& told_right(
                d,
                Told {
                    plan: x.plan,
                    args: x.args,
                    unit: y.at.unit as int,
                    src: y.src@,
                    bytes: read_bytes(p.sides, y),
                },
            )
        }),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_reads_all(p, d);
    let (s, l) = (p.sides, p.lists);
    let y = l.1[q];
    assert(reads_planned(d, s, l.2, l.1)) by {
        reveal(listed);
    }
    lemma_reads_planned_at(d, s, l.2, l.1, q);
    lemma_read_planned_terms(d, s, l.2, y);
    lemma_read_was_whole(p, d, q);
    assert(listed_read(s, y)) by {
        reveal(reads_ran);
    }
    lemma_read_source::<B, K>(p, d, r, q);
    let (k, x) = (y.at.step as int, l.2[y.at.step as int]);
    assert(k < r.invocations.len() && r.invocations[k].plan == x.plan && r.invocations[k].args
        == x.args) by {
        reveal(runs_subs);
    }
    assert(args_ok(d, x.plan, x.args)) by {
        reveal(args_right);
        assert(r.invocations[k].plan < d.plans.len());
    }
    assert(event_of(d, r, y.at) == contract_of(d, x.plan, y.at.unit as int).events[0]);
    let h = s.hosts()[y.j as int].host();
    assert(y.src.device() == h && y.src@.device() == h && y.n < s.hosts()[y.j as int].log().len())
        by {
        reveal(listed_read);
    }
    assert(exists|v: coral_spec::execution::memory::View| #[trigger]
        host_read_unit(d, x.plan, y.at.unit as int, h, v)) by {
        reveal(unit_reads_copied_block);
    }
    let t = Told {
        plan: x.plan,
        args: x.args,
        unit: y.at.unit as int,
        src: y.src@,
        bytes: read_bytes(s, y),
    };
    let e = contract_of(d, t.plan, t.unit).events[0];
    assert(s.hosts()[y.j as int].ran()[y.n as int] == (HostWorkEntry::Read {
        src: y.src@,
        bytes: read_bytes(s, y),
    }));
    assert(t.src.len > 0 && t.bytes.len() == t.src.len);
    assert(t.src.addrs() == y.src.addrs());
    assert forall|m: Mem| t.src.addrs() == #[trigger] view_footprint(m, t.args, e.reads[0]) by {
        assert(y.src.addrs() == view_footprint(
            m,
            r.invocations[k].args,
            event_of(d, r, y.at).reads[0],
        ));
    }
    assert(told_right(d, t)) by {
        reveal(told_right);
        assert(t.src.device() == h);
    }
}

/// **Each read in a host's log is one of the session's list**, with what it brought back, and it is
/// as `told_right` says.
proof fn lemma_read_told<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
    e: EventRef,
) -> (q: int)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && s.stopped_for() is None,
        is_read(job_of(s.session(), w0, given), e),
    ensures
        0 <= q < s.session().lists.1.len() && told_at(s.session(), q) == told_from(
            job_of(s.session(), w0, given),
            e,
        ),
        told_right(w0.d, told_at(s.session(), q)) && e.local == 0,
{
    let (c, p, d, r) = (job_of(s.session(), w0, given), s.path.view(), w0.d, w0.r);
    lemma_read_ground::<P, L, R, F, B, K, W>(s, ck, w0);
    let at = choose|at: (DeviceId, int)| host_entry(c, e, at);
    assert(host_entry(c, e, at)) by {
        reveal(work_for);
    }
    lemma_work_for(c, e, at);
    lemma_ran_item(p, d, r, at);
    let q = choose|q: int| #[trigger] read_item(p, r, at, q);
    let y = p.lists.1[q];
    assert(y.at == e) by {
        reveal(entry_has);
        assert(logged(r.logs, at.0, at.1, e));
    }
    lemma_listed_told::<B, K>(p, d, r, q);
    p.sides.lemma_ran_at(y.j as int, y.n as int);
    assert(r.invocations[e.step as int].plan == p.lists.2[e.step as int].plan
        && r.invocations[e.step as int].args == p.lists.2[e.step as int].args) by {
        reveal(runs_subs);
    }
    q
}

/// What `lemma_listed_told` asks of a session that nothing stopped.
proof fn lemma_read_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w0: Served)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && s.stopped_for() is None,
    ensures
        ({
            let (p, d, r) = (s.path.view(), w0.d, w0.r);
            &&& path_holds(p, d, r) && runs_subs(r, p.lists.2) && args_right(d, r) && p.sides.live()
            &&& p.sides.inv() && log_rules(d, r) && host_units_launch_once(d)
            &&& readout_facts(p.opened.1.raw) && copies_ok(p.opened.1.raw)
                && events_touch_own_devices(d) && p.opened.1.raw.den() == d
        }),
{
    let (p, d, r) = (s.path.view(), w0.d, w0.r);
    lemma_run_facts::<P, L, R, F, B, K, W>(s, ck, w0);
    lemma_session_runs(s.session(), s.path.startup().served().pe(), d, r);
    assert(log_rules(d, r) && host_units_launch_once(d) && args_right(d, r)) by {
        reveal(run_facts);
        reveal(plans_accepted);
    }
    assert(s.run_holds(w0));
    s.path.lemma_view_opened();
    assert(d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(path_holds(p, d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(path_state(p, d) && copies_ok(p.opened.1.raw) && p.sides.live()) by {
        s.lemma_path_state_and_numbers();
        s.lemma_copies_ok();
        reveal(numbers_right);
    }
    assert(readout_facts(p.opened.1.raw) && events_touch_own_devices(d) && p.opened.1.raw.den()
        == d) by {
        reveal(startup_facts);
        reveal(rule_checked);
    }
    lemma_path(p, d, r);
    lemma_state(p, d);
}

/// So the aims lead to each read of the session's job, where its reads are as `fits` says.
proof fn lemma_reads_led<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
    (reads, aims, fits): (spec_fn(nat) -> int, Aims, spec_fn(Told) -> bool),
)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && s.stopped_for() is None,
        words_can(w0.sem, w0.d, reads, aims, fits) && reads_fit(s.session(), fits),
    ensures
        reads_led(job_of(s.session(), w0, given), reads, aims),
{
    let c = job_of(s.session(), w0, given);
    assert forall|e: EventRef| #[trigger] is_read(c, e) implies e.local == 0 && e.unit == reads(
        c.r.invocations[e.step as int].plan,
    ) && aims_lead(c.sem, c.d, aims, told_from(c, e)) by {
        let q = lemma_read_told::<P, L, R, F, B, K, W>(s, ck, w0, given, e);
        let t = told_at(s.session(), q);
        assert(fits(t)) by {
            reveal(reads_fit);
        }
        reveal(words_can);
        assert(told_right(w0.d, t));
    }
    reveal(reads_led);
}

/// What is said of the reads of a job, and wished for them, does not depend on the results that are
/// given.
proof fn lemma_same_reads(
    c: SerialRunInputs,
    given: GivenResults,
    reads: spec_fn(nat) -> int,
    aims: Aims,
)
    requires
        log_rules(c.d, c.r) && host_units_launch_once(c.d) && reads_led(c, reads, aims),
    ensures
        reads_led(given_these(c, given), reads, aims),
        wish_of(given_these(c, given), reads, aims) == wish_of(c, reads, aims),
{
    let x = given_these(c, given);
    assert forall|e: EventRef| #[trigger]
        is_read(x, e) == is_read(c, e) && told_from(x, e) == told_from(c, e) by {
        lemma_same_work(c, given, e);
    }
    assert(reads_led(x, reads, aims)) by {
        reveal(reads_led);
        assert forall|e: EventRef| #[trigger] is_read(x, e) implies e.local == 0 && e.unit == reads(
            x.r.invocations[e.step as int].plan,
        ) && aims_lead(x.sem, x.d, aims, told_from(x, e)) by {
            assert(is_read(c, e));
        }
    }
    let (a, b) = (wish_of(x, reads, aims), wish_of(c, reads, aims));
    assert forall|e: EventRef, m: Mem, did: UnitResult| #[trigger] a(e, m, did) == b(e, m, did) by {
        let y = read_of_record(c, reads, e.step);
        assert(read_of_record(x, reads, e.step) == y);
        assert(is_read(x, y) == is_read(c, y) && told_from(x, y) == told_from(c, y));
    }
    assert(a =~= b);
}

/// **There are results that meet the four conditions**, of a session that nothing stopped.
proof fn lemma_told_results<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    (reads, aims, fits): (spec_fn(nat) -> int, Aims, spec_fn(Told) -> bool),
) -> (given: GivenResults)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && s.stopped_for() is None
            && last_record_placed(s.session().lists.0),
        every_unit_can(w0.sem, w0.d) && words_can(w0.sem, w0.d, reads, aims, fits) && reads_fit(
            s.session(),
            fits,
        ),
    ensures
        results_right(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        results_finite(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        host_reads_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
{
    let (h, pe) = (s.session(), s.path.startup().served().pe());
    let given0: GivenResults = IMap::empty();
    let (c, mem0) = (job_of(h, w0, given0), sources_mem(h.sides.ran()));
    lemma_whole_runs::<P, L, R, F, B, K, W>(s, ck, w0, given0);
    lemma_run_facts::<P, L, R, F, B, K, W>(s, ck, w0);
    assert(log_rules(c.d, c.r) && args_right(c.d, c.r)) by {
        reveal(run_facts);
    }
    assert(host_units_launch_once(c.d)) by {
        lemma_session_runs(h, pe, c.d, c.r);
        reveal(plans_accepted);
    }
    lemma_events_there(h, pe, c);
    lemma_reads_led::<P, L, R, F, B, K, W>(s, ck, w0, given0, (reads, aims, fits));
    lemma_goes_on(c, mem0, reads, aims);
    let wish = wish_of(c, reads, aims);
    let given = lemma_results_exist(c, mem0, wish);
    let x = job_of(h, w0, given);
    assert(x == given_these(c, given));
    lemma_same_reads(c, given, reads, aims);
    assert(ran_as_wished(x, mem0, reads, aims)) by {
        reveal(ran_as_wished);
    }
    lemma_reads_match(x, mem0, reads, aims);
    given
}

/// Each event that a record has is its plan's, a unit has as many as its contract, and each
/// kernel's event ran.
proof fn lemma_events_there<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    c: SerialRunInputs,
)
    requires
        plans_accepted(h.opened.1.raw, pe) && session_runs(h, pe, c.d, c.r) && session_logs(
            h,
            c.d,
            c.r,
        ) && last_record_placed(h.lists.0) && seal_physical(c.d),
        forall|e: EventRef| #[trigger] any_part(c.r)(e) ==> can_run(c.d, c.r)(e),
    ensures
        submitted_launches_ok(c.d, c.r),
        forall|e: EventRef| #[trigger]
            in_range(c.r.invocations, e) ==> is_event(c.d, c.r, e) && (!unit_host_built(
                c.d,
                c.r.invocations[e.step as int].plan,
                e.unit as int,
            ) ==> can_run(c.d, c.r)(e)),
        forall|k: int, u: int|
            0 <= k < c.r.invocations.len() && 0 <= u < c.r.invocations[k].units.len() ==> (
            #[trigger] c.r.invocations[k].units[u]).events.len() == contract_of(
                c.d,
                c.r.invocations[k].plan,
                u,
            ).events.len(),
{
    assert(log_rules(c.d, c.r)) by {
        reveal(session_logs);
    }
    reveal(session_logs);
    lemma_steps_shape(c.d, c.r);
    assert forall|e: EventRef| #[trigger] in_range(c.r.invocations, e) implies is_event(c.d, c.r, e)
        && (!unit_host_built(c.d, c.r.invocations[e.step as int].plan, e.unit as int) ==> can_run(
        c.d,
        c.r,
    )(e)) by {
        assert(invocation_shape_ok(c.d, c.r.invocations[e.step as int]));
        assert(c.r.invocations[e.step as int].units[e.unit as int].events.len() == contract_of(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ).events.len());
        if !unit_host_built(c.d, c.r.invocations[e.step as int].plan, e.unit as int) {
            lemma_kernel_units_ran(h, pe, c, e);
        }
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **A session has a run that covers its values, where each kernel's unit can go on well and
    /// the aims lead to what the host read**, if nothing stopped it and it has sent no page back
    /// from the host's memory. So all that the claim assumes of a run can hold together, with the
    /// integer facts of its plans met at every call. No runtime effect.
    pub fn covered_where_words_can(
        &self,
        Ghost(reads): Ghost<spec_fn(nat) -> int>,
        Ghost(aims): Ghost<Aims>,
        Ghost(fits): Ghost<spec_fn(Told) -> bool>,
    )
        ensures
            ({
                let v = self.execution_state().startup().served();
                none_back_yet(v.d(), self.execution_state().session().lists.2) && every_unit_can(
                    sem_of(v.pe()),
                    v.d(),
                ) && words_can(sem_of(v.pe()), v.d(), reads, aims, fits)
            }) && self.execution_state().stopped_for() is None && reads_fit(
                self.execution_state().session(),
                fits,
            ) ==> exists|w: Served| #[trigger] values_covered(self.execution_state(), w),
    {
        let state = self.state_ref();
        startup_known(state);
        proof {
            let v = state.startup().served();
            if none_back_yet(v.d(), state.session().lists.2) && every_unit_can(
                sem_of(v.pe()),
                v.d(),
            ) && words_can(sem_of(v.pe()), v.d(), reads, aims, fits) && state.stopped_for() is None
                && reads_fit(state.session(), fits) {
                lemma_last_placed::<P, L, R, F, B, K, W>(*state);
                let (s, ck) = (*state, checkpoint_of(*state));
                let w0 = lemma_plain_run::<P, L, R, F, B, K, W>(s);
                assert(w0.d == v.d() && w0.sem == sem_of(v.pe())) by {
                    reveal(ExecutionState::is_run);
                }
                let given = lemma_told_results::<P, L, R, F, B, K, W>(
                    s,
                    ck,
                    w0,
                    (reads, aims, fits),
                );
                let (x, mem0) = (
                    job_of(s.session(), w0, given),
                    sources_mem(s.session().sides.ran()),
                );
                lemma_whole_runs::<P, L, R, F, B, K, W>(s, ck, w0, given);
                lemma_session_runs(s.session(), s.path.startup().served().pe(), x.d, x.r);
                lemma_none_back(x, mem0, s.session().lists.2);
                lemma_last_collected::<P, L, R, F, B, K, W>(s);
                let w = theorem_values_covered::<P, L, R, F, B, K, W>(
                    s,
                    ck,
                    w0,
                    given,
                    last_collected(s),
                );
                assert(values_covered(s, w));
            }
        }
    }
}

} // verus!
