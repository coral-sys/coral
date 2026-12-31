//! **What holds where a unit starts, besides its first event's facts.** A unit may launch on
//! several GPUs, one event for each, and an event states facts of its own GPUs' memory alone. So
//! what a unit's second GPU starts with is asked by the unit's second event, and a rule that reads
//! the first event's facts does not see it.
//!
//! A list of facts is **there** at a unit (`there`) if it holds where the unit starts, in every
//! invocation that ran as its contracts say. The check of a unit may ask under such a list beside
//! the first event's own.
//!
//! A fact that a later event asks is there, if no event of the unit before it writes a word of the
//! fact (`lemma_back`). That is checked, not taken from the order of the events: no event before
//! may touch a card that this one may touch (`first_on_cards`, from the launches). An event writes
//! and states facts on such cards alone (`events_touch_own_devices`). `later_facts` lists them; of
//! a unit of one event there are none.
use crate::copies::copy_fact;
use coral_graph_ir::steps::count;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_frame;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Facts that are there
/// **The facts `fs` hold where unit `u` of plan `q` starts**, in every invocation that ran as its
/// contracts say: what the core asks the units' bindings of (`bindings_static_ok`).
#[verifier::opaque]
pub open spec fn there(d: Deployment, q: nat, u: int, fs: Seq<MemAssert>) -> bool {
    forall|st: PlanInvocation|
        #![trigger invocation_shape_ok(d, st)]
        st.plan == q && 0 <= u < st.units.len() && invocation_shape_ok(d, st) && invocation_args_ok(
            d,
            st,
        ) && int_entry_holds(d, st) && events_physical_ok(d, st) && events_int_pre(d, st)
            ==> ints_hold(fs, entry(st.units[u]), st.args)
}

/// They hold in such an invocation.
pub proof fn lemma_there(d: Deployment, st: PlanInvocation, u: int, fs: Seq<MemAssert>)
    requires
        there(d, st.plan, u, fs) && 0 <= u < st.units.len(),
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st),
        events_physical_ok(d, st) && events_int_pre(d, st),
    ensures
        ints_hold(fs, entry(st.units[u]), st.args),
{
    reveal(there);
}

/// Two lists that are there are there as one.
pub proof fn lemma_there_both(d: Deployment, q: nat, u: int, fs: Seq<MemAssert>, gs: Seq<MemAssert>)
    requires
        there(d, q, u, fs) && there(d, q, u, gs),
    ensures
        there(d, q, u, fs + gs),
{
    reveal(there);
    assert forall|st: PlanInvocation|
        #![trigger invocation_shape_ok(d, st)]
        st.plan == q && 0 <= u < st.units.len() && invocation_shape_ok(d, st) && invocation_args_ok(
            d,
            st,
        ) && int_entry_holds(d, st) && events_physical_ok(d, st) && events_int_pre(
            d,
            st,
        ) implies ints_hold(fs + gs, entry(st.units[u]), st.args) by {
        let (m, args) = (entry(st.units[u]), st.args);
        assert(ints_hold(fs, m, args) && ints_hold(gs, m, args));
        assert forall|k: int| 0 <= k < (fs + gs).len() implies !((fs + gs)[k] is Stores) && holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            #[trigger] (fs + gs)[k],
            IMap::empty(),
        ) by {
            if k < fs.len() {
                assert((fs + gs)[k] == fs[k]);
            } else {
                assert((fs + gs)[k] == gs[k - fs.len()]);
            }
        }
    }
}

// ---------------------------------------------------------------- A later event's facts
/// No event of the unit before event `j` writes a word of the fact `a`.
#[verifier::opaque]
pub open spec fn unwritten_before(k: KernelContract, args: Args, j: int, a: MemAssert) -> bool {
    forall|e: int| 0 <= e < j ==> writes_disjoint_from_fact(#[trigger] k.events[e], args, a)
}

/// The unit ran as its contract says: its events back to back, each with its integer facts where it
/// began, and each stored where the contract says and nowhere else.
#[verifier::opaque]
pub open spec fn ran_in_frame(k: KernelContract, ev: UnitEvent) -> bool {
    &&& event_chain_ok(ev) && ev.events.len() == k.events.len() && all_int_pre(k, ev)
    &&& forall|e: int|
        0 <= e < k.events.len() ==> event_ok(#[trigger] k.events[e], ev.args, ev.events[e])
}

/// The fact holds at the start of event `j` of the unit; so it does at the start of each event
/// before.
proof fn lemma_back(k: KernelContract, ev: UnitEvent, j: int, a: MemAssert)
    requires
        ran_in_frame(k, ev) && 0 <= j < ev.events.len(),
        unwritten_before(k, ev.args, j, a) && int_fact_holds(ev.events[j].m0, ev.args, a),
    ensures
        int_fact_holds(entry(ev), ev.args, a),
    decreases j,
{
    if j > 0 {
        let (e, ce) = (ev.events[j - 1], k.events[j - 1]);
        let fp = footprint(e.m1, ev.args, a);
        assert(e.m1 == ev.events[j].m0 && event_ok(ce, ev.args, e) && ints_hold(
            ce.int_pre,
            e.m0,
            ev.args,
        )) by {
            reveal(ran_in_frame);
        }
        assert(writes_disjoint_from_fact(ce, ev.args, a)) by {
            reveal(unwritten_before);
        }
        assert(views_write_bytes(e.m0, ev.args, ce.writes).disjoint(fp));
        assert(agree_on(e.m1, e.m0, fp)) by {
            assert forall|x: Addr| #[trigger] fp.contains(x) implies (e.m1.bytes.contains_key(x)
                <==> e.m0.bytes.contains_key(x)) && (e.m1.bytes.contains_key(x) ==> e.m1.bytes[x]
                == e.m0.bytes[x]) by {
                assert(!e.stores.contains(x));
                assert(e.stores.complement().contains(x));
            }
        }
        lemma_frame(no_codecs(), e.m1, e.m0, ev.args, IMap::empty(), a, IMap::empty());
        assert(unwritten_before(k, ev.args, j - 1, a)) by {
            reveal(unwritten_before);
        }
        lemma_back(k, ev, j - 1, a);
    }
}

/// No device is one that both events may touch. (`share_card` would let two copies pass that meet
/// at the host alone.)
#[verifier::opaque]
pub open spec fn cards_apart(a: AtomicEvent, b: AtomicEvent) -> bool {
    forall|x: DeviceId| !(#[trigger] may_touch(a, x) && may_touch(b, x))
}

/// Event `j` is the first of the unit on each card that it may touch.
#[verifier::opaque]
pub open spec fn first_on_cards(k: KernelContract, j: int) -> bool {
    forall|e: int| 0 <= e < j ==> cards_apart(#[trigger] k.events[e], k.events[j])
}

/// A byte of an index word of the term lies on the GPU of the word's buffer.
proof fn lemma_term_on(args: Args, pt: Point, t: Affine, x: Addr) -> (y: BufferId)
    requires
        affine_reads(args, pt, t).contains(x),
    ensures
        affine_uses_buffer(t, y) && args.base.contains_key(y) && x.device == args.base[y].device,
{
    let k = choose|k: int|
        0 <= k < t.words.len() && #[trigger] word_bytes(args, pt, t.words[k].1).contains(x);
    t.words[k].1.buffer
}

/// The same of a point of a fact's box: a guard loads the byte, or the term that the fact is about.
proof fn lemma_point_on(args: Args, pt: Point, gs: Seq<Affine>, t: Affine, x: Addr) -> (y: BufferId)
    requires
        guards_reads(args, pt, gs).contains(x) || affine_reads(args, pt, t).contains(x),
    ensures
        affine_uses_buffer(t, y) || exists|k: int|
            0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], y),
        args.base.contains_key(y) && x.device == args.base[y].device,
{
    if affine_reads(args, pt, t).contains(x) {
        lemma_term_on(args, pt, t, x)
    } else {
        let k = choose|k: int|
            0 <= k < gs.len() && #[trigger] affine_reads(args, pt, gs[k]).contains(x);
        lemma_term_on(args, pt, gs[k], x)
    }
}

/// The byte `x` that a fact reads lies on the GPU of a buffer that the fact loads.
proof fn lemma_read_on(m: Mem, args: Args, a: MemAssert, x: Addr) -> (y: BufferId)
    requires
        !(a is Stores) && footprint(m, args, a).contains(x),
    ensures
        fact_loads(a, y) && args.base.contains_key(y) && x.device == args.base[y].device,
{
    match a {
        MemAssert::Stores { .. } => arbitrary(),
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) && (guards_reads(args, pt, guards).contains(x) || (
                guards_hold(m, args, pt, guards) && affine_reads(args, pt, conclusion).contains(
                    x,
                )));
            lemma_point_on(args, pt, guards, conclusion, x)
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) && (guards_reads(args, pt, guards).contains(x) || (
                guards_hold(m, args, pt, guards) && affine_reads(args, pt, value).contains(x)));
            lemma_point_on(args, pt, guards, value, x)
        },
        MemAssert::Apart { left, right } => {
            if exists|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) && (guards_reads(
                    args,
                    pt,
                    left.guards,
                ).contains(x) || (guards_hold(m, args, pt, left.guards) && affine_reads(
                    args,
                    pt,
                    left.value,
                ).contains(x))) {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, left.rank, left.bounds) && (guards_reads(
                        args,
                        pt,
                        left.guards,
                    ).contains(x) || (guards_hold(m, args, pt, left.guards) && affine_reads(
                        args,
                        pt,
                        left.value,
                    ).contains(x)));
                lemma_point_on(args, pt, left.guards, left.value, x)
            } else {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, right.rank, right.bounds) && (guards_reads(
                        args,
                        pt,
                        right.guards,
                    ).contains(x) || (guards_hold(m, args, pt, right.guards) && affine_reads(
                        args,
                        pt,
                        right.value,
                    ).contains(x)));
                lemma_point_on(args, pt, right.guards, right.value, x)
            }
        },
    }
}

/// The byte `x` that an event writes lies on the GPU of a buffer that it touches.
proof fn lemma_written_on(m: Mem, args: Args, e: AtomicEvent, x: Addr) -> (y: BufferId)
    requires
        views_write_bytes(m, args, e.writes).contains(x),
    ensures
        event_touches(e, y) && args.base.contains_key(y) && x.device == args.base[y].device,
{
    let k = choose|k: int|
        0 <= k < e.writes.len() && #[trigger] view_write_bytes(m, args, e.writes[k]).contains(x);
    let v = e.writes[k];
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    let c = choose|c: int|
        0 <= c < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[c],
        ).contains(x);
    let y = v.write_units[c].buffer;
    assert(cells_touch(v.write_units, y));
    assert(view_touches(e.writes[k], y));
    y
}

/// An event that shares no card with event `b` writes no word of a fact that `b` asks.
proof fn lemma_elsewhere(d: Deployment, q: nat, args: Args, es: (AtomicEvent, AtomicEvent), i: int)
    requires
        args_ok(d, q, args) && cards_apart(es.0, es.1),
        event_on_devices(d.plans[q as int].frame, es.0) && event_on_devices(
            d.plans[q as int].frame,
            es.1,
        ),
        0 <= i < es.1.int_pre.len() && !(es.1.int_pre[i] is Stores),
    ensures
        writes_disjoint_from_fact(es.0, args, es.1.int_pre[i]),
{
    let (f, e, a) = (d.plans[q as int].frame, es.0, es.1.int_pre[i]);
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
        #[trigger] footprint(m2, args, a),
    ) by {
        assert forall|x: Addr| views_write_bytes(m1, args, e.writes).contains(x) implies !footprint(
            m2,
            args,
            a,
        ).contains(x) by {
            if footprint(m2, args, a).contains(x) {
                let (w, r) = (lemma_written_on(m1, args, e, x), lemma_read_on(m2, args, a, x));
                assert(event_states(es.1, r));
                assert(may_touch(e, buffer_device(f, w)) && may_touch(es.1, buffer_device(f, r)));
                assert(buffer_device(f, w) == buffer_device(f, r));
                reveal(cards_apart);
            }
        }
    }
}

/// An event of the unit that is the first on its cards asks the fact.
#[verifier::opaque]
pub open spec fn asks_first(k: KernelContract, f: MemAssert) -> bool {
    exists|j: int, i: int|
        0 <= j < k.events.len() && 0 <= i < k.events[j].int_pre.len() && first_on_cards(k, j)
            && #[trigger] k.events[j].int_pre[i] == f
}

/// Each of `fs` is such a fact.
#[verifier::opaque]
pub open spec fn of_first_events(k: KernelContract, fs: Seq<MemAssert>) -> bool {
    forall|x: int| 0 <= x < fs.len() ==> asks_first(k, #[trigger] fs[x])
}

/// The first event's own facts are of an event that is the first on its cards.
pub proof fn lemma_first_asks(k: ContractData)
    requires
        k.events@.len() > 0,
    ensures
        of_first_events(k.den(), asserts_den(k.events@[0].int_pre@)),
{
    let (kd, fs) = (k.den(), asserts_den(k.events@[0].int_pre@));
    assert(kd.events.len() == k.events@.len() && kd.events[0].int_pre == fs) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    reveal(of_first_events);
    reveal(asks_first);
    assert(first_on_cards(kd, 0)) by {
        reveal(first_on_cards);
    }
    assert forall|x: int| 0 <= x < fs.len() implies asks_first(kd, #[trigger] fs[x]) by {
        assert(kd.events[0].int_pre[x] == fs[x]);
    }
}

/// **Such facts are there.**
pub proof fn lemma_first_events_there(d: Deployment, q: nat, u: int, fs: Seq<MemAssert>)
    requires
        events_touch_own_devices(d) && of_first_events(contract_of(d, q, u), fs),
    ensures
        there(d, q, u, fs),
{
    let k = contract_of(d, q, u);
    assert forall|st: PlanInvocation|
        #![trigger invocation_shape_ok(d, st)]
        st.plan == q && 0 <= u < st.units.len() && invocation_shape_ok(d, st) && invocation_args_ok(
            d,
            st,
        ) && int_entry_holds(d, st) && events_physical_ok(d, st) && events_int_pre(
            d,
            st,
        ) implies ints_hold(fs, entry(st.units[u]), st.args) by {
        let ev = st.units[u];
        assert(ran_in_frame(k, ev)) by {
            assert(event_chain_ok(ev) && ev.args == st.args && ev.events.len() == k.events.len());
            assert forall|e: int| 0 <= e < k.events.len() implies ints_hold(
                #[trigger] k.events[e].int_pre,
                ev.events[e].m0,
                ev.args,
            ) by {
                assert(ints_hold(k.events[e].int_pre, st.units[u].events[e].m0, st.args));
            }
            assert forall|e: int| 0 <= e < k.events.len() implies event_ok(
                #[trigger] k.events[e],
                ev.args,
                ev.events[e],
            ) by {
                assert(event_ok(k.events[e], st.args, st.units[u].events[e]));
            }
            reveal(ran_in_frame);
        }
        assert forall|x: int| 0 <= x < fs.len() implies !(fs[x] is Stores) && int_fact_holds(
            entry(ev),
            st.args,
            #[trigger] fs[x],
        ) by {
            reveal(of_first_events);
            reveal(asks_first);
            assert(asks_first(k, fs[x]));
            let (j, i) = choose|j: int, i: int|
                0 <= j < k.events.len() && 0 <= i < k.events[j].int_pre.len() && first_on_cards(
                    k,
                    j,
                ) && #[trigger] k.events[j].int_pre[i] == fs[x];
            lemma_fact_there(d, q, u, k, ev, (j, i));
        }
    }
    reveal(there);
}

proof fn lemma_fact_there(
    d: Deployment,
    q: nat,
    u: int,
    k: KernelContract,
    ev: UnitEvent,
    at: (int, int),
)
    requires
        events_touch_own_devices(d) && args_ok(d, q, ev.args) && 0 <= u
            < d.plans[q as int].units.len(),
        k == contract_of(d, q, u) && ran_in_frame(k, ev),
        0 <= at.0 < k.events.len() && 0 <= at.1 < k.events[at.0].int_pre.len() && first_on_cards(
            k,
            at.0,
        ),
    ensures
        !(k.events[at.0].int_pre[at.1] is Stores),
        int_fact_holds(entry(ev), ev.args, k.events[at.0].int_pre[at.1]),
{
    let (j, a) = (at.0, k.events[at.0].int_pre[at.1]);
    assert(ev.events.len() == k.events.len() && ints_hold(
        k.events[j].int_pre,
        ev.events[j].m0,
        ev.args,
    )) by {
        reveal(ran_in_frame);
    }
    assert(int_fact_holds(ev.events[j].m0, ev.args, a) && !(a is Stores));
    // The core's rule has the plan's number as an integer.
    let p = q as int;
    assert forall|e: int| 0 <= e < k.events.len() implies event_on_devices(
        d.plans[p].frame,
        #[trigger] k.events[e],
    ) by {
        assert(0 <= p < d.plans.len());
        assert(contract_of(d, p as nat, u).events[e] == k.events[e]);
    }
    assert(unwritten_before(k, ev.args, j, a)) by {
        assert forall|e: int| 0 <= e < j implies writes_disjoint_from_fact(
            #[trigger] k.events[e],
            ev.args,
            a,
        ) by {
            assert(cards_apart(k.events[e], k.events[j])) by {
                reveal(first_on_cards);
            }
            lemma_elsewhere(d, q, ev.args, (k.events[e], k.events[j]), at.1);
        }
        reveal(unwritten_before);
    }
    lemma_back(k, ev, j, a);
}

// ---------------------------------------------------------------- As code
/// The event may touch no device `x` (`may_touch`).
fn check_leaves_device(e: &EventData, x: u64) -> (r: bool)
    ensures
        r ==> !may_touch(e.den(), DeviceId(x as nat)),
{
    proof {
        lemma_event_den(*e);
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|k: int| 0 <= k < l ==> (#[trigger] e.launches@[k]).device != x,
        decreases e.launches@.len() - l,
    {
        if e.launches[l].device == x {
            return false;
        }
        l += 1;
    }
    if e.launches.len() == 1 {
        if let Some(p) = e.launches[0].peer {
            if p == x {
                return false;
            }
        }
    }
    proof {
        assert forall|k: int| 0 <= k < e.den().launches.len() implies (
        #[trigger] e.den().launches[k]).device != DeviceId(x as nat) by {
            lemma_launch_den(e.launches@[k]);
            assert(e.launches@[k].device != x);
        }
        if e.launches@.len() == 1 {
            lemma_launch_den(e.launches@[0]);
        }
    }
    true
}

/// Two events are apart if the second may touch no card of a launch of the first, nor its peer's.
proof fn lemma_cards_apart(a: EventData, b: EventData)
    requires
        forall|k: int|
            0 <= k < a.launches@.len() ==> !may_touch(
                b.den(),
                DeviceId((#[trigger] a.launches@[k]).device as nat),
            ),
        a.launches@.len() == 1 ==> (a.launches@[0].peer matches Some(p) ==> !may_touch(
            b.den(),
            DeviceId(p as nat),
        )),
    ensures
        cards_apart(a.den(), b.den()),
{
    lemma_event_den(a);
    assert forall|x: DeviceId| !(#[trigger] may_touch(a.den(), x) && may_touch(b.den(), x)) by {
        if may_touch(a.den(), x) {
            if launched_on(a.den(), x) {
                let k = choose|k: int|
                    0 <= k < a.den().launches.len() && (#[trigger] a.den().launches[k]).device == x;
                lemma_launch_den(a.launches@[k]);
                assert(!may_touch(b.den(), DeviceId(a.launches@[k].device as nat)));
            } else {
                lemma_launch_den(a.launches@[0]);
            }
        }
    }
    reveal(cards_apart);
}

/// `cards_apart`, decided.
fn check_cards_apart(a: &EventData, b: &EventData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> cards_apart(a.den(), b.den()),
{
    proof {
        lemma_event_den(*a);
    }
    count(steps, 1);
    let mut l: usize = 0;
    while l < a.launches.len()
        invariant
            l <= a.launches@.len(),
            forall|k: int|
                0 <= k < l ==> !may_touch(
                    b.den(),
                    DeviceId((#[trigger] a.launches@[k]).device as nat),
                ),
        decreases a.launches@.len() - l,
    {
        if !check_leaves_device(b, a.launches[l].device) {
            return false;
        }
        l += 1;
    }
    if a.launches.len() == 1 {
        if let Some(p) = a.launches[0].peer {
            if !check_leaves_device(b, p) {
                return false;
            }
        }
    }
    proof {
        lemma_cards_apart(*a, *b);
    }
    true
}

/// `first_on_cards`, decided.
fn check_first_on_cards(k: &ContractData, j: usize, steps: &mut u64) -> (r: bool)
    requires
        j < k.events@.len(),
    ensures
        r ==> first_on_cards(k.den(), j as int),
{
    let mut e: usize = 0;
    while e < j
        invariant
            e <= j < k.events@.len(),
            forall|i: int|
                0 <= i < e ==> cards_apart(
                    (#[trigger] k.events@[i]).den(),
                    k.events@[j as int].den(),
                ),
        decreases j - e,
    {
        if !check_cards_apart(&k.events[e], &k.events[j], steps) {
            return false;
        }
        e += 1;
    }
    proof {
        reveal(ContractData::den);
        assert forall|i: int| 0 <= i < j implies cards_apart(
            #[trigger] k.den().events[i],
            k.den().events[j as int],
        ) by {
            assert(k.den().events[i] == k.events@[i].den());
        }
        reveal(first_on_cards);
    }
    true
}

/// **The facts of the unit's later events that hold where it starts**: of each event after the
/// first that is the first on its cards. None of a unit of one event.
pub fn later_facts(k: &ContractData, steps: &mut u64) -> (r: Vec<AssertData>)
    ensures
        of_first_events(k.den(), asserts_den(r@)),
{
    let mut r: Vec<AssertData> = Vec::new();
    proof {
        reveal(of_first_events);
    }
    let mut j: usize = 1;
    while j < k.events.len()
        invariant
            of_first_events(k.den(), asserts_den(r@)),
        decreases k.events@.len() - j,
    {
        if check_first_on_cards(k, j, steps) {
            let e = &k.events[j];
            let mut i: usize = 0;
            while i < e.int_pre.len()
                invariant
                    0 <= j < k.events@.len() && *e == k.events@[j as int] && i <= e.int_pre@.len(),
                    first_on_cards(k.den(), j as int),
                    of_first_events(k.den(), asserts_den(r@)),
                decreases e.int_pre@.len() - i,
            {
                if let Some(a) = copy_fact(&e.int_pre[i]) {
                    let ghost was = r@;
                    r.push(a);
                    proof {
                        lemma_one_more(*k, was, a, (j as int, i as int));
                    }
                }
                i += 1;
            }
        }
        j += 1;
    }
    r
}

proof fn lemma_one_more(k: ContractData, was: Seq<AssertData>, a: AssertData, at: (int, int))
    requires
        of_first_events(k.den(), asserts_den(was)) && first_on_cards(k.den(), at.0),
        0 <= at.0 < k.events@.len() && 0 <= at.1 < k.events@[at.0].int_pre@.len(),
        a.den() == k.events@[at.0].int_pre@[at.1].den(),
    ensures
        of_first_events(k.den(), asserts_den(was.push(a))),
{
    let (kd, fs) = (k.den(), asserts_den(was.push(a)));
    assert(kd.events.len() == k.events@.len() && kd.events[at.0] == k.events@[at.0].den()) by {
        reveal(ContractData::den);
    }
    assert(kd.events[at.0].int_pre.len() == k.events@[at.0].int_pre@.len()
        && kd.events[at.0].int_pre[at.1] == a.den()) by {
        reveal(EventData::den);
    }
    reveal(of_first_events);
    assert forall|x: int| 0 <= x < fs.len() implies asks_first(kd, #[trigger] fs[x]) by {
        if x < was.len() {
            assert(fs[x] == asserts_den(was)[x]);
        } else {
            reveal(asks_first);
            assert(kd.events[at.0].int_pre[at.1] == fs[x]);
        }
    }
}

} // verus!
