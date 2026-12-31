//! **Where the bytes of a record's events lie on the host**, worked out once for each plan when it
//! is opened (`plan_sources`), beside `events_of`. It gives the one host buffer that each host unit
//! reads, and the events that take a staging slot or an outbox, in the order in which a record
//! hands them out. `lengths` gives how long those are at a record's parameters, before the record
//! has any address.
//!
//! Each entry fact of the load plan states a weight in a host buffer, and host units read it from
//! there. A host buffer that a unit reads and no fact states is an input: a record's inbox, or the
//! zeros of a table block. A host unit that reads no host buffer, or two, is refused by name.
use crate::runner::copy_ranges::copy_ranges;
use coral_runtime_plugin::plugin::backend::{PackIn, InvocationFrame};
use super::*;

pub use refused::{HostSource, SourceRefused};

verus! {

/// The host sources of a plan's events, and what a record hands out for its copies.
pub struct PlanSources {
    /// For each event, what it reads on the host.
    pub of: Vec<HostSource>,
    /// The uploads that read a staging slot, by index into the events, in order: each takes one
    /// slot.
    pub slots: Vec<usize>,
    /// The readbacks, by index into the events, in order: each takes one outbox.
    pub outboxes: Vec<usize>,
    /// The host buffers that a host unit reads and no entry fact states, each once: the record's
    /// inputs.
    pub inputs: Vec<u64>,
}

/// Event `ev` of plan `q` reads host buffer `b` and no other host buffer.
pub closed spec fn reads_host(d: DeploymentData, q: int, ev: PlanEvent, b: u64) -> bool {
    let f = d.plans@[q].frame;
    host_buffer(d, f, b) && only_host_buffer(
        d,
        f,
        event_data(d, q, ev.unit as int, ev.local as int).reads@,
        b,
    )
}

/// `s` is where event `ev` reads: a host unit reads its one host buffer, an entry fact's or an
/// input; any other event reads nothing. `bufs[x]` is the buffer of entry fact `x`.
pub closed spec fn source_ok(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    inputs: Seq<u64>,
    ev: PlanEvent,
    s: HostSource,
) -> bool {
    match ev.doing {
        Doing::Host { .. } => s matches HostSource::Host { buffer } && reads_host(d, q, ev, buffer)
            && (bufs.contains(buffer) || inputs.contains(buffer)),
        _ => s is Nothing,
    }
}

/// Event `ev` takes an outbox (with `read`), as a readback does, or a staging slot (without), as an
/// upload that a fill feeds does.
pub closed spec fn takes(ev: PlanEvent, read: bool) -> bool {
    if read {
        ev.doing is Read
    } else {
        ev.doing matches Doing::Upload { from: UploadFrom::Unit { .. }, .. }
    }
}

/// The events among the first `n` that take an outbox or a slot, in order.
pub closed spec fn taking(evs: Seq<PlanEvent>, n: int, read: bool) -> Seq<usize>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else if takes(evs[n - 1], read) {
        taking(evs, n - 1, read).push((n - 1) as usize)
    } else {
        taking(evs, n - 1, read)
    }
}

/// **`ls` says where each event of `evs` reads and which events take a slot or an outbox**, and no
/// entry fact's buffer is among its inputs.
pub closed spec fn sources_match(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    evs: Seq<PlanEvent>,
    ls: PlanSources,
) -> bool {
    &&& ls.of@.len() == evs.len()
    &&& forall|k: int|
        0 <= k < evs.len() ==> source_ok(d, q, bufs, ls.inputs@, #[trigger] evs[k], ls.of@[k])
    &&& ls.slots@ == taking(evs, evs.len() as int, false)
    &&& ls.outboxes@ == taking(evs, evs.len() as int, true)
    &&& forall|i: int| 0 <= i < ls.inputs@.len() ==> !bufs.contains(#[trigger] ls.inputs@[i])
}

/// The host buffer that a unit reads is one of the plan's frame, on a host.
pub proof fn lemma_host_source(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    evs: Seq<PlanEvent>,
    ls: PlanSources,
    k: int,
    b: u64,
)
    requires
        sources_match(d, q, bufs, evs, ls),
        0 <= k < evs.len(),
        ls.of@[k] == (HostSource::Host { buffer: b }),
    ensures
        ({
            let f = d.plans@[q].frame;
            let a = f.buffers@[b as int].alloc;
            &&& b < f.buffers@.len() && a < f.allocs@.len() && f.allocs@[a as int].device
                < d.devices@.len()
            &&& d.devices@[f.allocs@[a as int].device as int].kind is Host
        }),
{
    assert(source_ok(d, q, bufs, ls.inputs@, evs[k], ls.of@[k]));
}

/// `taking` lists the events that take, each once.
proof fn lemma_taking_all(evs: Seq<PlanEvent>, n: int, read: bool)
    requires
        0 <= n <= evs.len() <= usize::MAX,
    ensures
        forall|i: int|
            0 <= i < taking(evs, n, read).len() ==> (#[trigger] taking(evs, n, read)[i]) < n
                && takes(evs[taking(evs, n, read)[i] as int], read),
        forall|k: int|
            0 <= k < n && takes(#[trigger] evs[k], read) ==> taking(evs, n, read).contains(
                k as usize,
            ),
    decreases n,
{
    if n > 0 {
        lemma_taking_all(evs, n - 1, read);
        let (a, b) = (taking(evs, n - 1, read), taking(evs, n, read));
        assert forall|k: int| 0 <= k < n && takes(#[trigger] evs[k], read) implies b.contains(
            k as usize,
        ) by {
            if k == n - 1 {
                assert(b[a.len() as int] == k as usize);
            } else {
                let i = choose|i: int| 0 <= i < a.len() && a[i] == k as usize;
                assert(b[i] == k as usize);
            }
        }
    }
}

/// **The slots and the outboxes that a plan's events take**, for readers outside this module: the
/// slots are the uploads and the outboxes the readbacks, by index into the events, and none is left
/// out. An upload that no fill feeds takes none: it reads what a copy left in a kept slot
/// (`pairs_ok`: only in a list of copies alone).
pub proof fn lemma_sources_take(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    evs: Seq<PlanEvent>,
    ls: PlanSources,
)
    requires
        sources_match(d, q, bufs, evs, ls) && pairs_ok(evs),
        evs.len() <= usize::MAX,
    ensures
        forall|i: int|
            0 <= i < ls.slots@.len() ==> (#[trigger] ls.slots@[i]) < evs.len()
                && evs[ls.slots@[i] as int].doing is Upload,
        forall|i: int|
            0 <= i < ls.outboxes@.len() ==> (#[trigger] ls.outboxes@[i]) < evs.len()
                && evs[ls.outboxes@[i] as int].doing is Read,
        forall|k: int|
            0 <= k < evs.len() && ((#[trigger] evs[k]).doing matches Doing::Upload { from, .. }
                && from is Unit) ==> ls.slots@.contains(k as usize),
        // Every upload of a served plan is fed, so each takes a slot.
        forall|k: int, h: int|
            0 <= k < evs.len() && (#[trigger] evs[k]).doing is Upload && 0 <= h < evs.len() && ((
            #[trigger] evs[h]).doing is Host || evs[h].doing is Launch) ==> ls.slots@.contains(
                k as usize,
            ),
        forall|k: int|
            0 <= k < evs.len() && (#[trigger] evs[k]).doing is Read ==> ls.outboxes@.contains(
                k as usize,
            ),
{
    lemma_taking_all(evs, evs.len() as int, false);
    lemma_taking_all(evs, evs.len() as int, true);
    assert forall|k: int|
        0 <= k < evs.len() && ((#[trigger] evs[k]).doing matches Doing::Upload { from, .. }
            && from is Unit) implies ls.slots@.contains(k as usize) by {
        assert(takes(evs[k], false));
    }
}

/// `b` is in the list.
fn listed_in(bufs: &[u64], b: u64) -> (r: bool)
    ensures
        r == bufs@.contains(b),
{
    let mut i: usize = 0;
    while i < bufs.len()
        invariant
            i <= bufs@.len(),
            forall|j: int| 0 <= j < i ==> bufs@[j] != b,
        decreases bufs@.len() - i,
    {
        if bufs[i] == b {
            return true;
        }
        i += 1;
    }
    false
}

/// The event of the plan that entry `ev` is.
fn read_event_data<'a>(d: &'a DeploymentData, q: usize, ev: &PlanEvent) -> (r: &'a EventData)
    requires
        q < d.plans@.len(),
        entry_ok(*d, q as int, *ev),
    ensures
        *r == event_data(*d, q as int, ev.unit as int, ev.local as int),
{
    let c = d.plans[q].units[ev.unit].contract.0;
    let listed = d.contracts.len();
    assert(c < listed && c as usize == c);
    &d.contracts[c as usize].events[ev.local]
}

/// What host unit event `ev` reads.
fn unit_source(d: &DeploymentData, q: usize, ev: &PlanEvent) -> (r: Result<u64, SourceRefused>)
    requires
        q < d.plans@.len(),
        entry_ok(*d, q as int, *ev),
    ensures
        r matches Ok(b) ==> reads_host(*d, q as int, *ev, b),
{
    match one_host_buffer(d, &d.plans[q].frame, read_event_data(d, q, ev).reads.as_slice()) {
        Ok(Some(b)) => Ok(b),
        Ok(None) => Err(SourceRefused::ReadsNothing { unit: ev.unit, local: ev.local }),
        Err(()) => Err(SourceRefused::ReadsTwo { unit: ev.unit, local: ev.local }),
    }
}

/// The lists as far as the first `k` events go.
#[verifier::opaque]
spec fn sources_listed_below(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    evs: Seq<PlanEvent>,
    ls: PlanSources,
    k: int,
) -> bool {
    &&& ls.of@.len() == k
    &&& forall|i: int|
        0 <= i < k ==> source_ok(d, q, bufs, ls.inputs@, #[trigger] evs[i], ls.of@[i])
    &&& ls.slots@ == taking(evs, k, false)
    &&& ls.outboxes@ == taking(evs, k, true)
    &&& forall|i: int| 0 <= i < ls.inputs@.len() ==> !bufs.contains(#[trigger] ls.inputs@[i])
}

/// Adding the next event with its source, and more inputs, keeps the sources before it.
proof fn lemma_one_source(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    evs: Seq<PlanEvent>,
    a: PlanSources,
    b: PlanSources,
    s: HostSource,
)
    requires
        a.of@.len() < evs.len(),
        sources_listed_below(d, q, bufs, evs, a, a.of@.len() as int),
        a.inputs@.is_prefix_of(b.inputs@),
        b.of@ == a.of@.push(s),
        source_ok(d, q, bufs, b.inputs@, evs[a.of@.len() as int], s),
        b.slots@ == if takes(evs[a.of@.len() as int], false) {
            a.slots@.push(a.of@.len() as usize)
        } else {
            a.slots@
        },
        b.outboxes@ == if takes(evs[a.of@.len() as int], true) {
            a.outboxes@.push(a.of@.len() as usize)
        } else {
            a.outboxes@
        },
        forall|i: int| 0 <= i < b.inputs@.len() ==> !bufs.contains(#[trigger] b.inputs@[i]),
    ensures
        sources_listed_below(d, q, bufs, evs, b, a.of@.len() as int + 1),
{
    let k = a.of@.len() as int;
    reveal(sources_listed_below);
    assert forall|i: int| 0 <= i < k + 1 implies source_ok(
        d,
        q,
        bufs,
        b.inputs@,
        #[trigger] evs[i],
        b.of@[i],
    ) by {
        if i < k {
            assert(b.of@[i] == a.of@[i]);
            lemma_more_sources(d, q, bufs, a.inputs@, b.inputs@, evs[i], a.of@[i]);
        }
    }
}

/// More inputs change no source.
proof fn lemma_more_sources(
    d: DeploymentData,
    q: int,
    bufs: Seq<u64>,
    a: Seq<u64>,
    b: Seq<u64>,
    ev: PlanEvent,
    s: HostSource,
)
    requires
        a.is_prefix_of(b),
        source_ok(d, q, bufs, a, ev, s),
    ensures
        source_ok(d, q, bufs, b, ev, s),
{
    if let HostSource::Host { buffer } = s {
        if a.contains(buffer) {
            let i = choose|i: int| 0 <= i < a.len() && a[i] == buffer;
            assert(b.subrange(0, a.len() as int)[i] == b[i]);
        }
    }
}

/// **Where each event of plan `q` reads on the host.** `evs` are the plan's events (`events_of`),
/// and `bufs[x]` is the host buffer in which its entry fact `x` states a weight: none for a plan
/// that loads nothing.
pub fn plan_sources(
    d: &DeploymentData,
    q: usize,
    host_reads: Ghost<Seq<PlanRead>>,
    evs: &[PlanEvent],
    bufs: &[u64],
) -> (r: Result<PlanSources, SourceRefused>)
    requires
        q < d.plans@.len(),
        events_match(*d, q as int, host_reads@, evs@),
    ensures
        r matches Ok(ls) ==> sources_match(*d, q as int, bufs@, evs@, ls),
{
    let mut ls = PlanSources {
        of: Vec::new(),
        slots: Vec::new(),
        outboxes: Vec::new(),
        inputs: Vec::new(),
    };
    proof {
        reveal(sources_listed_below);
    }
    let mut k: usize = 0;
    while k < evs.len()
        invariant
            q < d.plans@.len(),
            events_match(*d, q as int, host_reads@, evs@),
            k <= evs@.len(),
            sources_listed_below(*d, q as int, bufs@, evs@, ls, k as int),
        decreases evs@.len() - k,
    {
        assert(entry_ok(*d, q as int, evs@[k as int]));
        add_source(d, q, bufs, evs, &mut ls, k)?;
        k += 1;
    }
    proof {
        reveal(sources_listed_below);
    }
    Ok(ls)
}

/// Adds event `k`.
fn add_source(
    d: &DeploymentData,
    q: usize,
    bufs: &[u64],
    evs: &[PlanEvent],
    ls: &mut PlanSources,
    k: usize,
) -> (r: Result<(), SourceRefused>)
    requires
        q < d.plans@.len(),
        k < evs@.len(),
        entry_ok(*d, q as int, evs@[k as int]),
        sources_listed_below(*d, q as int, bufs@, evs@, *old(ls), k as int),
    ensures
        r is Ok ==> sources_listed_below(*d, q as int, bufs@, evs@, *final(ls), k + 1),
{
    let ghost before = *ls;
    let ev = &evs[k];
    proof {
        reveal(sources_listed_below);
    }
    let s = match ev.doing {
        Doing::Host { .. } => {
            let buffer = unit_source(d, q, ev)?;
            if !listed_in(bufs, buffer) && !listed_in(ls.inputs.as_slice(), buffer) {
                ls.inputs.push(buffer);
                assert(ls.inputs@[ls.inputs@.len() - 1] == buffer);
            }
            HostSource::Host { buffer }
        },
        Doing::Upload { from: UploadFrom::Unit { .. }, .. } => {
            ls.slots.push(k);
            HostSource::Nothing
        },
        Doing::Read { .. } => {
            ls.outboxes.push(k);
            HostSource::Nothing
        },
        _ => HostSource::Nothing,
    };
    ls.of.push(s);
    proof {
        lemma_one_source(*d, q as int, bufs@, evs@, before, *ls, s);
    }
    Ok(())
}

/// How long the slots and the outboxes of one record are.
pub struct SlotLengths {
    /// The bytes of each staging slot, in the order of `PlanSources::slots`.
    pub slots: Vec<u64>,
    /// The bytes of each outbox, in the order of `PlanSources::outboxes`.
    pub outboxes: Vec<u64>,
}

/// **How long a record's slots and outboxes are**, at its parameters `params`: the bytes that each
/// upload or readback moves. A record takes them before its frame has their addresses, and a copy's
/// length asks no address, so the copies are resolved with every buffer at one stand-in base. An
/// `Err` names an event with no copy at these parameters.
pub fn lengths(
    d: &DeploymentData,
    q: usize,
    host_reads: Ghost<Seq<PlanRead>>,
    evs: &[PlanEvent],
    from: &PlanSources,
    params: &[(u64, i64)],
) -> (r: Result<SlotLengths, usize>)
    requires
        q < d.plans@.len(),
        events_match(*d, q as int, host_reads@, evs@),
    ensures
        r matches Ok(n) ==> n.slots@.len() == from.slots@.len() && n.outboxes@.len()
            == from.outboxes@.len(),
{
    let frame = stand_in(&d.plans[q].frame, params);
    let slots = copy_lengths(d, q, host_reads, evs, from.slots.as_slice(), &frame)?;
    let outboxes = copy_lengths(d, q, host_reads, evs, from.outboxes.as_slice(), &frame)?;
    Ok(SlotLengths { slots, outboxes })
}

/// The first byte of every buffer in `stand_in`.
const STAND_IN: u64 = 0x100_0000_0000;

/// The record frame with these parameters and with every buffer of the frame at `STAND_IN` on its
/// device or host.
fn stand_in(f: &FrameData, params: &[(u64, i64)]) -> InvocationFrame {
    let mut bases: Vec<(u64, u64, u64)> = Vec::with_capacity(f.buffers.len());
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            b <= f.buffers@.len(),
        decreases f.buffers@.len() - b,
    {
        let a = f.buffers[b].alloc;
        if a < f.allocs.len() as u64 {
            bases.push((b as u64, f.allocs[a as usize].device, STAND_IN));
        }
        b += 1;
    }
    let mut ps: Vec<(u64, i64)> = Vec::with_capacity(params.len());
    ps.extend_from_slice(params);
    InvocationFrame { bases, params: ps }
}

/// The bytes that each copy of `at` moves at `frame`.
fn copy_lengths(
    d: &DeploymentData,
    q: usize,
    host_reads: Ghost<Seq<PlanRead>>,
    evs: &[PlanEvent],
    at: &[usize],
    frame: &InvocationFrame,
) -> (r: Result<Vec<u64>, usize>)
    requires
        q < d.plans@.len(),
        events_match(*d, q as int, host_reads@, evs@),
    ensures
        r matches Ok(n) ==> n@.len() == at@.len(),
{
    let mut n: Vec<u64> = Vec::with_capacity(at.len());
    let mut i: usize = 0;
    while i < at.len()
        invariant
            q < d.plans@.len(),
            events_match(*d, q as int, host_reads@, evs@),
            i <= at@.len(),
            n@.len() == i,
        decreases at@.len() - i,
    {
        let k = at[i];
        if k >= evs.len() {
            return Err(k);
        }
        assert(entry_ok(*d, q as int, evs@[k as int]));
        let e = read_event_data(d, q, &evs[k]);
        let dev = match evs[k].owner {
            PlanOwner::Device(x) => x,
            PlanOwner::Host(x) => x,
        };
        match copy_ranges(&PackIn { launches: e.launches.as_slice(), frame }, dev) {
            Some((_, to)) => n.push(to.length()),
            None => return Err(k),
        }
        i += 1;
    }
    Ok(n)
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them.
mod refused {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// What an event reads on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostSource {
    /// Nothing, or the slot that an upload copies from: `PlanSources::slots` lists those that a
    /// fill left.
    Nothing,
    /// Host buffer `buffer`: an entry fact's, or an input.
    Host {
        /// The host buffer.
        buffer: u64,
    },
}

/// Why the sources of a plan were refused; each names the unit and the event.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceRefused {
    /// A host unit reads no host buffer.
    ReadsNothing {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A host unit reads two host buffers.
    ReadsTwo {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
}

} // verus!
}
