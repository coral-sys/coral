//! The communicator clauses of the core's `event_launches_ok`, and its "at least one launch": a
//! collective (launches on more than one device) names one communicator on every launch, and an
//! event on one device names none. A collective also reads and writes on the device of each of its
//! launches: a broadcast's or a send's part that only gives or only takes could finish before the
//! others have started, which the core's rules for collectives do not cover.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// An event with no launch: nothing would run it.
pub fn no_launch() -> &'static str {
    "an event has no launch"
}

/// A collective's launches do not all name one communicator (`values` = event, launch).
pub fn comm_split() -> &'static str {
    "the launches of an event on several devices do not all name one communicator"
}

/// A launch of an event on one device names a communicator (`values` = event, launch).
pub fn comm_stray() -> &'static str {
    "a launch of an event on one device names a communicator"
}

/// A launch of a collective reads nothing, or writes nothing, on its own device (`values` = event,
/// launch).
pub fn one_way() -> &'static str {
    "a launch of an event on several devices has nothing to read or nothing to write on its device"
}

/// A launch's device and communicator, denoted.
pub(crate) proof fn lemma_launch_comm(l: LaunchData)
    ensures
        l.den().device == DeviceId(l.device as nat),
        l.den().comm == (match l.comm {
            Some(c) => Some(CommId(c as nat)),
            None => None,
        }),
{
    reveal(LaunchData::den);
}

proof fn lemma_launches_den(e: EventData)
    ensures
        e.den().launches.len() == e.launches@.len(),
        forall|i: int|
            0 <= i < e.launches@.len() ==> #[trigger] e.den().launches[i] == e.launches@[i].den(),
{
    reveal(EventData::den);
}

/// The device of buffer `b`, if the frame has the buffer and its allocation.
pub fn device_of(f: &FrameData, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(dev) ==> buffer_device(f.den(), BufferId(b as nat)) == DeviceId(dev as nat),
{
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].alloc >= f.allocs.len() as u64 {
        return None;
    }
    let a = f.buffers[b as usize].alloc;
    proof {
        reveal(FrameData::den);
        assert(f.den().buffers[BufferId(b as nat)] == f.buffers@[b as int].den());
        assert(f.den().allocs[AllocId(a as nat)] == f.allocs@[a as int].den());
    }
    Some(f.allocs[a as usize].device)
}

/// Some cell of `cs` is in a buffer on device `dev`: the buffer.
fn cell_on(f: &FrameData, cs: &Vec<CellData>, dev: u64, steps: &mut u64) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> cells_in(cells_den(cs@), BufferId(b as nat)) && buffer_device(
            f.den(),
            BufferId(b as nat),
        ) == DeviceId(dev as nat),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
        decreases cs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let b = cs[i].buffer.0;
        if device_of(f, b) == Some(dev) {
            proof {
                assert(cells_den(cs@)[i as int] == cs@[i as int].den());
            }
            return Some(b);
        }
        i += 1;
    }
    None
}

/// Some view of `vs` reads a buffer on device `dev`.
fn reads_on(f: &FrameData, vs: &Vec<ViewData>, dev: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> exists|v: int, b: BufferId|
            0 <= v < views_den(vs@).len() && #[trigger] view_touches(views_den(vs@)[v], b)
                && buffer_device(f.den(), b) == DeviceId(dev as nat),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
        decreases vs@.len() - i,
    {
        if let Some(b) = cell_on(f, &vs[i].cells, dev, steps) {
            proof {
                reveal(ViewData::den);
                assert(views_den(vs@)[i as int] == vs@[i as int].den());
                assert(view_touches(views_den(vs@)[i as int], BufferId(b as nat)));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Some view of `vs` stores into a buffer on device `dev`.
fn writes_on(f: &FrameData, vs: &Vec<ViewData>, dev: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> exists|v: int, b: BufferId|
            0 <= v < views_den(vs@).len() && #[trigger] cells_in(views_den(vs@)[v].write_units, b)
                && buffer_device(f.den(), b) == DeviceId(dev as nat),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
        decreases vs@.len() - i,
    {
        if let Some(b) = cell_on(f, &vs[i].write_units, dev, steps) {
            proof {
                reveal(ViewData::den);
                assert(views_den(vs@)[i as int] == vs@[i as int].den());
                assert(cells_in(views_den(vs@)[i as int].write_units, BufferId(b as nat)));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Event `e` reads and writes on the device of each of its launches; `Err` names the first launch
/// where it does not.
fn check_two_way(f: &FrameData, e: &EventData, steps: &mut u64) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> forall|l: int|
            0 <= l < e.den().launches.len() ==> #[trigger] reads_and_writes_on(
                f.den(),
                e.den(),
                e.den().launches[l].device,
            ),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|x: int|
                0 <= x < l ==> reads_and_writes_on(
                    f.den(),
                    e.den(),
                    DeviceId((#[trigger] e.launches@[x]).device as nat),
                ),
        decreases e.launches@.len() - l,
    {
        let dev = e.launches[l].device;
        if !reads_on(f, &e.reads, dev, steps) || !writes_on(f, &e.writes, dev, steps) {
            return Err(l as u64);
        }
        proof {
            let (d, on) = (e.den(), DeviceId(dev as nat));
            assert(d.reads == views_den(e.reads@) && d.writes == views_den(e.writes@)) by {
                reveal(EventData::den);
            }
            assert(reads_and_writes_on(f.den(), d, on)) by {
                reveal(reads_and_writes_on);
            }
        }
        l += 1;
    }
    proof {
        lemma_launches_den(*e);
        assert forall|x: int|
            0 <= x < e.den().launches.len() implies #[trigger] reads_and_writes_on(
            f.den(),
            e.den(),
            e.den().launches[x].device,
        ) by {
            lemma_launch_comm(e.launches@[x]);
        }
    }
    Ok(())
}

/// Event `e` has a launch, and what the core's `event_launches_ok` asks of a collective and of any
/// other event holds; `Err((cause, launch))` names the first launch that breaks a clause.
pub fn check_comm(f: &FrameData, e: &EventData, steps: &mut u64) -> (r: Result<
    (),
    (&'static str, u64),
>)
    ensures
        r is Ok ==> e.den().launches.len() > 0,
        r is Ok && launches_span_devices(e.den()) ==> e.den().launches[0].comm is Some && forall|
            l: int,
        |
            0 <= l < e.den().launches.len() ==> (#[trigger] e.den().launches[l]).comm
                == e.den().launches[0].comm,
        r is Ok && launches_span_devices(e.den()) ==> forall|l: int|
            0 <= l < e.den().launches.len() ==> #[trigger] reads_and_writes_on(
                f.den(),
                e.den(),
                e.den().launches[l].device,
            ),
        r is Ok && !launches_span_devices(e.den()) ==> forall|l: int|
            0 <= l < e.den().launches.len() ==> (#[trigger] e.den().launches[l]).comm is None,
{
    let ls = &e.launches;
    let n = ls.len();
    if n == 0 {
        return Err((no_launch(), 0));
    }
    proof {
        lemma_launches_den(*e);
        lemma_launch_comm(ls@[0]);
    }
    let dev0 = ls[0].device;
    let mut spans: Option<usize> = None;
    let mut l: usize = 0;
    while l < n
        invariant
            n == ls@.len(),
            n > 0,
            dev0 == ls@[0].device,
            l <= n,
            spans matches Some(w) ==> w < n && ls@[w as int].device != dev0,
            spans is None ==> forall|x: int| 0 <= x < l ==> (#[trigger] ls@[x]).device == dev0,
        decreases n - l,
    {
        *steps = steps.saturating_add(1);
        if spans.is_none() && ls[l].device != dev0 {
            spans = Some(l);
        }
        l += 1;
    }
    let c0 = ls[0].comm;
    let mut l: usize = 0;
    while l < n
        invariant
            n == ls@.len(),
            c0 == ls@[0].comm,
            n > 0,
            l <= n,
            spans is Some && l > 0 ==> c0 is Some,
            spans is Some ==> forall|x: int| 0 <= x < l ==> (#[trigger] ls@[x]).comm == c0,
            spans is None ==> forall|x: int| 0 <= x < l ==> (#[trigger] ls@[x]).comm is None,
        decreases n - l,
    {
        *steps = steps.saturating_add(1);
        match spans {
            Some(_) => {
                if c0.is_none() || ls[l].comm != c0 {
                    return Err((comm_split(), l as u64));
                }
            },
            None => {
                if ls[l].comm.is_some() {
                    return Err((comm_stray(), l as u64));
                }
            },
        }
        l += 1;
    }
    if spans.is_some() {
        if let Err(l) = check_two_way(f, e, steps) {
            return Err((one_way(), l));
        }
    }
    proof {
        let d = e.den();
        lemma_launches_den(*e);
        reveal(launches_span_devices);
        match spans {
            Some(w) => {
                lemma_launch_comm(ls@[w as int]);
                assert(d.launches[w as int].device != d.launches[0].device);
                assert forall|x: int| 0 <= x < d.launches.len() implies (
                #[trigger] d.launches[x]).comm == d.launches[0].comm by {
                    lemma_launch_comm(ls@[x]);
                }
            },
            None => {
                assert forall|x: int, y: int|
                    0 <= x < d.launches.len() && 0 <= y
                        < d.launches.len() implies #[trigger] d.launches[x].device
                    == #[trigger] d.launches[y].device by {
                    lemma_launch_comm(ls@[x]);
                    lemma_launch_comm(ls@[y]);
                }
                assert forall|x: int| 0 <= x < d.launches.len() implies (
                #[trigger] d.launches[x]).comm is None by {
                    lemma_launch_comm(ls@[x]);
                }
            },
        }
    }
    Ok(())
}

} // verus!
