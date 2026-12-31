//! **The staging bytes of a plan, a device**: the host memory that the uploads to one device copy
//! from, all of it alive at once in one record (`staging_bytes`). The load plan is the one that
//! matters: it has a slot for every weight.
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_analysis::frame_sizes::frame_sizes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::frame_sizes::{sizes_of, FrameSizes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Args;
use vstd::prelude::*;

verus! {

/// Launch `l` copies from allocation `a` of frame `f` to device `x`: it runs on `x`, its peer is a
/// host, and its first argument, a copy's source, points into a buffer of `a`, which lies on that
/// host.
pub closed spec fn copies_from(
    ds: Seq<DeviceData>,
    f: FrameData,
    l: LaunchData,
    x: u64,
    a: int,
) -> bool {
    &&& l.device == x && l.args@.len() > 0
    &&& l.peer matches Some(h) && h < ds.len() && ds[h as int].kind is Host && f.allocs@[a].device
        == h
    &&& l.args@[0] matches ArgData::Ptr { buffer, .. } && buffer.0 < f.buffers@.len()
        && f.buffers@[buffer.0 as int].alloc == a
}

/// Launch `l` of event `j` of the contract that unit `u` of plan `q` runs copies from allocation
/// `a` to device `x`.
pub closed spec fn staged_by(
    d: DeploymentData,
    q: int,
    x: u64,
    a: int,
    at: (int, int, int),
) -> bool {
    let (u, j, l) = at;
    let p = d.plans@[q];
    &&& 0 <= u < p.units@.len() && p.units@[u].contract.0 < d.contracts@.len()
    &&& 0 <= j < d.contracts@[p.units@[u].contract.0 as int].events@.len()
    &&& 0 <= l < d.contracts@[p.units@[u].contract.0 as int].events@[j].launches@.len()
    &&& copies_from(
        d.devices@,
        p.frame,
        d.contracts@[p.units@[u].contract.0 as int].events@[j].launches@[l],
        x,
        a,
    )
}

/// Allocation `a` of plan `q` is staging memory of device `x`: some copy to `x` reads it.
pub closed spec fn staged(d: DeploymentData, q: int, x: u64, a: int) -> bool {
    exists|at: (int, int, int)| #[trigger] staged_by(d, q, x, a, at)
}

/// The bytes of device `x`'s staging memory among the first `n` allocations, for allocation sizes
/// `sizes`.
#[verifier::opaque]
pub closed spec fn staged_bytes(d: DeploymentData, q: int, x: u64, sizes: Seq<i64>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        staged_bytes(d, q, x, sizes, (n - 1) as nat) + if staged(d, q, x, n - 1) {
            sizes[n - 1] as int
        } else {
            0
        }
    }
}

/// Plan `q`'s copies to device `x` read `total` bytes of host memory at the integer arguments
/// `ints`, each allocation once.
#[verifier::opaque]
pub closed spec fn stages_bytes(
    d: DeploymentData,
    q: int,
    ints: Seq<i64>,
    x: u64,
    total: int,
) -> bool {
    let f = d.plans@[q].frame;
    exists|s: FrameSizes| #[trigger]
        s.alloc_bytes@.len() == f.allocs@.len() && total == staged_bytes(
            d,
            q,
            x,
            s.alloc_bytes@,
            f.allocs@.len(),
        ) && forall|args: Args| args.ints == ints_den(ints) ==> #[trigger] sizes_of(f, args, s)
}

/// The allocation that launch `l` copies from to device `x`, if it is such a copy.
fn source_of(ds: &[DeviceData], f: &FrameData, l: &LaunchData, x: u64) -> (r: Option<u64>)
    ensures
        r matches Some(a) ==> a < f.allocs@.len() && copies_from(ds@, *f, *l, x, a as int),
        forall|a: int| #[trigger]
            copies_from(ds@, *f, *l, x, a) && 0 <= a < f.allocs@.len() ==> (r matches Some(b) && a
                == b),
{
    if l.device != x || l.args.is_empty() {
        return None;
    }
    let h = l.peer?;
    if h >= ds.len() as u64 || !matches!(ds[h as usize].kind, DeviceKindData::Host) {
        return None;
    }
    let b = match &l.args[0] {
        ArgData::Ptr { buffer, .. } => buffer.0,
        _ => return None,
    };
    if b >= f.buffers.len() as u64 {
        return None;
    }
    let a = f.buffers[b as usize].alloc;
    if a >= f.allocs.len() as u64 || f.allocs[a as usize].device != h {
        return None;
    }
    Some(a)
}

/// Some launch of the units before `u`, of the events before `j` of unit `u`, or of its launches
/// before `l`, copies from allocation `a` to device `x`.
spec fn staged_before(d: DeploymentData, q: int, x: u64, a: int, to: (int, int, int)) -> bool {
    exists|at: (int, int, int)| #[trigger]
        staged_by(d, q, x, a, at) && (at.0 < to.0 || (at.0 == to.0 && (at.1 < to.1 || (at.1 == to.1
            && at.2 < to.2))))
}

/// The allocations marked in `m` are those that a launch before `to` copies from.
spec fn marked(d: DeploymentData, q: int, x: u64, m: Seq<bool>, to: (int, int, int)) -> bool {
    &&& m.len() == d.plans@[q].frame.allocs@.len()
    &&& forall|a: int| 0 <= a < m.len() ==> #[trigger] m[a] == staged_before(d, q, x, a, to)
}

/// One more launch, `to`: it copies from `a` or a launch before it does.
proof fn lemma_next_launch(d: DeploymentData, q: int, x: u64, a: int, to: (int, int, int))
    ensures
        staged_before(d, q, x, a, (to.0, to.1, to.2 + 1)) == (staged_before(d, q, x, a, to)
            || staged_by(d, q, x, a, to)),
{
    let next = (to.0, to.1, to.2 + 1);
    if staged_before(d, q, x, a, next) && !staged_by(d, q, x, a, to) {
        let at = choose|at: (int, int, int)| #[trigger]
            staged_by(d, q, x, a, at) && (at.0 < next.0 || (at.0 == next.0 && (at.1 < next.1 || (
            at.1 == next.1 && at.2 < next.2))));
        assert(at != to);
        assert(at.0 != to.0 || at.1 != to.1 || at.2 != to.2);
        assert(staged_before(d, q, x, a, to));
    }
    if staged_by(d, q, x, a, to) {
        assert(staged_before(d, q, x, a, next));
    }
}

/// After an event's last launch comes the next event.
proof fn lemma_next_event(d: DeploymentData, q: int, x: u64, m: Seq<bool>, to: (int, int, int))
    requires
        marked(d, q, x, m, to),
        to.2
            == d.contracts@[d.plans@[q].units@[to.0].contract.0 as int].events@[to.1].launches@.len(),
    ensures
        marked(d, q, x, m, (to.0, to.1 + 1, 0)),
{
}

/// After a unit's last event comes the next unit.
proof fn lemma_next_unit(d: DeploymentData, q: int, x: u64, m: Seq<bool>, u: int)
    requires
        marked(
            d,
            q,
            x,
            m,
            (u, d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() as int, 0),
        ),
    ensures
        marked(d, q, x, m, (u + 1, 0, 0)),
{
}

/// After the plan's last unit every launch was seen.
proof fn lemma_all_units(d: DeploymentData, q: int, x: u64, m: Seq<bool>)
    requires
        marked(d, q, x, m, (d.plans@[q].units@.len() as int, 0, 0)),
    ensures
        forall|a: int| 0 <= a < m.len() ==> #[trigger] m[a] == staged(d, q, x, a),
{
    assert forall|a: int| 0 <= a < m.len() implies #[trigger] m[a] == staged(d, q, x, a) by {
        if staged(d, q, x, a) {
            let at = choose|at: (int, int, int)| #[trigger] staged_by(d, q, x, a, at);
            assert(staged_by(d, q, x, a, at) && at.0 < d.plans@[q].units@.len());
        }
    }
}

/// Marks what the launches of an event copy from: event `at.1` of unit `at.0`.
fn mark_event(d: &DeploymentData, q: usize, x: u64, at: (usize, usize), m: &mut Vec<bool>)
    requires
        q < d.plans@.len(),
        at.0 < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[at.0 as int].contract.0 < d.contracts@.len(),
        at.1 < d.contracts@[d.plans@[q as int].units@[at.0 as int].contract.0 as int].events@.len(),
        marked(*d, q as int, x, old(m)@, (at.0 as int, at.1 as int, 0)),
    ensures
        marked(*d, q as int, x, final(m)@, (at.0 as int, at.1 + 1, 0)),
{
    let (u, j) = at;
    let f = &d.plans[q].frame;
    let listed = d.contracts.len();
    let c = d.plans[q].units[u].contract.0;
    assert(c < listed && c as usize == c);
    let ls = &d.contracts[c as usize].events[j].launches;
    let mut l: usize = 0;
    while l < ls.len()
        invariant
            q < d.plans@.len(),
            *f == d.plans@[q as int].frame,
            u < d.plans@[q as int].units@.len(),
            c == d.plans@[q as int].units@[u as int].contract.0 && c < d.contracts@.len(),
            j < d.contracts@[c as int].events@.len(),
            *ls == d.contracts@[c as int].events@[j as int].launches,
            l <= ls@.len(),
            marked(*d, q as int, x, m@, (u as int, j as int, l as int)),
        decreases ls@.len() - l,
    {
        let ghost before = m@;
        let source = source_of(d.devices.as_slice(), f, &ls[l], x);
        if let Some(a) = source {
            // The list's length, a machine word, bounds the place.
            let allocs = m.len();
            assert(a < allocs && a as usize == a);
            m.set(a as usize, true);
        }
        proof {
            let here = (u as int, j as int, l as int);
            let next = (u as int, j as int, l + 1);
            assert(next == (here.0, here.1, here.2 + 1));
            assert forall|a: int| 0 <= a < m@.len() implies #[trigger] m@[a] == staged_before(
                *d,
                q as int,
                x,
                a,
                next,
            ) by {
                let hit = staged_by(*d, q as int, x, a, here);
                assert(hit == copies_from(d.devices@, *f, ls@[l as int], x, a));
                assert(hit == (source matches Some(b) && a == b));
                assert(before[a] == staged_before(*d, q as int, x, a, here));
                assert(m@[a] == (before[a] || hit));
                lemma_next_launch(*d, q as int, x, a, here);
            }
        }
        l += 1;
    }
    proof {
        lemma_next_event(*d, q as int, x, m@, (u as int, j as int, l as int));
    }
}

/// Which allocations of plan `q` are staging memory of device `x`.
fn staged_allocs(d: &DeploymentData, q: usize, x: u64) -> (r: Option<Vec<bool>>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(m) ==> m@.len() == d.plans@[q as int].frame.allocs@.len() && forall|a: int|
            0 <= a < m@.len() ==> #[trigger] m@[a] == staged(*d, q as int, x, a),
{
    let p = &d.plans[q];
    let mut m: Vec<bool> = Vec::new();
    while m.len() < p.frame.allocs.len()
        invariant
            m@.len() <= p.frame.allocs@.len(),
            forall|a: int| 0 <= a < m@.len() ==> !#[trigger] m@[a],
        decreases p.frame.allocs@.len() - m@.len(),
    {
        m.push(false);
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            marked(*d, q as int, x, m@, (u as int, 0, 0)),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return None;
        }
        let events = d.contracts[c as usize].events.len();
        let mut j: usize = 0;
        while j < events
            invariant
                q < d.plans@.len(),
                *p == d.plans@[q as int],
                u < p.units@.len(),
                c == p.units@[u as int].contract.0 && c < d.contracts@.len(),
                events == d.contracts@[c as int].events@.len(),
                j <= events,
                marked(*d, q as int, x, m@, (u as int, j as int, 0)),
            decreases events - j,
        {
            mark_event(d, q, x, (u, j), &mut m);
            j += 1;
        }
        proof {
            lemma_next_unit(*d, q as int, x, m@, u as int);
        }
        u += 1;
    }
    proof {
        lemma_all_units(*d, q as int, x, m@);
    }
    Some(m)
}

/// **The staging bytes of device `x` in plan `q`** at its integer arguments `ints`: what the copies
/// to `x` read on the host, all alive in one record. `None` if a unit names no contract, or the
/// frame has no sizes at these arguments, or their sum passes 2^64.
pub fn staging_bytes(d: &DeploymentData, q: usize, ints: &[i64], x: u64) -> (r: Option<u64>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(total) ==> stages_bytes(*d, q as int, ints@, x, total as int),
{
    let f = &d.plans[q].frame;
    let s = match frame_sizes(f, ints) {
        Ok(s) => s,
        Err(_) => return None,
    };
    if s.alloc_bytes.len() != f.allocs.len() {
        return None;
    }
    let m = staged_allocs(d, q, x)?;
    let mut total: u64 = 0;
    let mut a: usize = 0;
    proof {
        reveal_with_fuel(staged_bytes, 1);
    }
    while a < m.len()
        invariant
            q < d.plans@.len(),
            m@.len() == s.alloc_bytes@.len(),
            forall|i: int| 0 <= i < m@.len() ==> #[trigger] m@[i] == staged(*d, q as int, x, i),
            a <= m@.len(),
            total == staged_bytes(*d, q as int, x, s.alloc_bytes@, a as nat),
        decreases m@.len() - a,
    {
        proof {
            reveal_with_fuel(staged_bytes, 2);
        }
        if m[a] {
            let bytes = s.alloc_bytes[a];
            if bytes < 0 {
                return None;
            }
            total = total.checked_add(bytes as u64)?;
        }
        a += 1;
    }
    proof {
        reveal(stages_bytes);
        assert(s.alloc_bytes@.len() == f.allocs@.len());
    }
    Some(total)
}

} // verus!
