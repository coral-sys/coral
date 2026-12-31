//! A copy's two ends lie on its two devices: one on the launch's device, the other on its peer, and
//! the two devices differ. The vendor's copy promise is about two separate memories; two ranges of
//! one device that overlap are not covered by it. Checked per plan, since a buffer's device is its
//! frame's.
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The device of buffer `b` in frame `f`, when `b` and its allocation are listed.
pub closed spec fn buffer_dev(f: FrameData, b: u64) -> Option<u64> {
    if b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len() {
        Some(f.allocs@[f.buffers@[b as int].alloc as int].device)
    } else {
        None
    }
}

/// **The copy's ends are on its two devices**, in frame `f`: the launch names a peer other than its
/// own device, and the read's buffer and the write's buffer lie one on each.
pub closed spec fn ends_apart(f: FrameData, k: ContractData) -> bool {
    let e = k.events@[0];
    let l = e.launches@[0];
    &&& k.events@.len() >= 1 && e.launches@.len() >= 1 && e.reads@.len() >= 1 && e.writes@.len()
        >= 1
    &&& e.reads@[0].cells@.len() >= 1 && e.writes@[0].cells@.len() >= 1
    &&& l.peer matches Some(p) && p != l.device && {
        let (s, t) = (
            buffer_dev(f, e.reads@[0].cells@[0].buffer.0),
            buffer_dev(f, e.writes@[0].cells@[0].buffer.0),
        );
        (s == Some(l.device) && t == Some(p)) || (s == Some(p) && t == Some(l.device))
    }
}

/// A buffer on a device is one of the frame's.
pub proof fn lemma_dev_listed(f: FrameData, b: u64)
    requires
        buffer_dev(f, b) is Some,
    ensures
        b < f.buffers@.len(),
{
}

/// The read's buffer and the write's are the frame's.
pub proof fn lemma_ends_listed(f: FrameData, k: ContractData)
    requires
        ends_apart(f, k),
    ensures
        k.events@[0].reads@[0].cells@[0].buffer.0 < f.buffers@.len()
            && k.events@[0].writes@[0].cells@[0].buffer.0 < f.buffers@.len(),
{
}

/// Where the two ends of `ends_apart` are, in open terms: two listed buffers, one on the launch's
/// device and one on its peer.
pub proof fn lemma_two_ends(f: FrameData, k: ContractData)
    requires
        ends_apart(f, k),
    ensures
        ({
            let e = k.events@[0];
            let (r, w, l) = (
                e.reads@[0].cells@[0].buffer.0,
                e.writes@[0].cells@[0].buffer.0,
                e.launches@[0],
            );
            let (x, y) = (
                f.allocs@[f.buffers@[r as int].alloc as int].device,
                f.allocs@[f.buffers@[w as int].alloc as int].device,
            );
            &&& r < f.buffers@.len() && f.buffers@[r as int].alloc < f.allocs@.len()
            &&& w < f.buffers@.len() && f.buffers@[w as int].alloc < f.allocs@.len()
            &&& (x == l.device && Some(y) == l.peer) || (Some(x) == l.peer && y == l.device)
        }),
{
}

/// A copy's ends are on one device, or not on the launch's device and its peer (`site.plan`,
/// `site.unit`, `site.contract`).
pub fn copy_ends() -> &'static str {
    "a copy's source and destination are not one on the launch's device and one on its peer"
}

/// `buffer_dev`, decided.
pub fn find_listed_buffer_device(f: &FrameData, b: u64) -> (r: Option<u64>)
    ensures
        r == buffer_dev(*f, b),
{
    if b < f.buffers.len() as u64 && f.buffers[b as usize].alloc < f.allocs.len() as u64 {
        Some(f.allocs[f.buffers[b as usize].alloc as usize].device)
    } else {
        None
    }
}

/// `ends_apart`, decided.
pub fn check_ends_apart(f: &FrameData, k: &ContractData) -> (r: bool)
    ensures
        r ==> ends_apart(*f, *k),
{
    if k.events.is_empty() {
        return false;
    }
    let e = &k.events[0];
    if e.launches.is_empty() || e.reads.is_empty() || e.writes.is_empty()
        || e.reads[0].cells.is_empty() || e.writes[0].cells.is_empty() {
        return false;
    }
    let l = &e.launches[0];
    let p = match l.peer {
        Some(p) => p,
        None => {
            return false;
        },
    };
    if p == l.device {
        return false;
    }
    let s = find_listed_buffer_device(f, e.reads[0].cells[0].buffer.0);
    let t = find_listed_buffer_device(f, e.writes[0].cells[0].buffer.0);
    (s == Some(l.device) && t == Some(p)) || (s == Some(p) && t == Some(l.device))
}

} // verus!
