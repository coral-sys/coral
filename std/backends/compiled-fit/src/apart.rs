//! **When two arrays share no byte** (`check_apart`): their buffers lie in different allocations,
//! and each array lies inside its buffer; or both lie in one buffer, and one ends before the other
//! begins. The frame keeps different allocations apart, whatever the plan's numbers are, and where
//! an array begins in its buffer hangs on none of them.
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::*;
use coral_plan_analysis::inside::check_range_in_buffer;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::*;
use coral_plan_analysis::tiles::find_buffer_shift;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::tiles::{lemma_shift, shift_ok};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::{lemma_tiles_disjoint, tiles_apart};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// The array lies inside its buffer.
#[verifier::opaque]
pub open spec fn inside(f: FrameData, p: ArrayPlace) -> bool {
    &&& p.buffer < f.buffers@.len() && p.from >= 0
    &&& forall|args: Args| #[trigger]
        params_in(args, f.params@) && size_of(args, f.den(), BufferId(p.buffer as nat)) is Some
            ==> p.from + p.len <= size_of(args, f.den(), BufferId(p.buffer as nat))->Some_0
}

/// The allocation of an array's buffer.
// verus-lint: allow(no-new-open-spec): one field, which every sentence about two arrays names
pub open spec fn alloc_of(f: FrameData, p: ArrayPlace) -> u64 {
    f.buffers@[p.buffer as int].alloc
}

/// The two arrays lie in one buffer, and one of them ends before the other begins.
// verus-lint: allow(no-new-open-spec): two ranges of one buffer, which the lemma below asks for
pub open spec fn side_by_side(p: ArrayPlace, o: ArrayPlace) -> bool {
    p.buffer == o.buffer && (p.from + p.len <= o.from || o.from + o.len <= p.from)
}

/// The two arrays lie inside buffers of different allocations, or side by side in one buffer.
// verus-lint: allow(no-new-open-spec): the conditions which the lemma below asks for
pub open spec fn set_apart(f: FrameData, p: ArrayPlace, o: ArrayPlace) -> bool {
    inside(f, p) && inside(f, o) && (alloc_of(f, p) != alloc_of(f, o) || side_by_side(p, o))
}

/// `inside`, soundly.
pub fn check_inside(f: &FrameData, p: &ArrayPlace, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> inside(*f, *p),
{
    if p.buffer >= f.buffers.len() as u64 || p.from < 0 {
        return false;
    }
    let from = LinearData { constant: p.from, terms: Vec::new(), stride_terms: Vec::new() };
    let none: Vec<LinearData> = Vec::new();
    if !check_range_in_buffer(f, p.buffer, &from, &none, 1, p.len, steps) {
        return false;
    }
    proof {
        lemma_inside(*f, *p, from, none@);
    }
    true
}

/// What the range check says of a place without a coordinate.
proof fn lemma_inside(f: FrameData, p: ArrayPlace, from: LinearData, none: Seq<LinearData>)
    requires
        p.buffer < f.buffers@.len() && p.from >= 0,
        from.constant == p.from && from.terms@.len() == 0 && from.stride_terms@.len() == 0,
        none.len() == 0,
        fits(f, p.buffer as int, from.den(), linears_den(none), 1, p.len as int),
    ensures
        inside(f, p),
{
    reveal(inside);
    reveal(fits);
    assert forall|args: Args| #[trigger]
        params_in(args, f.params@) && size_of(
            args,
            f.den(),
            BufferId(p.buffer as nat),
        ) is Some implies p.from + p.len <= size_of(
        args,
        f.den(),
        BufferId(p.buffer as nat),
    )->Some_0 by {
        let pt: Point = Seq::empty();
        reveal(sum_terms);
        reveal(sum_strides);
        reveal(in_box);
        assert(at_box(args, pt, linears_den(none)));
        assert(eval_linear(args, pt, from.den()) == Some(p.from as int));
    }
}

/// An array in another allocation has no byte of buffer `b`.
pub proof fn lemma_not_in_another(
    d: Deployment,
    q: nat,
    f: FrameData,
    args: Args,
    p: ArrayPlace,
    b: u64,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        inside(f, p) && b < f.buffers@.len() && alloc_of(f, p) != f.buffers@[b as int].alloc,
        buffer_bytes(args, f.den(), BufferId(b as nat)).contains(x),
    ensures
        !bytes_at(args, p).contains(x),
{
    reveal(inside);
    lemma_frame_params(d, q, args, f);
    let (g, a, o) = (f.den(), BufferId(p.buffer as nat), BufferId(b as nat));
    assert(buf_ready(args, f, p.buffer as int) && buf_ready(args, f, b as int));
    assert(g.buffers.contains_key(a) && g.buffers.contains_key(o) && g.buffers[a].alloc
        != g.buffers[o].alloc) by {
        reveal(FrameData::den);
    }
    assert(buffer_bytes(args, g, a).disjoint(buffer_bytes(args, g, o)));
    assert(bytes_at(args, p).subset_of(buffer_bytes(args, g, a)));
}

/// An array whose buffer lies on other tiles than buffer `b` has no byte of it.
pub proof fn lemma_not_on_other_tiles(
    d: Deployment,
    q: nat,
    f: FrameData,
    args: Args,
    p: ArrayPlace,
    b: u64,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        inside(f, p) && b < f.buffers@.len(),
        tiles_apart(f.den(), BufferId(p.buffer as nat), BufferId(b as nat)),
        buffer_bytes(args, f.den(), BufferId(b as nat)).contains(x),
    ensures
        !bytes_at(args, p).contains(x),
{
    reveal(inside);
    lemma_frame_params(d, q, args, f);
    let (g, a, o) = (f.den(), BufferId(p.buffer as nat), BufferId(b as nat));
    assert(buf_ready(args, f, p.buffer as int) && buf_ready(args, f, b as int));
    assert(g.buffers.contains_key(a) && g.buffers.contains_key(o)) by {
        reveal(FrameData::den);
    }
    lemma_tiles_disjoint(d, q, args, a, o);
    assert(bytes_at(args, p).subset_of(buffer_bytes(args, g, a)));
}

/// Such two share no byte.
pub proof fn lemma_set_apart(
    d: Deployment,
    q: nat,
    f: FrameData,
    args: Args,
    p: ArrayPlace,
    o: ArrayPlace,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        set_apart(f, p, o),
    ensures
        bytes_at(args, p).disjoint(bytes_at(args, o)),
{
    if side_by_side(p, o) {
        // Both begin at the buffer's first byte and as far behind it as they say.
        return;
    }
    reveal(inside);
    lemma_frame_params(d, q, args, f);
    let (g, a, b) = (f.den(), BufferId(p.buffer as nat), BufferId(o.buffer as nat));
    assert(buf_ready(args, f, p.buffer as int) && buf_ready(args, f, o.buffer as int));
    assert(g.buffers.contains_key(a) && g.buffers.contains_key(b) && g.buffers[a].alloc
        != g.buffers[b].alloc) by {
        reveal(FrameData::den);
    }
    assert(buffer_bytes(args, g, a).disjoint(buffer_bytes(args, g, b)));
    assert(bytes_at(args, p).subset_of(buffer_bytes(args, g, a)));
    assert(bytes_at(args, o).subset_of(buffer_bytes(args, g, b)));
}

/// Buffer `a` begins `s` bytes behind buffer `b`.
pub(crate) open spec fn shifted(f: FrameData, a: u64, b: u64, s: int) -> bool {
    a == b && s == 0 || shift_ok(f, BufferIx(a), BufferIx(b), s)
}

/// How far buffer `a` begins behind buffer `b`. `None`: they lie in two allocations, or the
/// distance goes by the plan's numbers.
pub(crate) fn find_distance(f: &FrameData, a: u64, b: u64) -> (r: Option<i64>)
    ensures
        r matches Some(s) ==> shifted(*f, a, b, s as int),
{
    if a == b {
        Some(0)
    } else {
        find_buffer_shift(f, BufferIx(a), BufferIx(b))
    }
}

/// Where the two buffers begin, one from the other.
pub(crate) proof fn lemma_shifted(
    at: (Deployment, nat, FrameData),
    args: Args,
    a: u64,
    b: u64,
    s: int,
)
    requires
        args_ok(at.0, at.1, args) && at.0.plans[at.1 as int].frame == at.2.den(),
        shifted(at.2, a, b, s),
    ensures
        args.base[BufferId(a as nat)] == addr_plus(args.base[BufferId(b as nat)], s),
{
    if a == b && s == 0 {
        assert(addr_plus(args.base[BufferId(b as nat)], 0) == args.base[BufferId(b as nat)]);
    } else {
        lemma_shift((at.0, at.1, args, at.2), BufferIx(a), BufferIx(b), s);
    }
}

/// Whether two arrays, each inside its buffer, are set apart.
pub fn check_apart(f: &FrameData, p: &ArrayPlace, o: &ArrayPlace) -> (ok: bool)
    requires
        inside(*f, *p) && inside(*f, *o),
    ensures
        ok ==> set_apart(*f, *p, *o),
{
    proof {
        reveal(inside);
    }
    if p.buffer >= f.buffers.len() as u64 || o.buffer >= f.buffers.len() as u64 {
        return false;
    }
    if p.buffer == o.buffer {
        let (a, b) = (p.from as i128 + p.len as i128, o.from as i128 + o.len as i128);
        return a <= o.from as i128 || b <= p.from as i128;
    }
    f.buffers[p.buffer as usize].alloc != f.buffers[o.buffer as usize].alloc
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// Two buffers of 32 bytes, each in an allocation of its own.
    fn frame() -> FrameData {
        let own = |alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        };
        FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![own(0), own(1)],
        }
    }

    #[test]
    fn two_arrays_of_one_buffer_that_meet_by_one_byte_are_not_apart() {
        let at = |buffer, from, len| ArrayPlace { buffer, from, len };
        let apart = |p, o| (check_apart(&frame(), &p, &o), check_apart(&frame(), &o, &p));
        assert_eq!(apart(at(0, 0, 16), at(0, 16, 16)), (true, true));
        assert_eq!(apart(at(0, 0, 16), at(0, 15, 16)), (false, false));
        assert_eq!(apart(at(0, 0, 17), at(0, 16, 16)), (false, false));
        assert_eq!(apart(at(0, 0, 32), at(0, 8, 8)), (false, false));
        assert_eq!(apart(at(0, 0, 16), at(0, 0, 16)), (false, false));
        // In another allocation the same bytes are others.
        assert_eq!(apart(at(0, 0, 16), at(1, 0, 16)), (true, true));
    }
}
