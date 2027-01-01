//! **Where the arrays of a launch lie** (`ArrayPlace`): in which buffer, from which byte on, and
//! how long. An array that is a whole buffer, or several that cover it end to end, have every byte
//! that lies in the buffer, also one that a word of memory names.
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Where an array lies.
pub struct ArrayPlace {
    /// The buffer.
    pub buffer: u64,
    /// Its first byte there.
    pub from: i64,
    /// Its bytes.
    pub len: u64,
}

/// The bytes of the array.
// verus-lint: allow(no-new-open-spec): one range of bytes, which every lemma of the crate computes with
pub open spec fn bytes_at(args: Args, p: ArrayPlace) -> ISet<Addr> {
    byte_range(addr_plus(args.base[BufferId(p.buffer as nat)], p.from as int), p.len as nat)
}

/// One of the arrays has byte `x`.
#[verifier::opaque]
pub open spec fn held(args: Args, ps: Seq<ArrayPlace>, x: Addr) -> bool {
    exists|i: int| 0 <= i < ps.len() && #[trigger] bytes_at(args, ps[i]).contains(x)
}

/// One of the arrays has the bytes from `from` to `to` of buffer `b`, the last not included.
#[verifier::opaque]
pub open spec fn has_range(ps: Seq<ArrayPlace>, b: u64, from: int, to: int) -> bool {
    exists|i: int|
        0 <= i < ps.len() && (#[trigger] ps[i]).buffer == b && ps[i].from <= from && to
            <= ps[i].from + ps[i].len
}

/// One of the arrays has byte `at` of buffer `b`.
#[verifier::opaque]
pub open spec fn has_byte(ps: Seq<ArrayPlace>, b: u64, at: int) -> bool {
    exists|i: int|
        0 <= i < ps.len() && (#[trigger] ps[i]).buffer == b && ps[i].from <= at < ps[i].from
            + ps[i].len
}

/// **The arrays have every byte of buffer `b`**, whatever the plan's numbers are: one of them is
/// all of it, or several cover it end to end, as the arrays of eight chips that have a run of its
/// pages each.
#[verifier::opaque]
pub open spec fn has_whole(f: FrameData, ps: Seq<ArrayPlace>, b: u64) -> bool {
    forall|args: Args, at: int| #[trigger]
        params_in(args, f.params@) && size_of(args, f.den(), BufferId(b as nat)) is Some && 0 <= at
            < size_of(args, f.den(), BufferId(b as nat))->Some_0 ==> #[trigger] has_byte(ps, b, at)
}

/// A byte of a cell in such a range is held.
pub proof fn lemma_range_held(
    args: Args,
    ps: Seq<ArrayPlace>,
    b: u64,
    range: (int, int),
    o: int,
    width: nat,
    x: Addr,
)
    requires
        has_range(ps, b, range.0, range.1),
        range.0 <= o && o + width <= range.1,
        byte_range(addr_plus(args.base[BufferId(b as nat)], o), width).contains(x),
    ensures
        held(args, ps, x),
{
    reveal(has_range);
    reveal(held);
    let i = choose|i: int|
        0 <= i < ps.len() && (#[trigger] ps[i]).buffer == b && ps[i].from <= range.0 && range.1
            <= ps[i].from + ps[i].len;
    assert(bytes_at(args, ps[i]).contains(x));
}

/// A byte of a buffer of which the arrays have every byte is held.
pub proof fn lemma_whole_held(args: Args, f: FrameData, ps: Seq<ArrayPlace>, b: u64, x: Addr)
    requires
        has_whole(f, ps, b),
        params_in(args, f.params@),
        buffer_bytes(args, f.den(), BufferId(b as nat)).contains(x),
    ensures
        held(args, ps, x),
{
    reveal(has_whole);
    reveal(has_byte);
    reveal(held);
    let base = args.base[BufferId(b as nat)];
    let at = x.offset - base.offset;
    assert(0 <= at < size_of(args, f.den(), BufferId(b as nat))->Some_0);
    assert(has_byte(ps, b, at));
    let i = choose|i: int|
        0 <= i < ps.len() && (#[trigger] ps[i]).buffer == b && ps[i].from <= at < ps[i].from
            + ps[i].len;
    assert(bytes_at(args, ps[i]).contains(x));
}

/// Whether one of the arrays has the bytes `from` to `to` of buffer `b`.
pub fn check_range(ps: &Vec<ArrayPlace>, b: u64, from: i128, to: i128) -> (ok: bool)
    ensures
        ok ==> has_range(ps@, b, from as int, to as int),
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
        decreases ps@.len() - i,
    {
        let p = &ps[i];
        if p.buffer == b && p.from as i128 <= from && to <= p.from as i128 + p.len as i128 {
            proof {
                reveal(has_range);
                assert(ps@[i as int].buffer == b);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// An array of buffer `b` that has byte `end` there and ends behind it, by the byte behind it.
/// `None`: there is none.
fn find_next(ps: &Vec<ArrayPlace>, b: u64, end: i128) -> (r: Option<i128>)
    ensures
        r matches Some(to) ==> end < to && forall|at: int|
            end <= at < to ==> #[trigger] has_byte(ps@, b, at),
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
        decreases ps@.len() - i,
    {
        let p = &ps[i];
        let to = p.from as i128 + p.len as i128;
        if p.buffer == b && p.from as i128 <= end && end < to {
            proof {
                reveal(has_byte);
                assert(ps@[i as int].buffer == b);
            }
            return Some(to);
        }
        i += 1;
    }
    None
}

/// Whether the arrays have every byte of buffer `b`: from byte 0 on, the next one begins where the
/// one before ends, or earlier.
pub fn check_whole(f: &FrameData, ps: &Vec<ArrayPlace>, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> has_whole(*f, ps@, b),
{
    let start = LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() };
    let Some(size) = find_bytes_to_buffer_end(f, b, &start, steps) else {
        return false;
    };
    proof {
        reveal(past);
        assert forall|args: Args| #[trigger]
            params_in(args, f.params@) && size_of(
                args,
                f.den(),
                BufferId(b as nat),
            ) is Some implies size_of(args, f.den(), BufferId(b as nat))->Some_0 <= size by {
            reveal(sum_terms);
            reveal(sum_strides);
            assert(eval_linear(args, Seq::empty(), start.den()) == Some(0int));
        }
    }
    let mut end: i128 = 0;
    // Each array is the next one at most once.
    let mut left: usize = ps.len();
    while end < size as i128
        invariant
            0 <= end,
            forall|args: Args| #[trigger]
                params_in(args, f.params@) && size_of(args, f.den(), BufferId(b as nat)) is Some
                    ==> size_of(args, f.den(), BufferId(b as nat))->Some_0 <= size,
            forall|at: int| 0 <= at < end ==> #[trigger] has_byte(ps@, b, at),
        decreases left,
    {
        if left == 0 {
            return false;
        }
        left -= 1;
        let Some(to) = find_next(ps, b, end) else {
            return false;
        };
        end = to;
    }
    proof {
        reveal(has_whole);
    }
    true
}

/// A launch's pointer `nth` points to the first byte of `p`, whatever the plan's numbers and the
/// memory are.
#[verifier::opaque]
pub open spec fn points_to(l: LaunchData, nth: int, p: ArrayPlace) -> bool {
    &&& 0 <= nth < l.args@.len() && l.args@[nth] is Ptr
    &&& forall|args: Args, m: Mem|
        args.base.contains_key(BufferId(p.buffer as nat)) ==> #[trigger] received(
            l.den(),
            args,
            m,
        )[nth] == SlotWord::Ptr(
            Some(addr_plus(args.base[BufferId(p.buffer as nat)], p.from as int)),
        )
}

/// Where the array of `len` bytes under pointer `nth` lies. `None`: the slot is no pointer, or one
/// that moves from step to step.
pub fn find_place(l: &LaunchData, nth: u32, len: u64) -> (r: Option<ArrayPlace>)
    ensures
        r matches Some(p) ==> p.len == len && points_to(*l, nth as int, p),
{
    if nth as usize >= l.args.len() {
        return None;
    }
    let (buffer, offset) = match &l.args[nth as usize] {
        ArgData::Ptr { buffer, offset } => (buffer, offset),
        _ => return None,
    };
    if !offset.words.is_empty() || !offset.linear.terms.is_empty()
        || !offset.linear.stride_terms.is_empty() {
        return None;
    }
    let p = ArrayPlace { buffer: buffer.0, from: offset.linear.constant, len };
    proof {
        reveal(points_to);
        assert forall|args: Args, m: Mem|
            args.base.contains_key(BufferId(p.buffer as nat)) implies #[trigger] received(
            l.den(),
            args,
            m,
        )[nth as int] == SlotWord::Ptr(
            Some(addr_plus(args.base[BufferId(p.buffer as nat)], p.from as int)),
        ) by {
            reveal(received);
            reveal(LaunchData::den);
            reveal(sum_terms);
            reveal(sum_strides);
            reveal(sum_words);
            assert(l.den().slots[nth as int] == l.args@[nth as int].den());
            assert(eval_affine(m, args, Seq::empty(), offset.den()) == Some(p.from as int));
        }
    }
    Some(p)
}

} // verus!
