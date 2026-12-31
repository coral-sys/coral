//! **What a host unit's launch receives**: the source's first byte, the destination's first byte
//! and then a slice's words and the unit's own, or a copy's byte count, each an 8-byte number. The
//! host log's `Sent` for the unit is these words with the unit's digest, so the log and the
//! contract name the same work.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::HostSliceSpec,
    super::{constant_affine, host_slice_spec, host_slots, launch_words, run_words, unit_words},
    crate::slice::{lemma_cuts_inside, HostSlice},
    coral_op_dense::sections::{section_start, SectionRun},
    coral_spec::execution::memory::*,
    coral_spec::execution::kernel_contract::{ArgSlot, Launch},
    coral_spec::execution::run::{received, slot_word_valid, slot_words_valid, SlotWord},
};

verus! {

/// The words host unit `u`'s launch receives when the whole weight starts at `src` and the part at
/// `dst`: the two first bytes, then a slice's words and the unit's own, or a copy's byte count.
pub closed spec fn host_words(u: HostSliceSpec, src: Addr, dst: Addr) -> Seq<SlotWord> {
    seq![SlotWord::Ptr(Some(src)), SlotWord::Ptr(Some(dst))] + unit_words(u).map_values(
        |w: nat| SlotWord::Scalar(Some(w as int), 8),
    )
}

/// **Unit `u`'s one launch receives `host_words` of its two first bytes under `args` and carries
/// `u`'s digest**, at any memory, when `args` gives both buffers a base.
pub proof fn lemma_host_received(u: HostSliceSpec, args: Args, m: Mem)
    requires
        args.base.contains_key(u.src) && args.base.contains_key(u.dst),
    ensures
        host_slice_spec(u).events.len() == 1,
        host_slice_spec(u).events[0].launches.len() == 1,
        received(host_slice_spec(u).events[0].launches[0], args, m) == host_words(
            u,
            addr_plus(args.base[u.src], u.src_at as int),
            addr_plus(args.base[u.dst], u.dst_at as int),
        ),
        host_slice_spec(u).events[0].launches[0].digest == u.digest,
        host_slice_spec(u).events[0].launches[0].comm is None,
        host_slice_spec(u).events[0].launches[0].grid.len() == 0 && host_slice_spec(
            u,
        ).events[0].launches[0].block.len() == 0,
{
    lemma_host_launch(u);
    let l = host_slice_spec(u).events[0].launches[0];
    let (src, dst) = (
        addr_plus(args.base[u.src], u.src_at as int),
        addr_plus(args.base[u.dst], u.dst_at as int),
    );
    assert forall|k: int| 0 <= k < l.slots.len() implies #[trigger] const_ok(l.slots[k], args) by {}
    lemma_received_const(l, args, m);
    assert(l.slots.map_values(|s: ArgSlot| const_word(s, args)) =~= host_words(u, src, dst));
}

/// Slot `s` is a constant: a pointer at a constant offset of a buffer `args` gives a base, or a
/// constant scalar.
spec fn const_ok(s: ArgSlot, args: Args) -> bool {
    match s {
        ArgSlot::Ptr { buffer, offset } => offset == constant_affine(offset.linear.constant)
            && args.base.contains_key(buffer),
        ArgSlot::Scalar { value, width } => value == constant_affine(value.linear.constant),
        ArgSlot::Null => true,
    }
}

/// What constant slot `s` receives.
spec fn const_word(s: ArgSlot, args: Args) -> SlotWord {
    match s {
        ArgSlot::Ptr { buffer, offset } => SlotWord::Ptr(
            Some(addr_plus(args.base[buffer], offset.linear.constant)),
        ),
        ArgSlot::Scalar { value, width } => SlotWord::Scalar(Some(value.linear.constant), width),
        ArgSlot::Null => SlotWord::Null,
    }
}

/// **A launch of constant slots receives their constants**, at any memory.
proof fn lemma_received_const(l: Launch, args: Args, m: Mem)
    requires
        forall|k: int| 0 <= k < l.slots.len() ==> #[trigger] const_ok(l.slots[k], args),
    ensures
        received(l, args, m) == l.slots.map_values(|s: ArgSlot| const_word(s, args)),
{
    reveal(received);
    let (r, w) = (received(l, args, m), l.slots.map_values(|s: ArgSlot| const_word(s, args)));
    assert forall|k: int| 0 <= k < l.slots.len() implies r[k] == w[k] by {
        assert(const_ok(l.slots[k], args));
        match l.slots[k] {
            ArgSlot::Ptr { buffer, offset } => {
                assert(eval_affine(m, args, Seq::empty(), constant_affine(offset.linear.constant))
                    == Some(offset.linear.constant));
            },
            ArgSlot::Scalar { value, width } => {
                assert(eval_affine(m, args, Seq::empty(), constant_affine(value.linear.constant))
                    == Some(value.linear.constant));
            },
            ArgSlot::Null => {},
        }
    }
    assert(r =~= w);
}

/// Unit `u`'s contract has one event with one launch, carrying `u`'s digest and slots, with no grid
/// and no block.
proof fn lemma_host_launch(u: HostSliceSpec)
    ensures
        host_slice_spec(u).events.len() == 1,
        host_slice_spec(u).events[0].launches.len() == 1,
        host_slice_spec(u).events[0].launches[0].slots == host_slots(u),
        host_slice_spec(u).events[0].launches[0].digest == u.digest,
        host_slice_spec(u).events[0].launches[0].comm is None,
        host_slice_spec(u).events[0].launches[0].grid.len() == 0 && host_slice_spec(
            u,
        ).events[0].launches[0].block.len() == 0,
{
    reveal(host_slice_spec);
}

/// Each number that a slice's launch says fits a `usize`: it is a size, a place or a count of the
/// part.
proof fn lemma_launch_word_fits(s: HostSlice, i: int)
    requires
        0 <= i < launch_words(s).len(),
    ensures
        launch_words(s)[i] <= usize::MAX,
{
    reveal(launch_words);
    reveal(run_words);
    let z = s.cuts();
    if z.len() != 1 && i >= 3 {
        let k = (i - 3) / 3;
        assert(z[k].width <= usize::MAX && z[k].first <= usize::MAX && z[k].count <= usize::MAX);
    }
}

/// **Two slices never have the same launch**: equal words come from the same array, the same
/// sections and the same run of each.
pub proof fn lemma_launch_words_differ(a: HostSlice, b: HostSlice)
    requires
        a.wf() && b.wf(),
        launch_words(a) == launch_words(b),
    ensures
        a.rows == b.rows && a.columns == b.columns && a.width == b.width,
        a.cuts() == b.cuts(),
{
    reveal(launch_words);
    reveal(run_words);
    let (x, y, p, q) = (launch_words(a), launch_words(b), a.cuts(), b.cuts());
    lemma_cuts_inside(a);
    lemma_cuts_inside(b);
    assert(run_words(p).len() == 3 * p.len() && run_words(q).len() == 3 * q.len());
    assert(x.len() == if p.len() == 1 {
        5
    } else {
        3 + 3 * p.len() as int
    });
    assert(y.len() == if q.len() == 1 {
        5
    } else {
        3 + 3 * q.len() as int
    });
    assert(x[0] == y[0] && x[1] == y[1] && x[2] == y[2]);
    if p.len() == 1 {
        reveal_with_fuel(section_start, 2);
        assert(q.len() == 1);
        assert(x[3] == y[3] && x[4] == y[4]);
        assert(p[0] == q[0]);
    } else {
        assert(p.len() == q.len() && q.len() != 1);
        assert forall|k: int| 0 <= k < p.len() implies #[trigger] p[k] == q[k] by {
            assert(x[3 + 3 * k] == y[3 + 3 * k]);
            assert(x[4 + 3 * k] == y[4 + 3 * k]);
            assert(x[5 + 3 * k] == y[5 + 3 * k]);
        }
    }
    assert(p =~= q);
}

/// **The words fit**: two addresses inside a 64-bit space and a byte count below 2^63 are words a
/// launch can take.
pub proof fn lemma_host_words_ok(u: HostSliceSpec, src: Addr, dst: Addr)
    requires
        0 <= src.offset < 0x1_0000_0000_0000_0000,
        0 <= dst.offset < 0x1_0000_0000_0000_0000,
        u.slice.len() < 0x8000_0000_0000_0000,
        forall|i: int| 0 <= i < u.more.len() ==> #[trigger] u.more[i] <= u64::MAX,
    ensures
        slot_words_valid(host_words(u, src, dst)),
{
    reveal(slot_word_valid);
    reveal(slot_words_valid);
    let ws = host_words(u, src, dst);
    assert forall|k: int| 0 <= k < ws.len() implies #[trigger] slot_word_valid(ws[k]) by {
        if k >= 2 {
            assert(ws[k] == SlotWord::Scalar(Some(unit_words(u)[k - 2] as int), 8));
            if u.op is Some {
                let at = k - 2;
                if at < launch_words(u.slice).len() {
                    lemma_launch_word_fits(u.slice, at);
                } else {
                    assert(unit_words(u)[at] == u.more[at - launch_words(u.slice).len()]);
                }
            }
        }
    }
}

} // verus!
