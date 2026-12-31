//! **A copy whose ranges depend on the record only through its bases** ([`FixedCopy`]). The plan's
//! uploads and readbacks move a number of bytes from one place of a buffer to one place of another,
//! and all three are written as numbers in the plan. So verified startup reads the launch once
//! ([`resolve_fixed_copy`]), and a record only adds its two bases ([`FixedCopy::at`]), where
//! `copy_ranges` would evaluate the whole launch again. A copy with a term that reads a parameter
//! or a word is not kept; its ranges come from `copy_ranges`.
use coral_plan_ir::data::{AffineData, ArgData, EventData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{DevRange, InvocationFrame};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, frame_args, pack_denotation, packs, PackIn};
use coral_runtime_plugin::plugin::resolve::base_in_order;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::bases_indexed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, sum_strides, sum_terms, sum_words, Addr, Args, BufferId, DeviceId, Mem,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{launches_on, received, slot_word_valid, slot_words_valid, SlotWord};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::{copy_ranges::copies, event_work::copy_at};

verus! {

/// Where a copy reads and stores: for each end a buffer and a byte of it, and the number of bytes.
#[derive(Clone, Copy)]
pub struct FixedCopy {
    /// The source.
    from: (u64, u64),
    /// The destination.
    to: (u64, u64),
    /// The bytes.
    len: u64,
}

/// `r` begins at byte `p.1` of buffer `p.0`, where the frame has it, and no later than the last
/// address.
pub closed spec fn begins(f: InvocationFrame, p: (u64, u64), r: DevRange) -> bool {
    let b = BufferId(p.0 as nat);
    &&& frame_args(f).base.contains_key(b)
    &&& r.addr() == Addr {
        device: frame_args(f).base[b].device,
        offset: frame_args(f).base[b].offset + p.1,
    }
    &&& r.base() < 0x1_0000_0000_0000_0000
}

/// The ranges are the ends of copy `k` at frame `f`.
pub closed spec fn copy_ranges_at_frame(
    k: FixedCopy,
    f: InvocationFrame,
    src: DevRange,
    dst: DevRange,
) -> bool {
    begins(f, k.from, src) && begins(f, k.to, dst) && src.len() == k.len && dst.len() == k.len
}

/// **Event `e` is copy `k` on device `x` in every record**: at each frame its launches copy the
/// source of `k` onto its destination.
#[verifier::opaque]
pub open spec fn copy_is(e: EventData, x: u64, k: FixedCopy) -> bool {
    forall|f: InvocationFrame, src: DevRange, dst: DevRange| #[trigger]
        copy_ranges_at_frame(k, f, src, dst) ==> copy_at(e, f, x, src, dst)
}

/// The term is the number `c`: it reads no parameter, no coordinate and no word.
spec fn plain(a: AffineData, c: u64) -> bool {
    a.words@.len() == 0 && a.linear.terms@.len() == 0 && a.linear.stride_terms@.len() == 0
        && a.linear.constant == c
}

/// The launch is copy `k` on device `x`.
spec fn copies_plain(l: LaunchData, x: u64, k: FixedCopy) -> bool {
    &&& l.device == x && l.comm is None && l.grid@.len() == 0 && l.block@.len() == 0
        && l.args@.len() == 3 && k.len >= 1
    &&& l.args@[0] matches ArgData::Ptr { buffer, offset } && buffer.0 == k.from.0 && plain(
        offset,
        k.from.1,
    )
    &&& l.args@[1] matches ArgData::Ptr { buffer, offset } && buffer.0 == k.to.0 && plain(
        offset,
        k.to.1,
    )
    &&& l.args@[2] matches ArgData::Scalar { value, width } && width == 8 && plain(value, k.len)
}

/// A `plain` term has the value `c` everywhere.
proof fn lemma_plain(a: AffineData, c: u64, args: Args, m: Mem)
    requires
        plain(a, c),
    ensures
        eval_affine(m, args, Seq::empty(), a.den()) == Some(c as int),
{
    let (l, w) = (a.den().linear, a.den().words);
    assert(l.terms.len() == 0 && l.stride_terms.len() == 0 && w.len() == 0);
    assert(sum_terms(args, Seq::empty(), l.terms, 0) == Some(0int));
    assert(sum_strides(args, Seq::empty(), l.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, Seq::empty(), w, 0) == Some(0int));
}

/// If a list has one launch and it is on device `dev`, that launch is the only one there.
proof fn lemma_one_there(ls: Seq<Launch>, dev: DeviceId)
    requires
        ls.len() == 1 && ls[0].device == dev,
    ensures
        launches_on(ls, dev) == seq![0int],
{
    let p = |i: int| ls[i].device == dev;
    let none: Seq<int> = Seq::empty();
    assert(Seq::new(ls.len(), |i: int| i) =~= none.push(0));
    none.lemma_filter_push(0, p);
    assert(none.filter(p) =~= none) by {
        reveal(Seq::filter);
    }
    assert(none.push(0) =~= seq![0int]);
    assert(launches_on(ls, dev) == Seq::new(ls.len(), |i: int| i).filter(p));
}

/// Each word of the call of one copy fits its slot.
proof fn lemma_fits(code: Seq<u8>, src: DevRange, dst: DevRange)
    requires
        src.base() < 0x1_0000_0000_0000_0000 && dst.base() < 0x1_0000_0000_0000_0000 && src.len()
            < 0x1_0000_0000_0000_0000,
    ensures
        slot_words_valid(copy_sent(code, seq![(src, dst)]).words),
{
    reveal(copy_sent);
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    let ws = copy_sent(code, seq![(src, dst)]).words;
    assert(ws.len() == 3);
    assert(ws[0] == ptr_word(src.addr()) && ws[1] == ptr_word(dst.addr()) && ws[2]
        == SlotWord::Scalar(Some(src.len() as int), 8));
}

/// The launch of copy `k` receives what the call of a copy between its ends has.
proof fn lemma_got(
    d: LaunchData,
    x: u64,
    k: FixedCopy,
    f: InvocationFrame,
    m: Mem,
    src: DevRange,
    dst: DevRange,
)
    requires
        copies_plain(d, x, k) && copy_ranges_at_frame(k, f, src, dst),
    ensures
        received(d.den(), frame_args(f), m) == copy_sent(d.den().digest, seq![(src, dst)]).words,
{
    let (l, args) = (d.den(), frame_args(f));
    reveal(LaunchData::den);
    lemma_plain(d.args@[0]->Ptr_offset, k.from.1, args, m);
    lemma_plain(d.args@[1]->Ptr_offset, k.to.1, args, m);
    lemma_plain(d.args@[2]->Scalar_value, k.len, args, m);
    reveal(copy_sent);
    reveal(received);
    let (got, ws) = (received(l, args, m), copy_sent(l.digest, seq![(src, dst)]).words);
    assert(ws.len() == 3 && got.len() == 3);
    assert(l.slots[0] == d.args@[0].den() && l.slots[1] == d.args@[1].den() && l.slots[2]
        == d.args@[2].den());
    assert(got[0] == ws[0] && got[1] == ws[1] && got[2] == ws[2]);
    assert(ws =~= got);
}

/// The launch of copy `k` is one copy of its ends, at every frame that has them.
proof fn lemma_copies(pk: PackIn, x: u64, k: FixedCopy, src: DevRange, dst: DevRange)
    requires
        pk.launches@.len() == 1 && copies_plain(pk.launches@[0], x, k),
        copy_ranges_at_frame(k, *pk.frame, src, dst),
    ensures
        copies(pk, DeviceId(x as nat), src, dst),
{
    let (ls, args) = pack_denotation(pk);
    let (d, dev) = (pk.launches@[0], DeviceId(x as nat));
    let l = ls[0];
    assert(l == d.den());
    assert(l.device == dev && l.comm is None && l.grid.len() == 0 && l.block.len() == 0) by {
        reveal(LaunchData::den);
    }
    lemma_one_there(ls, dev);
    let one = copy_sent(l.digest, seq![(src, dst)]);
    lemma_fits(l.digest, src, dst);
    assert(one.code == l.digest && one.comm is None && one.grid.len() == 0 && one.block.len() == 0)
        by {
        reveal(copy_sent);
    }
    reveal(copies);
    assert forall|m: Mem| #[trigger] packs(ls, dev, args, m, seq![one]) by {
        lemma_got(d, x, k, *pk.frame, m, src, dst);
        reveal(packs);
    }
}

/// The number that the term is, if it is a constant of 0 or more.
fn plain_of(a: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(c) ==> plain(*a, c),
{
    if a.words.is_empty() && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty()
        && a.linear.constant >= 0 {
        Some(a.linear.constant as u64)
    } else {
        None
    }
}

/// **The copy that event `e` is on device `x` in every record**, read once when the session opens.
/// `None`: it is no copy, or its ranges depend on a record's parameters or words.
pub fn resolve_fixed_copy(e: &EventData, x: u64) -> (r: Option<FixedCopy>)
    ensures
        r matches Some(k) ==> copy_is(*e, x, k),
{
    let s = e.launches.as_slice();
    if s.len() != 1 {
        return None;
    }
    let l = &s[0];
    if l.device != x || l.comm.is_some() || !l.grid.is_empty() || !l.block.is_empty()
        || l.args.len() != 3 {
        return None;
    }
    let (a, i, b, j, len, width) = match (&l.args[0], &l.args[1], &l.args[2]) {
        (
            ArgData::Ptr { buffer: a, offset: i },
            ArgData::Ptr { buffer: b, offset: j },
            ArgData::Scalar { value: len, width },
        ) => (a.0, i, b.0, j, len, *width),
        _ => return None,
    };
    let k = FixedCopy { from: (a, plain_of(i)?), to: (b, plain_of(j)?), len: plain_of(len)? };
    if width != 8 || k.len < 1 {
        return None;
    }
    proof {
        assert(copies_plain(*l, x, k));
        reveal(copy_is);
        assert forall|f: InvocationFrame, src: DevRange, dst: DevRange| #[trigger]
            copy_ranges_at_frame(k, f, src, dst) implies copy_at(*e, f, x, src, dst) by {
            let pk = PackIn { launches: s, frame: &f };
            assert(pk.launches@ == e.launches@ && *pk.frame == f);
            lemma_copies(pk, x, k, src, dst);
            reveal(copy_at);
        }
    }
    Some(k)
}

/// The `len` bytes from byte `p.1` of buffer `p.0` on, if the frame has the buffer.
fn range_at(f: &InvocationFrame, p: (u64, u64), len: u64) -> (r: Option<DevRange>)
    requires
        bases_indexed(f.bases@),
    ensures
        r matches Some(x) ==> begins(*f, p, x) && x.len() == len,
{
    let (device, first) = base_in_order(f.bases.as_slice(), p.0)?;
    let at = first.checked_add(p.1)?;
    let x = DevRange::new(device, at, len);
    proof {
        let b = BufferId(p.0 as nat);
        assert(frame_args(*f).base.contains_key(b));
        assert(frame_args(*f).base[b] == Addr {
            device: DeviceId(device as nat),
            offset: first as int,
        });
    }
    Some(x)
}

impl FixedCopy {
    /// The source and destination of the copy at frame `f`, whose bases are in the order of the
    /// buffers. `None`: the frame lacks a buffer, or an end lies past the last address.
    pub fn at(&self, f: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>)
        requires
            bases_indexed(f.bases@),
        ensures
            r matches Some((src, dst)) ==> copy_ranges_at_frame(*self, *f, src, dst) && src.len()
                == dst.len(),
    {
        let src = range_at(f, self.from, self.len)?;
        let dst = range_at(f, self.to, self.len)?;
        Some((src, dst))
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::copy_ranges::copy_ranges;
    use coral_plan_ir::data::{LaunchData, LinearData, VarData};
    use coral_plan_ir::ids::{BufferIx, ParamIx};
    use coral_runtime_plugin::plugin::backend::PackIn;

    fn affine_term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
        AffineData {
            linear: LinearData {
                constant,
                terms,
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    /// A copy of 20 bytes from byte 16 of buffer 0 to byte 4 of buffer 1, on device 1.
    fn copy() -> LaunchData {
        let ptr = |b, at| ArgData::Ptr {
            buffer: BufferIx(b),
            offset: affine_term(at, vec![]),
        };
        LaunchData {
            kernel: 0,
            rank: 0,
            device: 1,
            digest: vec![7; 32],
            grid: vec![],
            block: vec![],
            peer: Some(0),
            args: vec![
                ptr(0, 16),
                ptr(1, 4),
                ArgData::Scalar {
                    value: affine_term(20, vec![]),
                    width: 8,
                },
            ],
            comm: None,
        }
    }

    fn event(launches: Vec<LaunchData>) -> EventData {
        EventData {
            launches,
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        }
    }

    fn told(r: Option<(DevRange, DevRange)>) -> Option<[(u64, u64, u64); 2]> {
        r.map(|(a, b)| [a, b].map(|r| (r.device_id(), r.base_addr(), r.length())))
    }

    /// At each frame the kept copy names the ranges that `copy_ranges` computes from the launch.
    #[test]
    fn a_kept_copy_is_where_the_launch_says() {
        let kept = resolve_fixed_copy(&event(vec![copy()]), 1).expect("three numbers");
        for (a, b) in [(1000, 5000), (0, 7), (u64::MAX - 40, 5000)] {
            let frame = InvocationFrame {
                bases: vec![(0, 0, a), (1, 1, b)],
                params: vec![(0, 3)],
            };
            let anew = copy_ranges(
                &PackIn {
                    launches: &[copy()],
                    frame: &frame,
                },
                1,
            );
            assert_eq!(told(kept.at(&frame)), told(anew), "bases {a} and {b}");
        }
        let lacks = InvocationFrame {
            bases: vec![(0, 0, 1000)],
            params: vec![],
        };
        assert!(kept.at(&lacks).is_none());
    }

    #[test]
    fn what_a_record_moves_or_is_no_copy_is_not_kept() {
        let with = |change: &dyn Fn(&mut LaunchData)| {
            let mut l = copy();
            change(&mut l);
            resolve_fixed_copy(&event(vec![l]), 1).is_none()
        };
        assert!(with(&|l| l.args[2] = ArgData::Scalar {
            value: affine_term(20, vec![(4, VarData::Param(ParamIx(0)))]),
            width: 8
        }));
        assert!(with(&|l| l.args[2] = ArgData::Scalar {
            value: affine_term(20, vec![]),
            width: 4
        }));
        assert!(with(&|l| l.args[2] = ArgData::Scalar {
            value: affine_term(0, vec![]),
            width: 8
        }));
        assert!(with(&|l| l.args[0] = ArgData::Ptr {
            buffer: BufferIx(0),
            offset: affine_term(-1, vec![])
        }));
        assert!(with(&|l| l.args.push(ArgData::Null)));
        assert!(with(&|l| l.device = 2));
        assert!(with(&|l| l.comm = Some(0)));
        assert!(with(&|l| l.grid = vec![affine_term(1, vec![])]));
        assert!(resolve_fixed_copy(&event(vec![copy(), copy()]), 1).is_none());
    }
}
