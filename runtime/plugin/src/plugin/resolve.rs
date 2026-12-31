//! From a pack input to the words each launch's vendor call receives. One resolver for every
//! backend: `resolve` takes the event's launches and the record's frame, keeps the launches on one
//! device in contract order, and gives each one's code, slot words, grid and block, every term
//! evaluated at the frame. Its ensures is `packs` at every memory, so a backend's `pack` maps the
//! words one to one onto its own call and proves nothing about terms.
//!
//! Only terms that read no memory resolve: a term with an index word (a table read) is refused by
//! name, so the words are the same at every memory (`lemma_received_no_words`). A term with a
//! coordinate, an item digit or a runtime stride has no value outside a point and is refused too. A
//! word that does not fit its slot (a pointer outside `[0, 2^64)`, a scalar outside its width) is
//! refused, so `slot_words_valid` is part of the ensures; so is a grid or block dimension outside
//! `[1, 2^32)`, which `dims_eval` asks for.
use crate::plugin::backend::{place_at, Fault, FaultKind, FaultOrigin, PackIn, InvocationFrame};
use crate::plugin::joined::JoinedCommunicators;
#[cfg(verus_keep_ghost)]
use crate::plugin::joined::{part_right, parts_right};
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::{base_of, frame_args, pack_denotation, packs, param_of};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData, VarData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::affines_den;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::launch_terms_static;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ArgSlot, CommId, Launch, RankId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, eval_linear, sum_strides, sum_terms, sum_words, Addr, Args, DeviceId, Mem,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    CommMembership, Sent, SlotWord, comm_at, dims_eval, launches_on, received, slot_word_valid,
    slot_words_valid,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_received_no_words;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

pub use word::ResolvedWord;

/// The resolved word, in a module of its own: Verus generates accessors for its data variants,
/// which carry no documentation, so the module allows that and holds nothing else.
mod word {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    #[cfg(verus_keep_ghost)]
    use coral_spec::execution::memory::{Addr, DeviceId};
    #[cfg(verus_keep_ghost)]
    use coral_spec::execution::run::SlotWord;
    use vstd::prelude::*;

    verus! {

/// One word a launch's vendor call receives.
pub enum ResolvedWord {
    /// An address on a device.
    Ptr {
        /// The device.
        device: u64,
        /// The byte offset on that device.
        offset: u64,
    },
    /// A number passed in `width` bytes (4 or 8), in range for that width.
    Scalar {
        /// The value.
        value: i128,
        /// The bytes it is passed in.
        width: u64,
    },
    /// Zero.
    Null,
}

impl ResolvedWord {
    /// The core word this denotes.
    // verus-lint: allow(no-new-open-spec): the denotation of a resolved word; each backend unfolds it to map the word onto its call
    pub open spec fn den(self) -> SlotWord {
        match self {
            ResolvedWord::Ptr { device, offset } => SlotWord::Ptr(
                Some(Addr { device: DeviceId(device as nat), offset: offset as int }),
            ),
            ResolvedWord::Scalar { value, width } => SlotWord::Scalar(
                Some(value as int),
                width as nat,
            ),
            ResolvedWord::Null => SlotWord::Null,
        }
    }
}

} // verus!
}

verus! {

/// One launch's vendor call: its code, its slot words in order, its grid, its block and its
/// communicator.
pub struct ResolvedCall {
    /// The digest of the launch key.
    pub code: Vec<u8>,
    /// The slot words, in slot order.
    pub words: Vec<ResolvedWord>,
    /// The grid.
    pub grid: Vec<u32>,
    /// The block.
    pub block: Vec<u32>,
    /// Where the call runs, if its launch names a communicator: the device's own place in it, from
    /// its join.
    pub comm: Option<CommunicatorPlace>,
}

/// A device's place in the communicator a call runs on, as the device joined it (`Joined`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommunicatorPlace {
    /// The communicator.
    pub comm: u64,
    /// The device's rank.
    pub rank: u64,
    /// The group's size.
    pub world: u64,
}

/// The call a resolved launch denotes.
// verus-lint: allow(no-new-open-spec): the denotation of a resolved launch; packs is stated over it
pub open spec fn sent_of(r: ResolvedCall) -> Sent {
    Sent {
        code: r.code@,
        words: r.words@.map_values(|w: ResolvedWord| w.den()),
        grid: ints(r.grid@),
        block: ints(r.block@),
        comm: comm_den(r.comm),
    }
}

/// The place in a communicator that a call's denotes.
// verus-lint: allow(no-new-open-spec): part of sent_of, the denotation of a resolved launch
pub open spec fn comm_den(comm: Option<CommunicatorPlace>) -> Option<CommMembership> {
    match comm {
        Some(c) => Some(
            CommMembership {
                comm: CommId(c.comm as nat),
                rank: RankId(c.rank as nat),
                world: c.world as nat,
            },
        ),
        None => None,
    }
}

/// ResolvedCall dimensions as integers.
// verus-lint: allow(no-new-open-spec): part of sent_of, the denotation of a resolved launch
pub open spec fn ints(v: Seq<u32>) -> Seq<int> {
    v.map_values(|g: u32| g as int)
}

/// The calls resolved launches denote, in order.
// verus-lint: allow(no-new-open-spec): the denotation of resolve's result; packs is stated over it
pub open spec fn sents(v: Seq<ResolvedCall>) -> Seq<Sent> {
    v.map_values(|r: ResolvedCall| sent_of(r))
}

/// Why a launch did not resolve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UnresolvedKind {
    /// A term reads an index word (a table read): its value depends on memory.
    ReadsWord,
    /// A term has a runtime stride, a coordinate or an item digit: it has no value outside a point.
    NeedsPoint,
    /// A term names a parameter the frame does not give.
    NoParam,
    /// A pointer names a buffer the frame gives no base for.
    NoBase,
    /// A product or a sum does not fit 128 bits.
    Overflow,
    /// A pointer lies outside `[0, 2^64)`.
    PtrRange,
    /// A grid or block dimension is not from 1 up to, not including, 2^32.
    DimRange,
    /// A scalar's width is not 4 or 8, or its value does not fit that width.
    ScalarRange,
}

/// A launch that did not resolve: its index in the pack input, and why.
pub struct Unresolved {
    /// The launch's index in `PackIn::launches`.
    pub launch: usize,
    /// Why it did not resolve.
    pub why: UnresolvedKind,
}

impl Unresolved {
    /// The backend fault for this refusal: nothing was queued.
    pub fn fault(&self) -> (f: Fault)
        ensures
            f.kind is NotEnqueued,
    {
        let reason = match self.why {
            UnresolvedKind::ReadsWord => "a term of a launch reads a word of memory",
            UnresolvedKind::NeedsPoint => "a term of a launch has no value outside a point",
            UnresolvedKind::NoParam => "a term of a launch names a parameter that the record does not give",
            UnresolvedKind::NoBase => "a pointer of a launch names a buffer that the record gives no address for",
            UnresolvedKind::Overflow => "a term of a launch does not fit 128 bits",
            UnresolvedKind::PtrRange => "a pointer of a launch is no address",
            UnresolvedKind::DimRange => "a dimension of a launch is 0 or too large",
            UnresolvedKind::ScalarRange => "a scalar of a launch does not fit its width",
        };
        Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, reason, place_at(self.launch))
    }
}

/// `s` is the call of launch `l`, run at `on` in its communicator, at arguments `args` and memory
/// `m`, as `packs` states it.
spec fn sent_fits(l: Launch, on: Option<CommMembership>, args: Args, m: Mem, s: Sent) -> bool {
    &&& s.code == l.digest
    &&& s.comm == on
    &&& s.words == received(l, args, m)
    &&& slot_words_valid(s.words)
    &&& dims_eval(m, args, l.grid, s.grid)
    &&& dims_eval(m, args, l.block, s.block)
}

/// Whether launch `j` of `ls` is on device `d`.
spec fn on_dev(ls: Seq<Launch>, d: DeviceId) -> spec_fn(int) -> bool {
    |j: int| ls[j].device == d
}

/// The indices below `i` of the launches of `ls` on device `d`, in order.
spec fn on_prefix(ls: Seq<Launch>, d: DeviceId, i: nat) -> Seq<int> {
    Seq::new(i, |j: int| j).filter(on_dev(ls, d))
}

/// One more launch: its index joins when it is on `d`.
proof fn lemma_on_prefix_step(ls: Seq<Launch>, d: DeviceId, i: nat)
    ensures
        on_prefix(ls, d, i + 1) == if ls[i as int].device == d {
            on_prefix(ls, d, i).push(i as int)
        } else {
            on_prefix(ls, d, i)
        },
{
    let before = Seq::new(i, |j: int| j);
    assert(Seq::new(i + 1, |j: int| j) =~= before.push(i as int));
    before.lemma_filter_push(i as int, on_dev(ls, d));
}

/// All of them: the core's `launches_on`.
proof fn lemma_on_prefix_all(ls: Seq<Launch>, d: DeviceId)
    ensures
        on_prefix(ls, d, ls.len()) == launches_on(ls, d),
{
    assert(on_dev(ls, d) =~= (|j: int| ls[j].device == d));
}

/// The value of parameter `p` in `params`, the last entry for it.
pub fn param_value(params: &[(u64, i64)], p: u64) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> param_of(params@, p as nat) == Some(x as int),
        r is None ==> param_of(params@, p as nat) is None,
{
    let mut i = params.len();
    proof {
        assert(params@.subrange(0, i as int) =~= params@);
    }
    while i > 0
        invariant
            i <= params.len(),
            param_of(params@, p as nat) == param_of(params@.subrange(0, i as int), p as nat),
        decreases i,
    {
        let e = params[i - 1];
        proof {
            let s = params@.subrange(0, i as int);
            assert(s.last() == params@[i - 1]);
            assert(s.drop_last() =~= params@.subrange(0, i - 1));
        }
        if e.0 == p {
            return Some(e.1);
        }
        i -= 1;
    }
    proof {
        assert(params@.subrange(0, 0).len() == 0);
    }
    None
}

/// The base of buffer `b` in `bases` as (device, offset), the last entry for it.
pub fn base_value(bases: &[(u64, u64, u64)], b: u64) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some(x) ==> base_of(bases@, b as nat) == Some(
            Addr { device: DeviceId(x.0 as nat), offset: x.1 as int },
        ),
        r is None ==> base_of(bases@, b as nat) is None,
{
    let mut i = bases.len();
    proof {
        assert(bases@.subrange(0, i as int) =~= bases@);
    }
    while i > 0
        invariant
            i <= bases.len(),
            base_of(bases@, b as nat) == base_of(bases@.subrange(0, i as int), b as nat),
        decreases i,
    {
        let e = bases[i - 1];
        proof {
            let s = bases@.subrange(0, i as int);
            assert(s.last() == bases@[i - 1]);
            assert(s.drop_last() =~= bases@.subrange(0, i - 1));
        }
        if e.0 == b {
            return Some((e.1, e.2));
        }
        i -= 1;
    }
    proof {
        assert(bases@.subrange(0, 0).len() == 0);
    }
    None
}

/// Whether each entry of `bases` names its own place: entry `i` is buffer `i`'s. The frames that
/// the engine builds are like that, with one entry for each buffer in order, and then a buffer's
/// base is found at its number in one step ([`base_at`]).
#[verifier::opaque]
pub open spec fn bases_indexed(bases: Seq<(u64, u64, u64)>) -> bool {
    forall|i: int| 0 <= i < bases.len() ==> #[trigger] bases[i].0 == i
}

/// In bases where entry `i` is buffer `i`'s, buffer `b`'s base is entry `b`, and a buffer past the
/// end has none.
proof fn lemma_indexed_base(bases: Seq<(u64, u64, u64)>, b: nat)
    requires
        bases_indexed(bases),
    ensures
        b < bases.len() ==> base_of(bases, b) == Some(
            Addr { device: DeviceId(bases[b as int].1 as nat), offset: bases[b as int].2 as int },
        ),
        b >= bases.len() ==> base_of(bases, b) is None,
    decreases bases.len(),
{
    reveal(bases_indexed);
    if bases.len() > 0 {
        let n = bases.len() - 1;
        assert(bases[n as int].0 == n);
        if b != n {
            let d = bases.drop_last();
            assert forall|i: int| 0 <= i < d.len() implies #[trigger] d[i].0 == i by {
                assert(d[i] == bases[i]);
            }
            lemma_indexed_base(d, b);
            if b < n {
                assert(d[b as int] == bases[b as int]);
            }
        }
    }
}

/// Whether each entry of `bases` names its own place ([`bases_indexed`]): one pass, made once a
/// `resolve`.
fn indexed(bases: &[(u64, u64, u64)]) -> (r: bool)
    ensures
        r ==> bases_indexed(bases@),
{
    let mut i: usize = 0;
    while i < bases.len()
        invariant
            i <= bases@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] bases@[j].0 == j,
        decreases bases@.len() - i,
    {
        if bases[i].0 != i as u64 {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(bases_indexed);
    }
    true
}

/// [`base_value`] for bases whose order the caller has proved: one step, without a scan.
pub fn base_in_order(bases: &[(u64, u64, u64)], b: u64) -> (r: Option<(u64, u64)>)
    requires
        bases_indexed(bases@),
    ensures
        r matches Some(x) ==> base_of(bases@, b as nat) == Some(
            Addr { device: DeviceId(x.0 as nat), offset: x.1 as int },
        ),
        r is None ==> base_of(bases@, b as nat) is None,
{
    base_at(bases, b, true)
}

/// [`base_value`], in one step when `indexed` (entry `i` is buffer `i`'s), else by its scan.
fn base_at(bases: &[(u64, u64, u64)], b: u64, indexed: bool) -> (r: Option<(u64, u64)>)
    requires
        indexed ==> bases_indexed(bases@),
    ensures
        r matches Some(x) ==> base_of(bases@, b as nat) == Some(
            Addr { device: DeviceId(x.0 as nat), offset: x.1 as int },
        ),
        r is None ==> base_of(bases@, b as nat) is None,
{
    if !indexed {
        return base_value(bases, b);
    }
    proof {
        lemma_indexed_base(bases@, b as nat);
    }
    if b < bases.len() as u64 {
        let e = bases[b as usize];
        Some((e.1, e.2))
    } else {
        None
    }
}

/// The value of a linear term at frame `f` outside any point: its constant plus its parameter
/// terms.
pub fn eval_flat(l: &LinearData, f: &InvocationFrame) -> (r: Result<i128, UnresolvedKind>)
    ensures
        r matches Ok(v) ==> eval_linear(frame_args(*f), Seq::empty(), l.den()) == Some(v as int),
{
    let ghost args = frame_args(*f);
    let ghost ld = l.den();
    if !l.stride_terms.is_empty() {
        return Err(UnresolvedKind::NeedsPoint);
    }
    let mut acc: i128 = 0;
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            ld == l.den(),
            args == frame_args(*f),
            sum_terms(args, Seq::empty(), ld.terms, i as nat) == Some(acc as int),
        decreases l.terms.len() - i,
    {
        let (c, var) = &l.terms[i];
        let x = match var {
            VarData::Param(p) => match param_value(&f.params, p.0) {
                Some(x) => x,
                None => return Err(UnresolvedKind::NoParam),
            },
            _ => return Err(UnresolvedKind::NeedsPoint),
        };
        let next = match (*c as i128).checked_mul(x as i128) {
            Some(prod) => match acc.checked_add(prod) {
                Some(next) => next,
                None => return Err(UnresolvedKind::Overflow),
            },
            None => return Err(UnresolvedKind::Overflow),
        };
        proof {
            assert(ld.terms[i as int] == (*c as int, var.den()));
        }
        acc = next;
        i += 1;
    }
    let v = match acc.checked_add(l.constant as i128) {
        Some(v) => v,
        None => return Err(UnresolvedKind::Overflow),
    };
    proof {
        assert(ld.stride_terms.len() == 0);
        assert(sum_strides(args, Seq::empty(), ld.stride_terms, 0) == Some(0int));
    }
    Ok(v)
}

/// The value of a term that reads no word, at frame `f`: the same at every memory.
fn eval_free(a: &AffineData, f: &InvocationFrame) -> (r: Result<i128, UnresolvedKind>)
    ensures
        r matches Ok(v) ==> a.den().words.len() == 0 && forall|m: Mem| #[trigger]
            eval_affine(m, frame_args(*f), Seq::empty(), a.den()) == Some(v as int),
{
    if !a.words.is_empty() {
        return Err(UnresolvedKind::ReadsWord);
    }
    let v = eval_flat(&a.linear, f)?;
    proof {
        let ad = a.den();
        assert(ad.words.len() == 0);
        assert forall|m: Mem| #[trigger]
            eval_affine(m, frame_args(*f), Seq::empty(), ad) == Some(v as int) by {
            assert(sum_words(m, frame_args(*f), Seq::empty(), ad.words, 0) == Some(0int));
        }
    }
    Ok(v)
}

/// The values of terms that read no word, at frame `f`.
fn eval_dims(ts: &[AffineData], f: &InvocationFrame) -> (r: Result<Vec<u32>, UnresolvedKind>)
    ensures
        r matches Ok(v) ==> forall|m: Mem| #[trigger]
            dims_eval(m, frame_args(*f), affines_den(ts@), ints(v@)),
        r is Ok ==> forall|g: int|
            0 <= g < ts@.len() ==> (#[trigger] affines_den(ts@)[g]).words.len() == 0,
{
    let ghost args = frame_args(*f);
    let ghost td = affines_den(ts@);
    let mut out: Vec<u32> = Vec::with_capacity(ts.len());
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts.len(),
            out.len() == i,
            args == frame_args(*f),
            td == affines_den(ts@),
            forall|j: int| 0 <= j < i ==> 1 <= #[trigger] out@[j],
            forall|j: int| 0 <= j < i ==> (#[trigger] td[j]).words.len() == 0,
            forall|j: int, m: Mem|
                0 <= j < i ==> #[trigger] eval_affine(m, args, Seq::empty(), td[j]) == Some(
                    out@[j] as int,
                ),
        decreases ts.len() - i,
    {
        let v = eval_free(&ts[i], f)?;
        proof {
            assert(td[i as int] == ts@[i as int].den());
        }
        if v < 1 {
            return Err(UnresolvedKind::DimRange);
        }
        if v >= 0x1_0000_0000 {
            return Err(UnresolvedKind::DimRange);
        }
        out.push(v as u32);
        i += 1;
    }
    proof {
        let od = ints(out@);
        assert forall|m: Mem| #[trigger] dims_eval(m, args, td, od) by {
            assert forall|g: int| 0 <= g < td.len() implies eval_affine(
                m,
                args,
                Seq::empty(),
                #[trigger] td[g],
            ) == Some(od[g]) && 1 <= od[g] < 0x1_0000_0000 by {}
        }
    }
    Ok(out)
}

/// The word one slot gives at frame `f`, if it reads no word and fits.
fn resolve_slot(s: &ArgData, f: &InvocationFrame, ix: bool) -> (r: Result<
    ResolvedWord,
    UnresolvedKind,
>)
    requires
        ix ==> bases_indexed(f.bases@),
    ensures
        r matches Ok(w) ==> slot_word_valid(w.den()) && match s.den() {
            ArgSlot::Ptr { buffer, offset } => offset.words.len() == 0 && forall|m: Mem|
                (#[trigger] eval_affine(m, frame_args(*f), Seq::empty(), offset) matches Some(o)
                    && frame_args(*f).base.contains_key(buffer) && w.den() == SlotWord::Ptr(
                    Some(
                        Addr {
                            device: frame_args(*f).base[buffer].device,
                            offset: frame_args(*f).base[buffer].offset + o,
                        },
                    ),
                )),
            ArgSlot::Scalar { value, width } => value.words.len() == 0 && forall|m: Mem|
                w.den() == SlotWord::Scalar(
                    #[trigger] eval_affine(m, frame_args(*f), Seq::empty(), value),
                    width,
                ),
            ArgSlot::Null => w.den() == SlotWord::Null,
        },
{
    let ghost args = frame_args(*f);
    reveal(slot_word_valid);
    match s {
        ArgData::Ptr { buffer, offset } => {
            let o = eval_free(offset, f)?;
            let (device, base) = match base_at(&f.bases, buffer.0, ix) {
                Some(b) => b,
                None => return Err(UnresolvedKind::NoBase),
            };
            let at = match (base as i128).checked_add(o) {
                Some(at) => at,
                None => return Err(UnresolvedKind::PtrRange),
            };
            if at < 0 {
                return Err(UnresolvedKind::PtrRange);
            }
            if at >= 0x1_0000_0000_0000_0000 {
                return Err(UnresolvedKind::PtrRange);
            }
            let w = ResolvedWord::Ptr { device, offset: at as u64 };
            proof {
                let b = coral_spec::execution::memory::BufferId(buffer.0 as nat);
                assert(args.base.contains_key(b));
                assert(args.base[b] == Addr {
                    device: DeviceId(device as nat),
                    offset: base as int,
                });
            }
            Ok(w)
        },
        ArgData::Scalar { value, width } => {
            let v = eval_free(value, f)?;
            let (lo, hi): (i128, i128) = if *width == 4 {
                (-0x8000_0000, 0x1_0000_0000)
            } else if *width == 8 {
                (-0x8000_0000_0000_0000, 0x1_0000_0000_0000_0000)
            } else {
                return Err(UnresolvedKind::ScalarRange);
            };
            if v < lo {
                return Err(UnresolvedKind::ScalarRange);
            }
            if v >= hi {
                return Err(UnresolvedKind::ScalarRange);
            }
            Ok(ResolvedWord::Scalar { value: v, width: *width })
        },
        ArgData::Null => Ok(ResolvedWord::Null),
    }
}

/// One launch's call at frame `f`, run at `on` in its communicator, if every term reads no word and
/// every word fits.
fn resolve_one(l: &LaunchData, f: &InvocationFrame, on: Option<CommunicatorPlace>, ix: bool) -> (r:
    Result<ResolvedCall, UnresolvedKind>)
    requires
        ix ==> bases_indexed(f.bases@),
    ensures
        r matches Ok(x) ==> forall|m: Mem| #[trigger]
            sent_fits(l.den(), comm_den(on), frame_args(*f), m, sent_of(x)),
{
    let ghost args = frame_args(*f);
    let ghost ld = l.den();
    let ghost m0: Mem = arbitrary();
    proof {
        reveal(LaunchData::den);
    }
    let mut words: Vec<ResolvedWord> = Vec::with_capacity(l.args.len());
    let mut k: usize = 0;
    while k < l.args.len()
        invariant
            k <= l.args.len(),
            words.len() == k,
            ix ==> bases_indexed(f.bases@),
            args == frame_args(*f),
            ld == l.den(),
            ld.slots == l.args@.map_values(|a: ArgData| a.den()),
            forall|j: int| 0 <= j < k ==> slot_word_valid(#[trigger] words@[j].den()),
            forall|j: int|
                0 <= j < k ==> match #[trigger] ld.slots[j] {
                    ArgSlot::Ptr { buffer, offset } => offset.words.len() == 0 && (eval_affine(
                        m0,
                        args,
                        Seq::empty(),
                        offset,
                    ) matches Some(o) && args.base.contains_key(buffer) && words@[j].den()
                        == SlotWord::Ptr(
                        Some(
                            Addr {
                                device: args.base[buffer].device,
                                offset: args.base[buffer].offset + o,
                            },
                        ),
                    )),
                    ArgSlot::Scalar { value, width } => value.words.len() == 0 && words@[j].den()
                        == SlotWord::Scalar(eval_affine(m0, args, Seq::empty(), value), width),
                    ArgSlot::Null => words@[j].den() == SlotWord::Null,
                },
        decreases l.args.len() - k,
    {
        let w = resolve_slot(&l.args[k], f, ix)?;
        proof {
            assert(ld.slots[k as int] == l.args@[k as int].den());
        }
        words.push(w);
        k += 1;
    }
    let grid = eval_dims(&l.grid, f)?;
    let block = eval_dims(&l.block, f)?;
    let code = slice_to_vec(l.digest.as_slice());
    assert(code@ =~= l.digest@);
    let x = ResolvedCall { code, words, grid, block, comm: on };
    proof {
        let s = sent_of(x);
        assert(ld.digest == l.digest@);
        assert(ld.grid == affines_den(l.grid@));
        assert(ld.block == affines_den(l.block@));
        reveal(launch_terms_static);
        assert(launch_terms_static(ld));
        reveal(received);
        assert(s.words =~= received(ld, args, m0));
        reveal(slot_words_valid);
        assert(slot_words_valid(s.words));
        assert forall|m: Mem| #[trigger] sent_fits(ld, comm_den(on), args, m, s) by {
            lemma_received_no_words(ld, args, m0, m);
        }
    }
    Ok(x)
}

/// The place in communicator `c` of a device with the joins `joins`, if it joined it.
fn place_of(joins: &JoinedCommunicators, c: u64) -> (r: Option<CommunicatorPlace>)
    ensures
        joins@.contains_key(CommId(c as nat)) ==> comm_den(r) == Some(
            CommMembership {
                comm: CommId(c as nat),
                rank: joins@[CommId(c as nat)].rank,
                world: joins@[CommId(c as nat)].world,
            },
        ),
{
    let j = joins.get(c)?;
    Some(CommunicatorPlace { comm: j.comm, rank: j.rank, world: j.world })
}

/// The calls of the launches of `x` on device `dev`, in contract order, each its launch's code, its
/// communicator, the words its slots give, its grid and its block at the frame, at every memory. A
/// term that reads a word, needs a point or a parameter or base the frame lacks, or a word that
/// does not fit, is refused by name. A call on a communicator carries the place at which its device
/// joined that communicator, by `joins`, never the launch's own words: the caller has checked that
/// they agree (`joined::parts_refusal`).
pub fn resolve(x: &PackIn, dev: u64, joins: &JoinedCommunicators) -> (r: Result<
    Vec<ResolvedCall>,
    Unresolved,
>)
    requires
        parts_right(pack_denotation(*x).0, DeviceId(dev as nat), joins@),
    ensures
        r matches Ok(v) ==> forall|m: Mem| #[trigger]
            packs(pack_denotation(*x).0, DeviceId(dev as nat), pack_denotation(*x).1, m, sents(v@)),
{
    let ghost ls = pack_denotation(*x).0;
    let ghost args = pack_denotation(*x).1;
    let ghost d = DeviceId(dev as nat);
    // Checked once for each `resolve`: if every buffer's base is at its number, each pointer's base
    // takes one step.
    let ix = indexed(&x.frame.bases);
    let mut out: Vec<ResolvedCall> = Vec::with_capacity(x.launches.len());
    let mut i: usize = 0;
    while i < x.launches.len()
        invariant
            i <= x.launches.len(),
            ls == pack_denotation(*x).0,
            args == pack_denotation(*x).1,
            args == frame_args(*x.frame),
            ix ==> bases_indexed(x.frame.bases@),
            d == DeviceId(dev as nat),
            parts_right(ls, d, joins@),
            ls.len() == x.launches.len(),
            out.len() == on_prefix(ls, d, i as nat).len(),
            forall|t: int, m: Mem|
                0 <= t < out.len() ==> #[trigger] sent_fits(
                    ls[on_prefix(ls, d, i as nat)[t]],
                    comm_at(ls, on_prefix(ls, d, i as nat)[t]),
                    args,
                    m,
                    sent_of(out@[t]),
                ),
        decreases x.launches.len() - i,
    {
        proof {
            lemma_on_prefix_step(ls, d, i as nat);
            assert(ls[i as int] == x.launches@[i as int].den());
            reveal(LaunchData::den);
        }
        if x.launches[i].device == dev {
            let on = match x.launches[i].comm {
                Some(c) => place_of(joins, c),
                None => None,
            };
            proof {
                reveal(parts_right);
                assert(ls[i as int].device == d);
                assert(part_right(ls, i as int, joins@));
                assert(comm_den(on) == comm_at(ls, i as int));
            }
            let one = match resolve_one(&x.launches[i], x.frame, on, ix) {
                Ok(one) => one,
                Err(why) => return Err(Unresolved { launch: i, why }),
            };
            out.push(one);
            proof {
                assert(on_prefix(ls, d, (i + 1) as nat)[out.len() - 1] == i as int);
            }
        }
        i += 1;
    }
    proof {
        let idx = launches_on(ls, d);
        lemma_on_prefix_all(ls, d);
        let ss = sents(out@);
        assert forall|m: Mem| #[trigger] packs(ls, d, args, m, ss) by {
            reveal(packs);
            assert forall|t: int| 0 <= t < ss.len() implies sent_fits(
                ls[idx[t]],
                comm_at(ls, idx[t]),
                args,
                m,
                #[trigger] ss[t],
            ) by {}
        }
    }
    Ok(out)
}

/// The call of launch `l`'s code that receives the words `w`, with no grid, no block and no
/// communicator.
// verus-lint: allow(no-new-open-spec): the denotation of `resolve_three`'s result, as `sent_of` is of `resolve`'s
pub open spec fn three_sent(l: Launch, w: [ResolvedWord; 3]) -> Sent {
    Sent {
        code: l.digest,
        words: w@.map_values(|x: ResolvedWord| x.den()),
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// The index of the one launch of `x` on device `dev`; `None` where it has none or several.
fn lone_launch(x: &PackIn, dev: u64) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < x.launches@.len() && launches_on(
            pack_denotation(*x).0,
            DeviceId(dev as nat),
        ) == seq![k as int],
{
    let ghost ls = pack_denotation(*x).0;
    let ghost d = DeviceId(dev as nat);
    let mut found: Option<usize> = None;
    let mut i: usize = 0;
    while i < x.launches.len()
        invariant
            i <= x.launches.len(),
            ls == pack_denotation(*x).0,
            ls.len() == x.launches.len(),
            d == DeviceId(dev as nat),
            on_prefix(ls, d, i as nat) =~= match found {
                Some(k) => seq![k as int],
                None => Seq::<int>::empty(),
            },
            found matches Some(k) ==> k < i,
        decreases x.launches.len() - i,
    {
        proof {
            lemma_on_prefix_step(ls, d, i as nat);
            assert(ls[i as int] == x.launches@[i as int].den());
            reveal(LaunchData::den);
        }
        if x.launches[i].device == dev {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
        i += 1;
    }
    proof {
        lemma_on_prefix_all(ls, d);
    }
    found
}

/// The three words `w` are what launch `l` receives at every memory, and fit, if each is its slot's
/// as `resolve_slot` gives it.
proof fn lemma_three_words(l: LaunchData, args: Args, w: [ResolvedWord; 3])
    requires
        l.args@.len() == 3,
        forall|j: int|
            0 <= j < 3 ==> slot_word_valid((#[trigger] w@[j]).den()) && match l.args@[j].den() {
                ArgSlot::Ptr { buffer, offset } => offset.words.len() == 0 && forall|m: Mem|
                    (#[trigger] eval_affine(m, args, Seq::empty(), offset) matches Some(o)
                        && args.base.contains_key(buffer) && w@[j].den() == SlotWord::Ptr(
                        Some(
                            Addr {
                                device: args.base[buffer].device,
                                offset: args.base[buffer].offset + o,
                            },
                        ),
                    )),
                ArgSlot::Scalar { value, width } => value.words.len() == 0 && forall|m: Mem|
                    w@[j].den() == SlotWord::Scalar(
                        #[trigger] eval_affine(m, args, Seq::empty(), value),
                        width,
                    ),
                ArgSlot::Null => w@[j].den() == SlotWord::Null,
            },
    ensures
        slot_words_valid(w@.map_values(|x: ResolvedWord| x.den())),
        forall|m: Mem| #[trigger]
            received(l.den(), args, m) == w@.map_values(|x: ResolvedWord| x.den()),
{
    reveal(LaunchData::den);
    reveal(slot_words_valid);
    let ws = w@.map_values(|x: ResolvedWord| x.den());
    let slots = l.den().slots;
    assert(slots == l.args@.map_values(|a: ArgData| a.den()));
    assert forall|m: Mem| #[trigger] received(l.den(), args, m) == ws by {
        reveal(received);
        assert forall|j: int| 0 <= j < 3 implies received(l.den(), args, m)[j] == ws[j] by {
            assert(slots[j] == l.args@[j].den());
            assert(slot_word_valid(w@[j].den()));
        }
        assert(received(l.den(), args, m) =~= ws);
    }
}

/// **The words of the one launch of `x` on device `dev`**, with its index, if it is the only one
/// there and has three slots, no grid, no block and no communicator. This is `resolve` for a copy,
/// without an allocation. `None`: it is no such launch, or `resolve` would refuse it.
pub fn resolve_three(x: &PackIn, dev: u64) -> (r: Option<(usize, [ResolvedWord; 3])>)
    ensures
        r matches Some((k, w)) ==> {
            let (ls, args) = pack_denotation(*x);
            let d = DeviceId(dev as nat);
            &&& k < ls.len() && launches_on(ls, d) == seq![k as int]
            &&& forall|m: Mem| #[trigger] packs(ls, d, args, m, seq![three_sent(ls[k as int], w)])
        },
{
    let k = lone_launch(x, dev)?;
    let l = &x.launches[k];
    if l.comm.is_some() || l.args.len() != 3 || !l.grid.is_empty() || !l.block.is_empty() {
        return None;
    }
    let ix = indexed(&x.frame.bases);
    let (Ok(a), Ok(b), Ok(c)) = (
        resolve_slot(&l.args[0], x.frame, ix),
        resolve_slot(&l.args[1], x.frame, ix),
        resolve_slot(&l.args[2], x.frame, ix),
    ) else {
        return None;
    };
    let w = [a, b, c];
    proof {
        let (ls, args) = pack_denotation(*x);
        let (d, ld) = (DeviceId(dev as nat), l.den());
        reveal(LaunchData::den);
        assert(ls[k as int] == ld);
        assert(ld.grid == affines_den(l.grid@) && ld.block == affines_den(l.block@));
        assert(comm_at(ls, k as int) is None);
        assert forall|j: int| 0 <= j < 3 implies slot_word_valid((#[trigger] w@[j]).den()) by {}
        lemma_three_words(*l, args, w);
        assert forall|m: Mem| #[trigger] packs(ls, d, args, m, seq![three_sent(ld, w)]) by {
            reveal(packs);
            assert(received(ld, args, m) == three_sent(ld, w).words);
        }
    }
    Some((k, w))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::joined::Joined;

    /// **Each call carries its device's own place in the communicator that its launch names**:
    /// another device's launch between two of this device's moves neither, a launch that names none
    /// carries none, and of two communicators each launch has its own.
    #[test]
    fn a_call_carries_its_devices_place_in_its_communicator() {
        let l = |device: u64, rank: u64, comm: Option<u64>| LaunchData {
            kernel: 0,
            rank,
            device,
            digest: vec![0; 32],
            grid: Vec::new(),
            block: Vec::new(),
            peer: None,
            args: Vec::new(),
            comm,
        };
        let launches = [
            l(0, 0, None),
            l(1, 1, Some(7)),
            l(0, 0, Some(7)),
            l(0, 1, Some(9)),
            l(1, 0, Some(9)),
        ];
        let frame = InvocationFrame {
            bases: Vec::new(),
            params: Vec::new(),
        };
        let placed = |dev: u64| -> Vec<Option<CommunicatorPlace>> {
            let first = Joined {
                comm: 7,
                group: vec![1],
                rank: dev,
                world: 2,
            };
            let second = Joined {
                comm: 9,
                group: vec![2],
                rank: 1 - dev,
                world: 2,
            };
            let joins = JoinedCommunicators::none()
                .with(first)
                .and_then(|j| j.with(second))
                .expect("rising");
            let calls = resolve(
                &PackIn {
                    launches: &launches,
                    frame: &frame,
                },
                dev,
                &joins,
            )
            .ok()
            .unwrap();
            calls.iter().map(|c| c.comm).collect()
        };
        let on = |comm: u64, rank: u64| {
            Some(CommunicatorPlace {
                comm,
                rank,
                world: 2,
            })
        };
        assert_eq!(placed(0), [None, on(7, 0), on(9, 1)]);
        assert_eq!(placed(1), [on(7, 1), on(9, 0)]);
    }
}
