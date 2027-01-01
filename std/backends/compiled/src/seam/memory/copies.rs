//! **Between the host and the ranges**: an upload changes the host's copy, and a readback is of a
//! copy of the host's or of one array.
use super::super::spread;
use super::super::words;
use super::super::words::{told, CallStopped};
use super::super::CompiledSlot;
use super::names::RangeAsker;
use super::{copy_of, lost, on_chip, refused, Laid, LaidArray, RangeContents, Span};
use coral_backend_compiled_driver::driver::ProgramDriver;
use crate::own::{DeviceOwner, ReadTicket, Watch};
use coral_backend_compiled_ranges::{Inside, PieceOver};
use coral_plan_schema::program::ProgramArrayWire;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use super::copy_moves::{lemma_copy_written, lemma_written_is_laid, written};
#[cfg(verus_keep_ghost)]
use super::given_up::{cuts_beside, fewer_cuts, gave_up, is_beside, lemma_bytes_may_lie};
#[cfg(verus_keep_ghost)]
use super::launch::sources::is_inside;
#[cfg(verus_keep_ghost)]
use super::view::*;
#[cfg(verus_keep_ghost)]
use super::CutArray;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::{did, read_began, DeviceValue};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::behind_copy;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// What a readback has to do.
pub(crate) enum ReadPlan {
    /// The host had the bytes.
    Bytes(Vec<u8>),
    /// They come from the device.
    Begun(Reading),
}

/// A readback that was begun.
pub(crate) struct Reading {
    /// The one read of the value, from one chip that has all of it.
    pub(crate) read: ReadTicket,
    /// Which bytes of the value were asked for.
    pub(crate) asked: PartAsked,
}

/// **The readback brings what the memory `m` has on the range `at`**: it is one read of the driver,
/// and the part that was asked for, cut out of what the array of that read held, is these bytes.
#[verifier::opaque]
pub(in crate::seam) open spec fn brings(r: Reading, o: OwnerView, m: Mem, at: MemRange) -> bool {
    let n = r.read.at();
    let (wire, from, len) = r.asked@;
    &&& is_whole(wire.place)
    &&& o.reads.contains_key(n) && 0 <= o.reads[n] < o.calls.len()
    &&& o.calls[o.reads[n]] matches CallMade::Read { array } && 0 <= from && 0 <= len && from + len
        <= array.bytes.len() && holds_at(m, at, array.bytes.subrange(from, from + len))
}

/// Once the bytes of the read were taken, what [`PartAsked::bytes`] cuts out of them is what the
/// memory had.
// verus-lint: allow(bytes): what an array holds
pub(in crate::seam) proof fn lemma_brought(
    r: Reading,
    o: OwnerView,
    m: Mem,
    at: MemRange,
    came: Seq<u8>,
    own: Seq<u8>,
)
    requires
        brings(r, o, m, at),
        came == o.calls[o.reads[r.read.at()]]->Read_array.bytes,
        own == came.subrange(r.asked@.1, r.asked@.1 + r.asked@.2),
    ensures
        holds_at(m, at, own),
{
    reveal(brings);
}

} // verus!
verus! {

/// A part of a value, as bytes of the whole.
pub(crate) struct PartAsked {
    wire: ProgramArrayWire,
    from: usize,
    len: usize,
}

impl PartAsked {
    /// The value, and where the part lies in it.
    pub(in crate::seam) closed spec fn view(&self) -> (ProgramArrayWire, int, int) {
        (self.wire, self.from as int, self.len as int)
    }

    /// The bytes that were asked for, of the value `all`. `None` when it has another length than
    /// the program says.
    pub(in crate::seam) fn bytes(&self, mut all: Vec<u8>) -> (r: Option<Vec<u8>>)
        ensures
            r matches Some(own) ==> self@.1 + self@.2 <= all@.len() && own@ == all@.subrange(
                self@.1,
                self@.1 + self@.2,
            ),
    {
        if super::super::lies::bytes(&self.wire)? != all.len() as u64 {
            return None;
        }
        if self.from == 0 && self.len == all.len() {
            assert(all@ =~= all@.subrange(0, all@.len() as int));
            return Some(all);
        }
        let end = self.from.checked_add(self.len)?;
        if end > all.len() {
            return None;
        }
        let ghost whole = all@;
        all.truncate(end);
        let own = all.split_off(self.from);
        assert(own@ =~= whole.subrange(self@.1, self@.1 + self@.2));
        Some(own)
    }
}

/// Bytes `new` in place of as many of `all` from byte `at` on.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn put_over(all: Seq<u8>, at: int, new: Seq<u8>) -> Seq<u8> {
    all.subrange(0, at) + new + all.subrange(at + new.len(), all.len() as int)
}

/// Writes `new` over the bytes of `all` from `at` on. `false`, and nothing is written: they do not
/// lie in it.
fn write_at(all: &mut Vec<u8>, at: usize, new: &[u8]) -> (done: bool)
    ensures
        done == (at + new@.len() <= old(all)@.len()),
        final(all)@ == if done {
            put_over(old(all)@, at as int, new@)
        } else {
            old(all)@
        },
{
    // Asked first, so that a sum that does not fit is known to be past the end.
    let had = all.len();
    let Some(end) = at.checked_add(new.len()) else {
        return false;
    };
    if end > had {
        return false;
    }
    let ghost before = all@;
    let (_, behind) = all.as_mut_slice().split_at_mut(at);
    let (part, _) = behind.split_at_mut(new.len());
    part.copy_from_slice(new);
    proof {
        assert(all@ =~= put_over(before, at as int, new@));
    }
    true
}

/// `len` bytes of `bytes` from `from` on.
pub(super) fn part(bytes: &[u8], from: u64, len: u64) -> (own: Option<&[u8]>)
    ensures
        own is Some <==> from + len <= bytes@.len(),
        own matches Some(own) ==> own@ == bytes@.subrange(from as int, from + len),
{
    // Asked first, so that a number that does not fit is known to be past the end.
    let had = bytes.len();
    let (Ok(from), Ok(len)) = (usize::try_from(from), usize::try_from(len)) else {
        return None;
    };
    let to = from.checked_add(len)?;
    if to > had {
        return None;
    }
    Some(slice_subrange(bytes, from, to))
}

} // verus!
verus! {

/// The owner gave up values, and all else of it is as it was: its driver got no call.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam) open spec fn only_values(o: OwnerView, o2: OwnerView) -> bool {
    o2 == (OwnerView { values: o2.values, ..o })
}

impl RangeContents {
    /// **Takes the host's bytes for a range.** They go to the device with the first launch that
    /// takes them. A slot for one copy gives its bytes away only once nothing speaks against the
    /// upload, so a refusal leaves them in it.
    ///
    /// **They may lie over a part of an array.** Plans of other sizes share a range, so a short
    /// block comes to lie where a long result of another plan was, which nobody reads any more.
    /// Whoever does ask for that array, or for bytes of both, is refused: an argument and a
    /// readback are of one array or of the host's bytes.
    pub(in crate::seam) fn upload<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        at: u64,
        slot: &mut CompiledSlot,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                let (dev, new) = (old(self).told().dev, old(slot).is().bytes);
                let at = MemRange { device: dev, base: at as nat, len: new.len() };
                &&& new.len() == old(slot).range.len()
                &&& final(self).told().dev == dev && final(self).wf(final(owner).view(), dev)
                &&& final(self).told().map.allocations == old(self).told().map.allocations
                &&& final(self).mem() == mem_of(
                    old(self).told().laid.push(LaidBytes { at, bytes: new }),
                )
                &&& only_values(old(owner).view(), final(owner).view())
                &&& behind_copy(old(slot).is(), final(slot).is()) && final(slot).of == old(slot).of
            },
            r matches Err(why) ==> why.lost_it() || *final(self) == *old(self) && *final(owner)
                == *old(owner) && *final(slot) == *old(slot),
            // Whatever comes of it, an end too:
            final(self).told().dev == old(self).told().dev,
            final(self).told().map.allocations == old(self).told().map.allocations,
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
    {
        let len = slot.range.length();
        proof {
            lemma_goes_on::<D>(owner.view(), owner.view());
        }
        if len == 0 {
            return refused(words::NO_BYTES);
        }
        let span = Span { at, len };
        if !self.map.inside(at, len) {
            return Err(self.refusal(words::OUTSIDE, RangeAsker::Upload, span));
        }
        if let Some(inside) = self.map.inside_one(at, len) {
            if self.is_copy(inside.id) {
                self.forget_cuts(owner, span)?;
                proof {
                    reveal(fewer_cuts);
                    reveal(gave_up);
                }
                return self.write_into(owner, span, inside, slot);
            }
        }
        let bytes = slot.give_bytes();
        if bytes.len() as u64 != len {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        }
        let cuts = Vec::new();
        proof {
            let o = owner.view();
            lemma_bytes_may_lie(o, self.laid@, self.told().dev, span, bytes, cuts);
            reveal(gave_up);
        }
        self.lay(owner, span, Laid::Host { bytes, cuts })
    }

    /// Writes a slot's bytes into the copy that has all of them, once no cut of it shares a byte
    /// with them.
    fn write_into<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &DeviceOwner<D, W>,
        span: Span,
        inside: Inside,
        slot: &mut CompiledSlot,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(self).wf(owner.view(), old(self).told().dev),
            span.len > 0,
            forall|a: int|
                span.at <= a < span.at + span.len ==> #[trigger] old(self).map@.of.contains_key(a)
                    && old(self).map@.of[a].id == inside.id && old(self).map@.of[a].at
                    + inside.offset == span.at && inside.offset + span.len <= old(
                    self,
                ).map@.of[a].len,
            old(self).laid@.contains_key(inside.id.0) && old(self).laid@[inside.id.0] is Host,
            cuts_beside(old(self).map@, old(self).laid@, span),
        ensures
            r is Ok ==> {
                let (dev, new) = (old(self).told().dev, old(slot).is().bytes);
                let at = MemRange { device: dev, base: span.at as nat, len: span.len as nat };
                &&& new.len() == span.len
                &&& final(self).told().dev == dev && final(self).wf(owner.view(), dev)
                &&& final(self).map@ == old(self).map@
                &&& final(self).mem() == mem_of(
                    old(self).told().laid.push(LaidBytes { at, bytes: new }),
                )
                &&& behind_copy(old(slot).is(), final(slot).is()) && final(slot).of == old(slot).of
            },
            r matches Err(why) ==> why.lost_it(),
            final(self).map@ == old(self).map@ && final(self).told().dev == old(self).told().dev,
    {
        let from = lost(usize::try_from(inside.offset).ok())?;
        let mut copy = self.take_copy(inside.id)?;
        let ghost had = copy;
        let new = slot.give_bytes();
        let written = write_at(&mut copy.bytes, from, &new);
        let ghost it = Laid::Host { bytes: copy.bytes, cuts: copy.cuts };
        self.put_back(inside.id, copy);
        if !written || new.len() as u64 != span.len {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        }
        proof {
            let (t, laid) = (old(self).told(), old(self).laid@);
            reveal(RangeContents::wf);
            let x = span.at as int;
            assert(old(self).map@.of.contains_key(x));
            assert(t.map == old(self).map@);
            assert(t.map.of[x].id == inside.id);
            assert(laid[t.map.of[x].id.0]->cuts@ == had.cuts@);
            assert forall|c: int| 0 <= c < had.cuts@.len() implies beside(
                #[trigger] had.cuts@[c],
                inside.offset as int,
                new@.len() as int,
            ) by {
                reveal(cuts_beside);
                assert(is_beside(laid[t.map.of[x].id.0]->cuts@[c], t.map.of[x].at as int, span));
            }
            let t2 = lemma_written(t, laid, owner.view(), span, inside, new@, it);
            assert(self.laid@ =~= laid.insert(inside.id.0, it));
            self.told = Ghost(t2);
        }
        Ok(())
    }
}

/// The cut shares no byte with the `len` bytes of its copy from `from` on.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
spec fn beside(c: CutArray, from: int, len: int) -> bool {
    c.from + size_of(kind_of(c.wire)) <= from || from + len <= c.from
}

/// **The invariant after bytes were written into a copy in place**, and the memory: that of the
/// list with the bytes laid over their range. Gives the array of the copy.
proof fn lemma_written(
    t: ToldRanges,
    laid: Map<u64, Laid>,
    o: OwnerView,
    span: Span,
    over: Inside,
    new: Seq<u8>,
    it: Laid,
) -> (t2: ToldRanges)
    requires
        memory_right(o, t, laid),
        span.len > 0 && new.len() == span.len,
        forall|a: int|
            span.at <= a < span.at + span.len ==> #[trigger] t.map.of.contains_key(a)
                && t.map.of[a].id == over.id && t.map.of[a].at + over.offset == span.at
                && over.offset + span.len <= t.map.of[a].len,
        laid.contains_key(over.id.0),
        laid[over.id.0] matches Laid::Host { bytes: had, cuts } && it matches Laid::Host {
            bytes: has,
            cuts: same,
        } && same == cuts && has@ == put_over(had@, over.offset as int, new) && forall|c: int|
            0 <= c < cuts@.len() ==> beside(
                #[trigger] cuts@[c],
                over.offset as int,
                new.len() as int,
            ),
    ensures
        memory_right(o, t2, laid.insert(over.id.0, it)),
        t2.map == t.map && t2.dev == t.dev && t2.ids == t.ids,
        mem_of(t2.laid) == mem_of(
            t.laid.push(
                LaidBytes {
                    at: MemRange { device: t.dev, base: span.at as nat, len: span.len as nat },
                    bytes: new,
                },
            ),
        ),
{
    assert(tells(t) && list_right(t) && entries_hold(o, t, laid)) by {
        reveal(memory_right);
    }
    let i = lemma_inside(t, span.at, span.len, over);
    assert(laid_whole(t.laid[i])) by {
        reveal(list_right);
    }
    lemma_host_bytes(o, t, laid, over.id, i);
    let at = MemRange { device: t.dev, base: span.at as nat, len: span.len as nat };
    let a = LaidBytes { at, bytes: new };
    let from = over.offset as int;
    assert(it->Host_bytes@ =~= written(t.laid[i], from, new).bytes);
    lemma_copy_written(o, t, laid, i, from, new, it);
    assert forall|x: Addr| #[trigger] covers(a, x) implies newest(t.laid, x) == Some(i) by {
        assert(x == on(t.dev, x.offset));
        assert(t.map.of.contains_key(x.offset));
        lemma_told_at(t, i, x.offset);
    }
    lemma_written_is_laid(t.laid, i, from, a);
    ToldRanges { laid: t.laid.update(i, written(t.laid[i], from, new)), ..t }
}

} // verus!
verus! {

/// The part lies in a copy of the host's.
spec fn in_copy(laid: Map<u64, Laid>, part: PieceOver) -> bool {
    laid.contains_key(part.over.id.0) && laid[part.over.id.0] is Host
}

/// The bytes that the copy has on the part.
spec fn copy_has(laid: Map<u64, Laid>, part: PieceOver) -> Seq<u8> {
    laid[part.over.id.0]->Host_bytes@.subrange(part.over.offset as int, part.over.offset + part.len)
}

/// The first `n` parts lie in copies of the host's, and `all`, which begins at address `base`, has
/// on each the bytes of its copy. Where none of these parts lies it is zero.
#[verifier::opaque]
spec fn filled(
    laid: Map<u64, Laid>,
    parts: Seq<PieceOver>,
    n: int,
    base: int,
    all: Seq<u8>,
) -> bool {
    &&& 0 <= n <= parts.len()
    &&& forall|k: int| 0 <= k < n ==> in_copy(laid, #[trigger] parts[k])
    &&& forall|k: int|
        0 <= k < n ==> base <= (#[trigger] parts[k]).at && parts[k].at - base + parts[k].len
            <= all.len() && all.subrange(parts[k].at - base, parts[k].at - base + parts[k].len)
            == copy_has(laid, parts[k])
    &&& forall|j: int|
        0 <= j < all.len() && !in_parts(parts.take(n), base + j) ==> #[trigger] all[j] == 0
}

/// Zeros, before any part is written.
proof fn lemma_filled_none(laid: Map<u64, Laid>, parts: Seq<PieceOver>, base: int, all: Seq<u8>)
    requires
        forall|j: int| 0 <= j < all.len() ==> #[trigger] all[j] == 0,
    ensures
        filled(laid, parts, 0, base, all),
{
    reveal(filled);
}

/// `new`, written where part `n` lies, stands there, and the bytes on each part before it stay.
proof fn lemma_next_piece(parts: Seq<PieceOver>, n: int, base: int, all: Seq<u8>, new: Seq<u8>)
    requires
        0 <= n < parts.len() && new.len() == parts[n].len,
        base <= parts[n].at && parts[n].at - base + new.len() <= all.len(),
        forall|k: int|
            0 <= k < n ==> base <= (#[trigger] parts[k]).at && parts[k].at + parts[k].len
                <= parts[n].at,
    ensures
        put_over(all, parts[n].at - base, new).len() == all.len(),
        put_over(all, parts[n].at - base, new).subrange(
            parts[n].at - base,
            parts[n].at - base + parts[n].len,
        ) == new,
        forall|k: int|
            0 <= k < n ==> put_over(all, parts[n].at - base, new).subrange(
                (#[trigger] parts[k]).at - base,
                parts[k].at - base + parts[k].len,
            ) == all.subrange(parts[k].at - base, parts[k].at - base + parts[k].len),
{
    let next = put_over(all, parts[n].at - base, new);
    assert(next.subrange(parts[n].at - base, parts[n].at - base + parts[n].len) =~= new);
    assert forall|k: int| 0 <= k < n implies next.subrange(
        (#[trigger] parts[k]).at - base,
        parts[k].at - base + parts[k].len,
    ) == all.subrange(parts[k].at - base, parts[k].at - base + parts[k].len) by {
        let at = parts[k].at - base;
        assert(next.subrange(at, at + parts[k].len) =~= all.subrange(at, at + parts[k].len));
    }
}

/// Where none of the first `n + 1` parts lies, zeros stay zeros.
proof fn lemma_next_zeros(parts: Seq<PieceOver>, n: int, base: int, all: Seq<u8>, new: Seq<u8>)
    requires
        0 <= n < parts.len() && new.len() == parts[n].len,
        base <= parts[n].at && parts[n].at - base + new.len() <= all.len(),
        forall|j: int|
            0 <= j < all.len() && !in_parts(parts.take(n), base + j) ==> #[trigger] all[j] == 0,
    ensures
        forall|j: int|
            0 <= j < all.len() && !in_parts(parts.take(n + 1), base + j) ==> #[trigger] put_over(
                all,
                parts[n].at - base,
                new,
            )[j] == 0,
{
    let next = put_over(all, parts[n].at - base, new);
    assert forall|j: int|
        0 <= j < all.len() && !in_parts(parts.take(n + 1), base + j) implies #[trigger] next[j]
        == 0 by {
        reveal(in_parts);
        assert(!in_part(parts.take(n + 1), n, base + j));
        assert forall|k: int| !#[trigger] in_part(parts.take(n), k, base + j) by {
            assert(!in_part(parts.take(n + 1), k, base + j));
        }
        assert(all[j] == 0);
    }
}

/// The next part is written behind the ones before it.
proof fn lemma_filled_next(
    laid: Map<u64, Laid>,
    parts: Seq<PieceOver>,
    n: int,
    base: int,
    all: Seq<u8>,
)
    requires
        filled(laid, parts, n, base, all),
        n < parts.len(),
        in_copy(laid, parts[n]),
        copy_has(laid, parts[n]).len() == parts[n].len,
        base <= parts[n].at,
        parts[n].at - base + parts[n].len <= all.len(),
        forall|j: int, k: int|
            0 <= j < k < parts.len() ==> (#[trigger] parts[j]).at + parts[j].len <= (
            #[trigger] parts[k]).at,
    ensures
        filled(
            laid,
            parts,
            n + 1,
            base,
            put_over(all, parts[n].at - base, copy_has(laid, parts[n])),
        ),
{
    reveal(filled);
    let new = copy_has(laid, parts[n]);
    lemma_next_piece(parts, n, base, all, new);
    lemma_next_zeros(parts, n, base, all, new);
}

/// **The host's bytes of each part, and zeros between them, are what the memory has on the range.**
proof fn lemma_gathered_holds(
    it: &RangeContents,
    o: OwnerView,
    dev: DeviceId,
    parts: Seq<PieceOver>,
    all: LaidBytes,
)
    requires
        it.wf(o, dev),
        all.at.device == dev && laid_whole(all),
        all.at.base + all.at.len <= u64::MAX + 1,
        parts_of(it.told().map, all.at.base as int, all.at.len as int, parts),
        filled(it.laid@, parts, parts.len() as int, all.at.base as int, all.bytes),
    ensures
        holds_at(it.mem(), all.at, all.bytes),
{
    let t = it.told();
    it.lemma_parts(o, dev);
    it.lemma_else_zeros(o, dev, all.at);
    reveal(parts_of);
    assert(put_together(t, parts, all)) by {
        reveal(put_together);
        assert(parts.take(parts.len() as int) =~= parts);
        assert forall|k: int, i: int|
            #![trigger parts[k], t.ids[i]]
            0 <= k < parts.len() && 0 <= i < t.laid.len() && t.ids[i] == Some(
                parts[k].over.id,
            ) implies has_part(all, parts[k], t.laid[i]) by {
            reveal(filled);
            assert(in_copy(it.laid@, parts[k]));
            lemma_host_bytes(o, t, it.laid@, parts[k].over.id, i);
        }
        assert forall|x: Addr| #[trigger]
            covers(all, x) && !in_parts(parts, x.offset) implies byte_at(all, x) == 0 by {
            reveal(filled);
            let j = x.offset - all.at.base;
            assert(all.bytes[j] == 0);
        }
    }
    assert forall|i: int| 0 <= i < t.laid.len() implies laid_whole(#[trigger] t.laid[i]) by {
        reveal(list_right);
    }
    lemma_gathered(t, parts, all);
    lemma_has_holds(it.mem(), all);
}

/// **A range inside an array of the chips**: each value of the array has all of the array's bytes,
/// and those of the range are the memory's.
proof fn lemma_array_part(
    it: &RangeContents,
    o: OwnerView,
    dev: DeviceId,
    span: Span,
    over: Inside,
    k: int,
)
    requires
        it.wf(o, dev),
        span.len > 0,
        is_inside(it.map@, span, over),
        it.laid@.contains_key(over.id.0),
        it.laid@[over.id.0] matches Laid::Array(array) && 0 <= k < array.values@.len(),
    ensures
        ({
            let array = it.laid@[over.id.0]->Array_0;
            let own = o.values[array.values@[k].1];
            &&& is_whole(array.wire.place)
            &&& o.values.contains_key(array.values@[k].1) && own.bytes is Some
            &&& over.offset + span.len <= own.bytes->0.len()
            &&& holds_at(
                it.mem(),
                MemRange { device: dev, base: span.at as nat, len: span.len as nat },
                own.bytes->0.subrange(over.offset as int, over.offset + span.len),
            )
        }),
{
    let t = it.told();
    it.lemma_parts(o, dev);
    assert(t.map == it.map@);
    assert forall|a: int|
        span.at <= a < span.at + span.len implies #[trigger] t.map.of.contains_key(a)
        && t.map.of[a].id == over.id && t.map.of[a].at + over.offset == span.at && over.offset
        + span.len <= t.map.of[a].len by {
        reveal(is_inside);
    }
    let i = lemma_inside(t, span.at, span.len, over);
    assert(laid_whole(t.laid[i])) by {
        reveal(list_right);
    }
    assert(entry_holds(o, t, it.laid@, i)) by {
        reveal(list_right);
        reveal(entries_hold);
        assert(t.ids[i] == Some(over.id));
    }
    reveal(holds_all);
    reveal(values_hold);
    let part = cut(t.laid[i], over.offset as int, span.len as int);
    assert(it.laid@[over.id.0]->Array_0.values@[k].0 < o.chips);
    lemma_has_holds(it.mem(), part);
}

/// An array that the memory has is what it holds on the array's range.
proof fn lemma_has_holds(m: Mem, a: LaidBytes)
    requires
        mem_has(m, a),
        laid_whole(a),
    ensures
        holds_at(m, a.at, a.bytes),
{
    reveal(mem_has);
    reveal(holds_at);
    let r = a.at;
    assert forall|i: int| 0 <= i < a.bytes.len() implies {
        &&& #[trigger] m.bytes.contains_key(Addr { device: r.device(), offset: r.base() + i })
        &&& m.bytes[Addr { device: r.device(), offset: r.base() + i }] == a.bytes[i]
    } by {
        let x = Addr { device: r.device(), offset: r.base() + i };
        assert(r.addrs().contains(x));
        assert(covers(a, x));
        assert(byte_at(a, x) == a.bytes[i]);
    }
    assert(a.bytes.len() == r.len);
}

/// A copy of the host's has the bytes of each array of the list that has its number.
proof fn lemma_host_bytes(o: OwnerView, t: ToldRanges, laid: Map<u64, Laid>, id: LaidId, i: int)
    requires
        entries_hold(o, t, laid),
        list_right(t),
        0 <= i < t.laid.len(),
        t.ids[i] == Some(id),
        laid.contains_key(id.0) && laid[id.0] is Host,
    ensures
        laid[id.0]->Host_bytes@ == t.laid[i].bytes,
{
    reveal(list_right);
    assert(entry_holds(o, t, laid, i)) by {
        reveal(entries_hold);
        assert(t.ids[i] is Some);
    }
    reveal(holds_all);
}

/// What `RangeMap::pieces` says of the parts of a range: each is one, they stand in the order of
/// their addresses, and they leave no byte of an array out.
#[verifier::opaque]
pub(super) open spec fn parts_of(v: RangeView, at: int, len: int, parts: Seq<PieceOver>) -> bool {
    &&& forall|k: int| 0 <= k < parts.len() ==> part_of(v.of, at, at + len, #[trigger] parts[k])
    &&& forall|j: int, k: int|
        0 <= j < k < parts.len() ==> (#[trigger] parts[j]).at + parts[j].len <= (
        #[trigger] parts[k]).at
    &&& forall|a: int| #[trigger] v.of.contains_key(a) && at <= a < at + len ==> in_parts(parts, a)
}

impl RangeContents {
    /// The bytes of `span`, if no part of an array lies there: the host's, and zeros where nothing
    /// was laid.
    pub(super) fn gathered(&self, span: Span, pieces: &[PieceOver]) -> (r: Option<Vec<u8>>)
        requires
            span.at + span.len <= u64::MAX,
            parts_of(self.told().map, span.at as int, span.len as int, pieces@),
        ensures
            r matches Some(all) ==> all@.len() == span.len && forall|o: OwnerView, dev: DeviceId|
             #[trigger]
                self.wf(o, dev) ==> holds_at(
                    self.mem(),
                    MemRange { device: dev, base: span.at as nat, len: span.len as nat },
                    all@,
                ),
    {
        let Ok(len) = usize::try_from(span.len) else {
            return None;
        };
        let mut all: Vec<u8> = vec![0; len];
        proof {
            assert forall|j: int| 0 <= j < all@.len() implies #[trigger] all@[j] == 0 by {
                assert(cloned(0u8, all@[j]));
            }
            lemma_filled_none(self.laid@, pieces@, span.at as int, all@);
        }
        let mut i: usize = 0;
        while i < pieces.len()
            invariant
                i <= pieces@.len(),
                all@.len() == span.len,
                parts_of(self.told().map, span.at as int, span.len as int, pieces@),
                filled(self.laid@, pieces@, i as int, span.at as int, all@),
            decreases pieces@.len() - i,
        {
            let piece = pieces[i];
            let Some(Laid::Host { bytes, .. }) = self.laid.get(&piece.over.id.0) else {
                return None;
            };
            let own = part(bytes, piece.over.offset, piece.len)?;
            let before = piece.at.checked_sub(span.at)?;
            let Ok(to) = usize::try_from(before) else {
                return None;
            };
            let ghost before_it = all@;
            if !write_at(&mut all, to, own) {
                return None;
            }
            proof {
                assert(in_copy(self.laid@, piece));
                assert(own@ == copy_has(self.laid@, piece));
                assert(forall|j: int, k: int|
                    0 <= j < k < pieces@.len() ==> (#[trigger] pieces@[j]).at + pieces@[j].len <= (
                    #[trigger] pieces@[k]).at) by {
                    reveal(parts_of);
                }
                lemma_filled_next(self.laid@, pieces@, i as int, span.at as int, before_it);
            }
            i += 1;
        }
        proof {
            assert forall|o: OwnerView, dev: DeviceId| #[trigger] self.wf(o, dev) implies holds_at(
                self.mem(),
                MemRange { device: dev, base: span.at as nat, len: span.len as nat },
                all@,
            ) by {
                let at = MemRange { device: dev, base: span.at as nat, len: span.len as nat };
                lemma_gathered_holds(self, o, dev, pieces@, LaidBytes { at, bytes: all@ });
            }
        }
        Some(all)
    }
}

} // verus!
verus! {

/// **What came of a readback that was asked for.** `value` is the array that the driver was asked
/// to read.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam) open spec fn read_right<D: ProgramDriver>(
    o: OwnerView,
    o2: OwnerView,
    m: Mem,
    at: MemRange,
    plan: ReadPlan,
) -> bool {
    match plan {
        ReadPlan::Bytes(bytes) => o2 == o && holds_at(m, at, bytes@),
        ReadPlan::Begun(r) => brings(r, o2, m, at) && exists|value: DeviceValue| #[trigger]
            read_began(o, o2, value, r.read.at(), did::<D>()),
    }
}

/// Read `n` is of a value of the list.
#[verifier::opaque]
spec fn reads_one_of(
    values: Seq<(usize, DeviceValue)>,
    o: OwnerView,
    o2: OwnerView,
    n: nat,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    exists|k: int| 0 <= k < values.len() && #[trigger] read_began(o, o2, values[k].1, n, file_did)
}

/// The read of the value that chip `chip` has is one of a value of the list.
proof fn lemma_read_in(
    values: Seq<(usize, DeviceValue)>,
    chip: usize,
    value: DeviceValue,
    o: OwnerView,
    o2: OwnerView,
    n: nat,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        exists|k: int| 0 <= k < values.len() && #[trigger] values[k] == (chip, value),
        read_began(o, o2, value, n, file_did),
    ensures
        exists|k: int|
            0 <= k < values.len() && #[trigger] read_began(o, o2, values[k].1, n, file_did),
{
    let k = choose|k: int| 0 <= k < values.len() && #[trigger] values[k] == (chip, value);
    assert(read_began(o, o2, values[k].1, n, file_did));
}

/// Begins to read an array, from the first chip that has it. Every array of the memory lies whole
/// on its chips, so that one read brings all of it.
fn read_array<D: ProgramDriver, W: Watch>(owner: &mut DeviceOwner<D, W>, array: &LaidArray) -> (r:
    Result<ReadTicket, CallStopped>)
    requires
        old(owner).wf(),
    ensures
        final(owner).wf(),
        r matches Ok(read) ==> reads_one_of(
            array.values@,
            old(owner).view(),
            final(owner).view(),
            read.at(),
            did::<D>(),
        ),
        r matches Err(why) ==> why.lost_it() || went_on(
            old(owner).view(),
            final(owner).view(),
            did::<D>(),
        ),
        old(owner).view().calls.is_prefix_of(final(owner).view().calls),
{
    proof {
        lemma_goes_on::<D>(owner.view(), owner.view());
    }
    let chip = lost(spread::reader(&array.wire, owner.chips()))?;
    let value = lost(on_chip(&array.values, chip))?;
    let begun = owner.read(value);
    proof {
        lemma_goes_on::<D>(old(owner).view(), owner.view());
    }
    let read = told(begun)?;
    proof {
        reveal(reads_one_of);
        lemma_read_in(
            array.values@,
            chip,
            value,
            old(owner).view(),
            owner.view(),
            read.at(),
            did::<D>(),
        );
    }
    Ok(read)
}

/// A read of a value of an array that has the range brings the memory's bytes.
proof fn lemma_brings<D: ProgramDriver>(
    it: &RangeContents,
    o: OwnerView,
    o2: OwnerView,
    span: Span,
    over: Inside,
    n: nat,
    r: Reading,
)
    requires
        it.wf(o, it.told().dev),
        span.len > 0,
        is_inside(it.map@, span, over),
        it.laid@.contains_key(over.id.0),
        it.laid@[over.id.0] matches Laid::Array(array) && r.asked@.0.place == array.wire.place
            && reads_one_of(array.values@, o, o2, n, did::<D>()),
        r.read.at() == n,
        r.asked@.1 == over.offset && r.asked@.2 == span.len,
    ensures
        brings(
            r,
            o2,
            it.mem(),
            MemRange { device: it.told().dev, base: span.at as nat, len: span.len as nat },
        ),
        it.wf(o2, it.told().dev),
        exists|value: DeviceValue| #[trigger] read_began(o, o2, value, r.read.at(), did::<D>()),
{
    let dev = it.told().dev;
    let values = it.laid@[over.id.0]->Array_0.values@;
    reveal(reads_one_of);
    let k = choose|k: int|
        0 <= k < values.len() && #[trigger] read_began(o, o2, values[k].1, n, did::<D>());
    lemma_array_part(it, o, dev, span, over, k);
    reveal(read_began);
    reveal(brings);
    assert forall|x: DeviceValue| #[trigger] it.names(x) implies o2.values.contains_key(x)
        && o2.values[x] == o.values[x] by {
        it.lemma_named(o, dev, x);
    }
    it.lemma_owner_went_on(o, o2, dev);
}

/// The memory is as right for an owner that went on.
proof fn lemma_went_on<D: ProgramDriver>(it: &RangeContents, o: OwnerView, o2: OwnerView)
    requires
        it.wf(o, it.told().dev),
        went_on(o, o2, did::<D>()),
    ensures
        it.wf(o2, it.told().dev),
{
    assert forall|x: DeviceValue| #[trigger] it.names(x) implies o2.values.contains_key(x)
        && o2.values[x] == o.values[x] by {
        it.lemma_named(o, it.told().dev, x);
    }
    it.lemma_owner_went_on(o, o2, it.told().dev);
}

impl RangeContents {
    /// **Begins to read a range.** Only the whole of an array is ever read from the device, and a
    /// part is cut from what came.
    pub(in crate::seam) fn read<D: ProgramDriver, W: Watch>(
        &mut self,
        owner: &mut DeviceOwner<D, W>,
        at: u64,
        len: u64,
    ) -> (r: Result<ReadPlan, CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            *final(self) == *old(self),
            final(owner).wf(),
            r matches Ok(plan) ==> final(self).wf(final(owner).view(), final(self).told().dev)
                && read_right::<D>(
                old(owner).view(),
                final(owner).view(),
                old(self).mem(),
                MemRange { device: old(self).told().dev, base: at as nat, len: len as nat },
                plan,
            ),
            r matches Err(why) ==> why.lost_it() || final(self).wf(
                final(owner).view(),
                final(self).told().dev,
            ) && went_on(old(owner).view(), final(owner).view(), did::<D>()),
            // Whatever comes of it, an end too:
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
    {
        let ghost o = owner.view();
        proof {
            lemma_stood::<D>(o);
            lemma_goes_on::<D>(o, o);
        }
        if len == 0 {
            return refused(words::NO_BYTES);
        }
        let span = Span { at, len };
        if !self.map.inside(at, len) {
            return Err(self.refusal(words::OUTSIDE, RangeAsker::Readback, span));
        }
        let pieces = self.map.pieces(at, len);
        proof {
            assert(parts_of(self.told().map, at as int, len as int, pieces@)) by {
                reveal(parts_of);
            }
        }
        if let Some(bytes) = self.gathered(span, &pieces) {
            return Ok(ReadPlan::Bytes(bytes));
        }
        let Some(inside) = self.map.inside_one(at, len) else {
            return Err(self.refusal(words::READ_SEVERAL, RangeAsker::Readback, span));
        };
        proof {
            assert(is_inside(self.map@, span, inside)) by {
                reveal(is_inside);
            }
        }
        let Some(Laid::Array(array)) = self.laid.get(&inside.id.0) else {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        };
        let asked = PartAsked {
            wire: copy_of(&array.wire),
            from: lost(usize::try_from(inside.offset).ok())?,
            len: lost(usize::try_from(len).ok())?,
        };
        proof {
            self.lemma_array_whole(o, inside.id);
        }
        let read = match read_array(owner, array) {
            Ok(read) => read,
            Err(why) => {
                proof {
                    if !why.lost_it() {
                        lemma_went_on::<D>(self, o, owner.view());
                    }
                }
                return Err(why);
            },
        };
        let ghost n = read.at();
        let begun = Reading { read, asked };
        proof {
            lemma_brings::<D>(self, o, owner.view(), span, inside, n, begun);
        }
        Ok(ReadPlan::Begun(begun))
    }

    /// No array of the memory is cut over the chips.
    proof fn lemma_array_whole(&self, o: OwnerView, id: LaidId)
        requires
            self.wf(o, self.told().dev),
            self.laid@.contains_key(id.0) && self.laid@[id.0] is Array,
        ensures
            is_whole(self.laid@[id.0]->Array_0.wire.place),
    {
        let i = self.lemma_at_number(o, self.told().dev, id);
        reveal(holds_all);
        reveal(values_hold);
    }
}

/// The calls of an owner that went on, or that began a read, go on from those before.
proof fn lemma_goes_on<D: ProgramDriver>(o: OwnerView, o2: OwnerView)
    ensures
        o.calls.is_prefix_of(o.calls),
        went_on(o, o2, did::<D>()) ==> o.calls.is_prefix_of(o2.calls),
        forall|value: DeviceValue, n: nat| #[trigger]
            read_began(o, o2, value, n, did::<D>()) ==> o.calls.is_prefix_of(o2.calls),
{
    reveal(quiet);
    assert(o.calls =~= o.calls.subrange(0, o.calls.len() as int));
    assert forall|value: DeviceValue, n: nat| #[trigger]
        read_began(o, o2, value, n, did::<D>()) implies o.calls.is_prefix_of(o2.calls) by {
        reveal(read_began);
        let front = o2.calls.drop_last();
        assert(front.subrange(0, o.calls.len() as int) =~= o2.calls.subrange(
            0,
            o.calls.len() as int,
        ));
    }
}

/// An owner that nobody asked for anything went on.
proof fn lemma_stood<D: ProgramDriver>(o: OwnerView)
    ensures
        went_on(o, o, did::<D>()),
{
    reveal(quiet);
}

} // verus!
