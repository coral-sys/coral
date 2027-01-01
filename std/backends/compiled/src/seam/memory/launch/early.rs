//! The weights go to the chips before the first launch (`send_early`). That everything is on the
//! chips before the first request is tested, not proved. Proved is that no byte of the memory
//! becomes wrong by sending early. A weight, however short, is sent as its last piece comes, and
//! the first wait after the uploads is over only when all have come.
//!
//! **No program runs for it, and no byte of the memory changes.** An array is cut out of the host's
//! copy as for a launch (`source`), and its bytes are sent. Once they are known to be on every chip
//! that has the weight, the array is laid in the copy's place, as after a launch (`let_one_go`):
//! only then does the host give its bytes up, if they are many (`Early::keeps`), and only where
//! every packed launch that names a byte of the range takes just that array. Else the arrays are
//! there, and the host's bytes stay for whoever takes them by another type.
//!
//! **An upload after that makes the arrays void** that hold a byte of its range, also while they
//! are on their way, as it does with every array that was cut out of the host's bytes.
//!
//! **An error is the end of the device.** The driver may have begun the copy, and what failed is
//! not to be had again.
use super::super::super::programs::{Call, Loaded};
use super::super::super::lies;
use super::super::super::stopped::{told_after, CallStopped};
use super::super::early::{Early, HearsSent, StayedCopy};
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{Laid, Leaving, RangeContents, Span};
#[cfg(verus_keep_ghost)]
use super::fresh::{calls_grew, lemma_calls_grew, lemma_quiet_grew};
#[cfg(verus_keep_ghost)]
use super::kept::made_apart;
use super::taking::cut_at;
#[cfg(verus_keep_ghost)]
use super::taking::prepared;
use super::Source;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::{is_whole, kind_of};
#[cfg(verus_keep_ghost)]
use crate::own::line::{lemma_quiet_joins, lemma_quiet_none};
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::{did, only_asked};
use crate::own::{DeviceOwner, DeviceValue};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_ranges::LaidId;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramTakesWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// **What sending early leaves**: the memory has the bytes that it had and is right for the owner,
/// of whom only values and calls are others, and the calls ran nothing.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam) open(in crate::seam) spec fn sent_only<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    o2: DeviceOwner<D>,
    c2: RangeContents,
) -> bool {
    &&& c2.wf(o2.view(), c.told().dev) && c2.mem() == c.mem()
    &&& went_on_but_values(o.view(), o2.view(), did::<D>())
}

/// What holds after each step of it, an end too: the owner's calls only grew, and the same ranges
/// were given.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open(super) spec fn goes_on<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    o2: DeviceOwner<D>,
    c2: RangeContents,
) -> bool {
    &&& o2.wf() && calls_grew(o, o2)
    &&& c2.told().dev == c.told().dev && c2.map@.allocations == c.map@.allocations
}

/// Nothing was done.
pub(super) proof fn lemma_none_sent<D: ProgramDriver>(o: DeviceOwner<D>, c: RangeContents)
    requires
        o.wf(),
        c.wf(o.view(), c.told().dev),
    ensures
        sent_only(o, c, o, c),
        goes_on(o, c, o, c),
{
    lemma_quiet_none(o.view().calls, did::<D>());
    lemma_quiet_grew(o, o);
}

/// One step behind another.
pub(super) proof fn lemma_sent_more<D: ProgramDriver>(
    a: (DeviceOwner<D>, RangeContents),
    b: (DeviceOwner<D>, RangeContents),
    c: (DeviceOwner<D>, RangeContents),
)
    requires
        sent_only(a.0, a.1, b.0, b.1),
        goes_on(a.0, a.1, b.0, b.1),
        goes_on(b.0, b.1, c.0, c.1),
    ensures
        goes_on(a.0, a.1, c.0, c.1),
        sent_only(b.0, b.1, c.0, c.1) ==> sent_only(a.0, a.1, c.0, c.1),
{
    lemma_calls_grew(a.0, b.0, c.0);
    if sent_only(b.0, b.1, c.0, c.1) {
        lemma_quiet_joins(a.0.view().calls, b.0.view().calls, c.0.view().calls, did::<D>());
    }
}

/// The owner sent bytes or saw ends, and changed no value.
pub(super) proof fn lemma_owner_only<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    o2: DeviceOwner<D>,
)
    requires
        c.wf(o.view(), c.told().dev),
        o2.wf(),
        went_on(o.view(), o2.view(), did::<D>()),
    ensures
        sent_only(o, c, o2, c),
        goes_on(o, c, o2, c),
{
    lemma_quiet_grew(o, o2);
    assert forall|x: DeviceValue| #[trigger] c.names(x) implies o2.view().values.contains_key(x)
        && o2.view().values[x] == o.view().values[x] by {
        c.lemma_named(o.view(), c.told().dev, x);
    }
    c.lemma_owner_went_on(o.view(), o2.view(), c.told().dev);
}

pub(super) fn lies_whole(place: ProgramPlaceWire) -> (r: bool)
    ensures
        r == is_whole(place),
{
    !matches!(place, ProgramPlaceWire::Cut { .. })
}

impl RangeContents {
    /// The lists of the early weights are others, and nothing that the memory is by.
    proof fn lemma_lists(&self, was: Self, o: OwnerView, dev: DeviceId)
        requires
            was.wf(o, dev),
            *self == (RangeContents { early: self.early, leaving: self.leaving, ..was }),
        ensures
            self.wf(o, dev),
            self.told() == was.told() && self.mem() == was.mem() && self.map@ == was.map@,
    {
        reveal(RangeContents::wf);
    }

    /// The same, whoever owns the values.
    proof fn lemma_only_lists(&self, was: Self)
        requires
            *self == (RangeContents { early: self.early, leaving: self.leaving, ..was }),
        ensures
            self.told() == was.told() && self.mem() == was.mem(),
            forall|o: OwnerView, dev: DeviceId| #[trigger] was.wf(o, dev) ==> self.wf(o, dev),
    {
        assert forall|o: OwnerView, dev: DeviceId| #[trigger] was.wf(o, dev) implies self.wf(
            o,
            dev,
        ) by {
            self.lemma_lists(was, o, dev);
        }
    }

    /// Whether the host has every byte of the range, and no array lies there.
    fn is_all_there(&self, span: Span) -> bool {
        let pieces = self.map.pieces(span.at, span.len);
        let mut there: u64 = 0;
        let mut i: usize = 0;
        while i < pieces.len()
            decreases pieces.len() - i,
        {
            if !self.is_copy(pieces[i].over.id) {
                return false;
            }
            there = there.saturating_add(pieces[i].len);
            i += 1;
        }
        there == span.len
    }

    /// The values of cut `at` of a copy.
    spec fn cut_values(&self, id: LaidId, at: int) -> Seq<(usize, DeviceValue)> {
        if self.laid@.contains_key(id.0) && self.laid@[id.0] is Host && 0 <= at
            < self.laid@[id.0]->cuts@.len() {
            self.laid@[id.0]->cuts@[at].values@
        } else {
            Seq::empty()
        }
    }

    /// The value of place `k` among those of cut `at` of a copy.
    fn cut_value(&self, id: LaidId, at: usize, k: usize) -> (r: Option<DeviceValue>)
        ensures
            r matches Some(x) ==> k < self.cut_values(id, at as int).len() && self.cut_values(
                id,
                at as int,
            )[k as int].1 == x,
            r is None ==> k >= self.cut_values(id, at as int).len(),
    {
        match self.laid.get(&id.0) {
            Some(Laid::Host { cuts, .. }) => {
                if at < cuts.len() && k < cuts[at].values.len() {
                    Some(cuts[at].values[k].1)
                } else {
                    None
                }
            },
            _ => None,
        }
    }

    /// Whether the arrays of a weight are sent already.
    fn is_sent(&self, id: LaidId, takes: &ProgramTakesWire) -> bool {
        match self.laid.get(&id.0) {
            Some(Laid::Host { cuts, .. }) => cut_at(cuts, 0, &takes.array).is_some(),
            _ => true,
        }
    }

    /// **Sends one weight**, if the host has all of it and no array of this type was made of it.
    /// The arrays stay with the host's copy.
    fn send_weight<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        takes: &ProgramTakesWire,
        span: Span,
        early: &mut Early,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
            final(early).waiting@ == old(early).waiting@,
    {
        let ghost (o, c) = (*owner, *self);
        let ghost dev = c.told().dev;
        proof {
            lemma_none_sent(o, c);
        }
        let len = match lies::bytes(&takes.array) {
            Some(len) => len,
            None => return Ok(()),
        };
        if len != span.len || len == 0 || span.at > u64::MAX - len || !lies_whole(
            takes.array.place,
        ) {
            return Ok(());
        }
        self.bring_together(owner, span)?;
        let ghost (o1, c1) = (*owner, *self);
        let id = match self.map.inside_one(span.at, span.len) {
            Some(inside) => inside.id,
            None => return Ok(()),
        };
        if !self.is_whole(span, id) || !self.is_copy(id) || self.is_sent(id, takes) {
            return Ok(());
        }
        let of = self.whose(span);
        if self.no_source(takes, span, of)?.is_some() {
            return Ok(());
        }
        let mut made = Vec::new();
        proof {
            assert(prepared(o1.view(), c1, c1.mem(), dev, made@)) by {
                reveal(prepared);
                reveal(made_apart);
            }
        }
        let found = self.source(owner, takes, span, of, &mut made);
        let ghost (o2, c2) = (*owner, *self);
        let ghost said = found;
        proof {
            assert(goes_on(o1, c1, o2, c2));
            lemma_sent_more((o, c), (o1, c1), (o2, c2));
            if said is Ok {
                reveal(prepared);
                assert(sent_only(o1, c1, o2, c2));
                lemma_sent_more((o, c), (o1, c1), (o2, c2));
            }
        }
        let at = match found? {
            Source::Cut(_, at) => at,
            Source::Laid(_) | Source::Zeros(_) => return Ok(()),
        };
        let mut k: usize = 0;
        let mut first: Option<DeviceValue> = None;
        while let Some(value) = self.cut_value(id, at, k)
            invariant
                *self == c2,
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
            decreases usize::MAX - k,
        {
            let ghost o3 = *owner;
            let gave = owner.send_now(value);
            proof {
                if gave is Ok {
                    lemma_owner_only(o3, *self, *owner);
                } else {
                    reveal(quiet);
                    assert(goes_on(o3, *self, *owner, *self));
                }
                lemma_sent_more((o, c), (o3, *self), (*owner, *self));
            }
            told_after(gave)?;
            if k == 0 {
                first = Some(value);
            }
            if k == usize::MAX {
                return Ok(());
            }
            k += 1;
        }
        if let Some(sent) = first {
            early.went(Leaving { copy: id, span, sent }, k);
        }
        Ok(())
    }

    /// Whether every packed launch that names a byte of a weight takes the array that was sent of
    /// it, cut `at` of its copy.
    fn one_way(&self, sent: &Leaving, at: usize, early: &Early) -> bool {
        match self.laid.get(&sent.copy.0) {
            Some(Laid::Host { cuts, .. }) => at < cuts.len() && early.one_way(
                sent.span,
                &cuts[at].wire,
            ),
            _ => false,
        }
    }

    /// **The host gives its bytes of a weight up before any launch took it**: the array of every
    /// chip that has the weight is there, by the driver's own word.
    fn let_sent_go<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        sent: Leaving,
        at: usize,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            forall|j: int|
                0 <= j < old(self).cut_values(sent.copy, at as int).len() ==> old(
                    owner,
                ).own_arrived((#[trigger] old(self).cut_values(sent.copy, at as int)[j]).1),
        ensures
            final(owner).wf(),
            r is Ok ==> {
                &&& final(self).wf(final(owner).view(), old(self).told().dev)
                &&& final(self).mem() == old(self).mem()
                &&& gave_up(old(owner).view(), final(owner).view(), named(old(self).laid@))
            },
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
            final(self).map@.allocations == old(self).map@.allocations,
            final(self).told().dev == old(self).told().dev,
    {
        self.let_one_go(owner, sent)
    }

    /// **Whether a weight that was sent is on every chip that has it**, or is void by an upload.
    /// Then the host's copy goes, where no launch needs it. With `wait` it is when this returns, or
    /// the device ends.
    fn hand_over<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        sent: Leaving,
        wait: bool,
        early: &Early,
    ) -> (r: Result<bool, CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
    {
        let ghost (o, c) = (*owner, *self);
        proof {
            lemma_none_sent(o, c);
        }
        let at = match self.cut_of(&sent) {
            Some(at) => at,
            None => return Ok(true),
        };
        let mut k: usize = 0;
        let ghost all = c.cut_values(sent.copy, at as int);
        while let Some(value) = self.cut_value(sent.copy, at, k)
            invariant
                *self == c,
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
                all == c.cut_values(sent.copy, at as int),
                k <= all.len(),
                forall|j: int| 0 <= j < k ==> owner.own_arrived((#[trigger] all[j]).1),
            ensures
                k == all.len(),
            decreases usize::MAX - k,
        {
            let ghost o1 = *owner;
            let gave = owner.copied(value, wait);
            proof {
                if gave is Ok {
                    lemma_owner_only(o1, *self, *owner);
                } else {
                    reveal(quiet);
                    assert(goes_on(o1, *self, *owner, *self));
                }
                lemma_sent_more((o, c), (o1, *self), (*owner, *self));
            }
            if !told_after(gave)? {
                return Ok(false);
            }
            if k == usize::MAX {
                return Ok(true);
            }
            k += 1;
        }
        if sent.span.len >= early.keeps && self.one_way(&sent, at, early) {
            let ghost o1 = *owner;
            let went = self.let_sent_go(owner, sent, at);
            proof {
                if went is Ok {
                    assert(sent_only(o1, c, *owner, *self)) by {
                        reveal(gave_up);
                        lemma_quiet_none(o1.view().calls, did::<D>());
                    }
                }
                assert(goes_on(o1, c, *owner, *self));
                lemma_sent_more((o, c), (o1, c), (*owner, *self));
            }
            went?;
        }
        Ok(true)
    }

    /// Hands over the weights at the front of the way that have come. It waits for none.
    fn hand_over_what_came<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        early: &mut Early,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
            final(early).waiting@ == old(early).waiting@,
    {
        let ghost (o, c) = (*owner, *self);
        proof {
            lemma_none_sent(o, c);
        }
        while let Some(first) = early.oldest()
            invariant
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
                early.waiting@ == old(early).waiting@,
            decreases early.going@.len(),
        {
            let ghost (o1, c1) = (*owner, *self);
            let over = self.hand_over(owner, first, false, early);
            proof {
                lemma_sent_more((o, c), (o1, c1), (*owner, *self));
            }
            if !over? {
                early.goes_on(first);
                return Ok(());
            }
        }
        Ok(())
    }

    /// Waits for weights on their way and hands them over: all of them, or with `room` until one
    /// more of so many bytes is not too much.
    fn wait_for_weights<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        early: &mut Early,
        room: Option<u64>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
            final(early).waiting@ == old(early).waiting@,
    {
        let ghost (o, c) = (*owner, *self);
        proof {
            lemma_none_sent(o, c);
        }
        loop
            invariant
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
                early.waiting@ == old(early).waiting@,
            decreases early.going@.len(),
        {
            if let Some(len) = room {
                if !early.is_too_much(len) {
                    return Ok(());
                }
            }
            let first = match early.oldest() {
                Some(first) => first,
                None => return Ok(()),
            };
            let ghost (o1, c1) = (*owner, *self);
            let over = self.hand_over(owner, first, true, early);
            proof {
                lemma_sent_more((o, c), (o1, c1), (*owner, *self));
            }
            over?;
        }
    }

    /// Sends what may be whole, and with `rest` waits until all have come.
    fn send_with<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        early: &mut Early,
        rest: bool,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
    {
        let ghost (o, c) = (*owner, *self);
        self.hand_over_what_came(owner, early)?;
        while let Some(named) = early.waiting.pop_front()
            invariant
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
            decreases early.waiting@.len(),
        {
            if self.is_all_there(named.span) {
                let ghost (o1, c1) = (*owner, *self);
                let room = self.wait_for_weights(owner, early, Some(named.span.len));
                let ghost (o2, c2) = (*owner, *self);
                proof {
                    lemma_sent_more((o, c), (o1, c1), (o2, c2));
                }
                room?;
                let sent = self.send_weight(owner, &named.takes, named.span, early);
                proof {
                    lemma_sent_more((o, c), (o2, c2), (*owner, *self));
                }
                sent?;
            }
        }
        if rest {
            let ghost (o1, c1) = (*owner, *self);
            let all = self.wait_for_weights(owner, early, None);
            proof {
                lemma_sent_more((o, c), (o1, c1), (*owner, *self));
            }
            all?;
        }
        Ok(())
    }

    /// Counts what the host still holds, and names the long copies.
    fn count_stayed(&self, early: &mut Early) {
        let mut on_host: u64 = 0;
        let mut stayed = Vec::new();
        let mut a: usize = 0;
        while a < self.allocations.len()
            decreases self.allocations.len() - a,
        {
            let own = self.allocations[a];
            let pieces = self.map.pieces(own.at, own.len);
            let mut last: Option<u64> = None;
            let mut i: usize = 0;
            while i < pieces.len()
                decreases pieces.len() - i,
            {
                let over = pieces[i].over;
                let known = match last {
                    Some(id) => id == over.id.0,
                    None => false,
                };
                if let Some(Laid::Host { bytes, .. }) = self.laid.get(&over.id.0) {
                    let len = bytes.len() as u64;
                    if !known {
                        on_host = on_host.saturating_add(len);
                        if len >= early.keeps {
                            let at = pieces[i].at.saturating_sub(over.offset);
                            let why = early.why_it_stays(Span { at, len });
                            stayed.push(StayedCopy { bytes: len, why });
                        }
                    }
                }
                last = Some(over.id.0);
                i += 1;
            }
            a += 1;
        }
        early.sent.on_host = on_host;
        early.sent.stayed = stayed;
    }

    /// **Sends the weights that are whole.** `came`: an upload brought these bytes. `None`: this is
    /// a wait, and it is over only when all that were sent have come, with zeros for what a program
    /// takes for good and nobody has written (`unwritten.rs`). The first one that had something to
    /// look at tells what was sent. Never once the device took a launch.
    pub(in crate::seam) fn send_early<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        came: Option<(u64, u64)>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            final(owner).wf(),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
            final(self).told().map.allocations == old(self).told().map.allocations,
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
    {
        let ghost (o, c) = (*owner, *self);
        let ghost dev = c.told().dev;
        proof {
            lemma_none_sent(o, c);
        }
        if self.early.launched || (came.is_none() && !self.early.changed) {
            return Ok(());
        }
        // The lists are out of the memory while it changes. They come back but after an end.

        let mut early = Early::new(self.early.keeps, None);
        core::mem::swap(&mut self.early, &mut early);
        let ghost c1 = *self;
        proof {
            c1.lemma_lists(c, o.view(), dev);
        }
        match came {
            Some((at, len)) => early.bytes_came(Span { at, len }),
            None => early.changed = false,
        }
        self.send_with(owner, &mut early, came.is_none())?;
        if came.is_none() {
            self.count_stayed(&mut early);
            early.tell();
            let ghost (o2, c2) = (*owner, *self);
            let gave = self.lay_unwritten(owner, &mut early);
            proof {
                lemma_sent_more((o, c1), (o2, c2), (*owner, *self));
            }
            gave?;
            early.tell_unwritten();
        }
        let ghost c2 = *self;
        self.early = early;
        proof {
            self.lemma_lists(c2, owner.view(), dev);
        }
        Ok(())
    }

    /// Remembers what a packed launch takes.
    pub(in crate::seam) fn note_takes(&mut self, program: &Loaded, call: &Call)
        ensures
            final(self).told() == old(self).told() && final(self).mem() == old(self).mem(),
            forall|o: OwnerView, dev: DeviceId| #[trigger]
                old(self).wf(o, dev) ==> final(self).wf(o, dev),
    {
        let ghost was = *self;
        self.early.note(program, call);
        proof {
            self.lemma_only_lists(was);
        }
    }

    /// The device took a launch. What is on its way now waits as every long copy does that a launch
    /// took, and nothing more is sent before a launch asks for it.
    pub(in crate::seam) fn launch_went(&mut self)
        ensures
            final(self).told() == old(self).told() && final(self).mem() == old(self).mem(),
            forall|o: OwnerView, dev: DeviceId| #[trigger]
                old(self).wf(o, dev) ==> final(self).wf(o, dev),
    {
        let ghost was = *self;
        if !self.early.launched {
            self.early.launched = true;
            self.early.waiting.clear();
            while let Some(first) = self.early.oldest()
                invariant
                    *self == (RangeContents { early: self.early, leaving: self.leaving, ..was }),
                decreases self.early.going@.len(),
            {
                let goes = match self.cut_of(&first) {
                    Some(at) => first.span.len >= self.early.keeps && self.one_way(
                        &first,
                        at,
                        &self.early,
                    ),
                    None => false,
                };
                if goes {
                    self.leaving.push(first);
                }
            }
        }
        proof {
            self.lemma_only_lists(was);
        }
    }

    /// Keeps copies up to `keeps` bytes on the host, and tells `hears` what was sent early.
    pub(in crate::seam) fn sends_by(&mut self, keeps: u64, hears: Option<Box<dyn HearsSent>>)
        ensures
            final(self).told() == old(self).told() && final(self).mem() == old(self).mem(),
            forall|o: OwnerView, dev: DeviceId| #[trigger]
                old(self).wf(o, dev) ==> final(self).wf(o, dev),
    {
        let ghost was = *self;
        self.early = Early::new(keeps, hears);
        proof {
            self.lemma_only_lists(was);
        }
    }
}

} // verus!
