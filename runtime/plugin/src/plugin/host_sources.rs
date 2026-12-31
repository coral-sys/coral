//! Where a host unit's source bytes come from, and under which address. A device's log speaks of
//! addresses, so every source needs one, and one address must never have two contents
//! (`names_honest` in `host.rs`). A source is a [`LiveHostSlice`]: bytes and address in one value,
//! which only this crate makes, so no caller can pair bytes with another range. [`HostAddresses`]
//! makes them for bytes of the process's heap: a record's inbox ([`HostAddresses::name`]) or a
//! weight that a host unit of record 0 reads ([`HostAddresses::weight`]), each under a fresh name
//! that no memory and no other name has.
use crate::plugin::backend::DevRange;
use crate::plugin::checkpoint::file::PinnedTensor;
use coral_collections::pieces::BytePieces;
use coral_runtime_submission::registration::RegisteredSession;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DeviceId, MemRange};
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;

pub mod built_of;

verus! {

// ---------------------------------------------------------------- One source
/// **Host bytes and their address**, borrowed for `'a`. Copies and parts of it say the same bytes
/// at the same addresses.
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::{backend::DevRange, host_sources::LiveHostSlice};
/// let s = LiveHostSlice { bytes: coral_collections::pieces::BytePieces::one(&[1, 2]), at: DevRange::new(0, 4096, 2), sid: vstd::prelude::Ghost::assume_new() };
/// ```
pub struct LiveHostSlice<'a> {
    bytes: BytePieces<'a>,
    at: DevRange,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    sid: Ghost<SessionId>,
}

impl<'a> View for LiveHostSlice<'a> {
    type V = Seq<u8>;

    // verus-lint: allow(bytes): a source is host bytes
    closed spec fn view(&self) -> Seq<u8> {
        self.bytes@
    }
}

impl<'a> Clone for LiveHostSlice<'a> {
    fn clone(&self) -> (r: Self)
        ensures
            r == *self,
    {
        *self
    }
}

impl<'a> Copy for LiveHostSlice<'a> {

}

/// `(r, b)` is a part of `whole`: a range inside its range, with the bytes it has there.
// verus-lint: allow(no-new-open-spec): the one statement of a part, which the session's proofs read
// verus-lint: allow(bytes): host bytes, as the core memory model's Mem.bytes holds them
pub open spec fn part_of(whole: (DevRange, Seq<u8>), r: MemRange, b: Seq<u8>) -> bool {
    &&& r.device() == whole.0.device() && whole.0.base() <= r.base() && r.base() + r.len
        <= whole.0.base() + whole.0.len()
    &&& whole.1.len() == whole.0.len() && b == whole.1.subrange(
        r.base() - whole.0.base(),
        r.base() - whole.0.base() + r.len,
    )
}

impl<'a> LiveHostSlice<'a> {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        self.bytes@.len() == self.at.len() && self.at.base() + self.at.len() <= u64::MAX
    }

    /// Its host range.
    pub closed spec fn range(&self) -> DevRange {
        self.at
    }

    /// The session whose sources gave it.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid@
    }

    /// Its host range.
    pub fn at(&self) -> (r: DevRange)
        ensures
            r == self.range(),
            r.len() == self@.len(),
    {
        proof {
            use_type_invariant(self);
        }
        self.at
    }

    /// Its bytes, where they lie: a weight's are in the files, a tensor in a place.
    pub fn bytes(&self) -> (b: BytePieces<'a>)
        ensures
            b@ == self@,
            b@.len() == self.range().len(),
    {
        proof {
            use_type_invariant(self);
        }
        self.bytes
    }

    /// Its `len` bytes from `off`, at their own address. `None`: they are not all inside.
    pub fn part(&self, off: usize, len: usize) -> (r: Option<LiveHostSlice<'a>>)
        ensures
            r is Some <==> off + len <= self@.len(),
            r matches Some(p) ==> p.range().len() == len && p.range().base() == self.range().base()
                + off && p.sid() == self.sid() && part_of((self.range(), self@), p.range()@, p@),
    {
        proof {
            use_type_invariant(self);
        }
        let n = self.bytes.len();
        if off > n || len > n - off {
            return None;
        }
        let base = self.at.base_addr().checked_add(off as u64)?;
        let bytes = self.bytes.part(off, len)?;
        Some(
            LiveHostSlice {
                bytes,
                at: DevRange::new(self.at.device_id(), base, len as u64),
                sid: self.sid,
            },
        )
    }
}

// ---------------------------------------------------------------- The names
/// **A name starts at a multiple of this.** It is no backend's number, and the claim asks for none:
/// a name is an address of host memory, which `bases_aligned` of core/spec leaves out. It lets a
/// reader count: between two addresses there are only so many names, by which the examples of
/// `tests/witness` know where each one lies. Any number but 0 would do.
pub const NAME_ALIGN: u64 = 256;

/// Every range of `rs` ends at or below `n`.
#[verifier::opaque]
pub open spec fn ranges_below(rs: Seq<DevRange>, n: int) -> bool {
    forall|i: int| 0 <= i < rs.len() ==> (#[trigger] rs[i]).base() + rs[i].len() <= n
}

/// The names of `log` start at `start` or above and end at `next` or below, each starts after the
/// one before it starts and ends (an empty one too, so two entries never have one address), and
/// each has as many bytes as its range.
// verus-lint: allow(bytes): host bytes, as the core memory model's Mem.bytes holds them
#[verifier::opaque]
pub open spec fn names_ok(log: Seq<(DevRange, Seq<u8>)>, start: int, next: int) -> bool {
    &&& forall|n: int|
        0 <= n < log.len() ==> start <= (#[trigger] log[n]).0.base() < next && log[n].0.base()
            + log[n].0.len() <= next && log[n].1.len() == log[n].0.len()
    &&& forall|n: int, m: int|
        0 <= n < m < log.len() ==> (#[trigger] log[n]).0.base() < (#[trigger] log[m]).0.base()
            && log[n].0.base() + log[n].0.len() <= log[m].0.base()
}

/// **The one maker of names in a session**: a counter that only grows, from above every address
/// given when the session opened. Only `StartupArena::freeze` makes one, from the registered
/// session, which it uses up, so a session has one, above all of its memory. Not `Clone`: a copy
/// would give one name twice.
///
/// ```compile_fail,E0624
/// use coral_runtime_plugin::plugin::{host_sources::HostAddresses, registration::SessionAuthority};
/// let names = HostAddresses::above(SessionAuthority::open().close(), 0);
/// ```
pub struct HostAddresses {
    start: u64,
    next: u64,
    /// Whether record 0 is over, after which no weight gets a name.
    loaded: bool,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    sid: Ghost<SessionId>,
    /// Every name given, with its bytes, in order.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    log: Ghost<Seq<(DevRange, Seq<u8>)>>,
}

impl HostAddresses {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        1 <= self.start <= self.next && names_ok(self.log@, self.start as int, self.next as int)
            && (self.log@.len() == 0 ==> self.start == self.next)
    }

    /// Every address given at open is below, and every name starts here or above. It only moves in
    /// `reserve`, before the first name.
    pub closed spec fn start(&self) -> int {
        self.start as int
    }

    /// The next name starts here or above, and every earlier one ends here or below.
    pub closed spec fn next(&self) -> int {
        self.next as int
    }

    /// Whether record 0 is over, after which no weight gets a name.
    pub closed spec fn loaded(&self) -> bool {
        self.loaded
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid@
    }

    /// Every name given, with its bytes, in order.
    // verus-lint: allow(bytes): host bytes, as the core memory model's Mem.bytes holds them
    pub closed spec fn names(&self) -> Seq<(DevRange, Seq<u8>)> {
        self.log@
    }

    /// The invariant, for proofs that have the names as a ghost value.
    pub closed spec fn wf(&self) -> bool {
        self.inv()
    }

    /// The invariant holds of the names the running code has.
    pub fn kept(&self)
        ensures
            self.wf(),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// What it says: the names lie in order between the start and the next one, each with as many
    /// bytes as its range.
    pub proof fn lemma_names(&self)
        requires
            self.wf(),
        ensures
            1 <= self.start() <= self.next(),
            names_ok(self.names(), self.start(), self.next()),
    {
    }

    /// Where the first name may start: with `first_free` it bounds every name.
    pub fn first_start(&self) -> (n: u64)
        ensures
            n == self.start(),
    {
        self.start
    }

    /// Where the next name may start.
    pub fn first_free(&self) -> (n: u64)
        ensures
            n == self.next(),
    {
        self.next
    }

    /// The names of the session that `session` belongs to, above address `end`, the highest at
    /// which any memory of the session ends, whatever its device id. `None`: no number is above it.
    /// Only `StartupArena::freeze` calls it.
    pub(super) fn above(session: RegisteredSession, end: u64) -> (r: Option<HostAddresses>)
        ensures
            r matches Some(n) ==> n.sid() == session.sid() && n.names().len() == 0 && end
                < n.start() == n.next() && !n.loaded(),
    {
        proof {
            reveal(names_ok);
        }
        // One more, so that an empty range at the end of the others is below the names too.
        let next = end.checked_add(1)?;
        Some(
            HostAddresses {
                start: next,
                next,
                loaded: false,
                sid: Ghost(session.sid()),
                log: Ghost(Seq::empty()),
            },
        )
    }

    /// **`room` addresses for a home that has no name yet**: an inbox's or a weight's home while
    /// the session opens. They lie above every address given and every range reserved before, and
    /// below every name. No unit reads there: a record names each of its inboxes and weights before
    /// it uses their homes. `None`: the numbers are used up, and nothing changed. Once a name is
    /// given the start stays, and the range lies above that name.
    pub fn reserve(&mut self, room: u64) -> (r: Option<u64>)
        ensures
            r matches Some(a) ==> old(self).next() <= a && a as int % NAME_ALIGN as int == 0 && a
                + room < final(self).next() && final(self).start() == (if old(self).names().len()
                == 0 {
                final(self).next()
            } else {
                old(self).start()
            }),
            r is None ==> *final(self) == *old(self),
            final(self).names() == old(self).names() && final(self).sid() == old(self).sid()
                && final(self).loaded() == old(self).loaded(),
    {
        proof {
            use_type_invariant(&*self);
        }
        let (base, next) = self.next_range(room)?;
        proof {
            reveal(names_ok);
            if self.log@.len() > 0 {
                assert(self.start <= self.log@[0].0.base() < self.next);
            }
        }
        // The next one is where the first one was: no name was given.
        let start = if self.start == self.next {
            next
        } else {
            self.start
        };
        *self = HostAddresses { start, next, loaded: self.loaded, sid: self.sid, log: self.log };
        Some(base)
    }

    /// The next `room` addresses that nothing has, from a multiple of `NAME_ALIGN`, and where the
    /// counter goes: one past them, so that the next range starts after this one's end, also when
    /// this one is empty. `None`: the numbers are used up.
    fn next_range(&self, room: u64) -> (r: Option<(u64, u64)>)
        ensures
            r matches Some(x) ==> self.next() <= x.0 && x.0 as int % NAME_ALIGN as int == 0 && x.0
                + room < x.1,
    {
        let over = self.next % NAME_ALIGN;
        let base = if over == 0 {
            self.next
        } else {
            self.next.checked_add(NAME_ALIGN - over)?
        };
        let next = base.checked_add(room)?.checked_add(1)?;
        Some((base, next))
    }

    /// `bytes` under the next name, on host `host_id`, with `room` addresses to itself from its
    /// first. For a weight (`weight`) only until record 0 is over.
    fn fresh<'a>(&mut self, host_id: u64, bytes: BytePieces<'a>, room: u64, weight: bool) -> (r:
        Option<LiveHostSlice<'a>>)
        ensures
            final(self).start() == old(self).start() && final(self).sid() == old(self).sid(),
            r matches Some(s) ==> s@ == bytes@ && s.sid() == old(self).sid() && s.range().device()
                == DeviceId(host_id as nat) && s.range().len() == bytes@.len() && old(self).next()
                <= s.range().base() && s.range().base() as int % NAME_ALIGN as int == 0
                && s.range().base() + room < final(self).next() && s.range().len() <= room
                && s.range().base() < final(self).next() && final(self).names() == old(
                self,
            ).names().push((s.range(), bytes@)) && final(self).loaded() == old(self).loaded(),
            r is Some && weight ==> !old(self).loaded(),
            r is None ==> *final(self) == *old(self),
    {
        proof {
            use_type_invariant(&*self);
        }
        if weight && self.loaded {
            return None;
        }
        let len = bytes.len() as u64;
        if len > room {
            return None;
        }
        let (base, next) = self.next_range(room)?;
        let at = DevRange::new(host_id, base, len);
        proof {
            reveal(names_ok);
        }
        *self =
        HostAddresses {
            start: self.start,
            next,
            loaded: self.loaded,
            sid: self.sid,
            log: Ghost(self.log@.push((at, bytes@))),
        };
        Some(LiveHostSlice { bytes, at, sid: self.sid })
    }

    /// **`bytes` under a name of its own** on host `host_id`, which no memory and no other name
    /// has. The next name starts `room` addresses on or later: an inbox keeps its home's whole
    /// size, however few bytes one record puts there. `None`: the bytes are more than `room`, or
    /// the numbers are used up, and nothing changed.
    pub fn name<'a>(&mut self, host_id: u64, bytes: &'a [u8], room: u64) -> (r: Option<
        LiveHostSlice<'a>,
    >)
        ensures
            final(self).start() == old(self).start() && final(self).sid() == old(self).sid(),
            r matches Some(s) ==> s@ == bytes@ && s.sid() == old(self).sid() && s.range().device()
                == DeviceId(host_id as nat) && s.range().len() == bytes@.len() && old(self).next()
                <= s.range().base() && s.range().base() as int % NAME_ALIGN as int == 0
                && s.range().base() + room < final(self).next() && s.range().len() <= room
                && s.range().base() < final(self).next() && final(self).names() == old(
                self,
            ).names().push((s.range(), bytes@)) && final(self).loaded() == old(self).loaded(),
            r is None ==> *final(self) == *old(self),
    {
        self.fresh(host_id, BytePieces::one(bytes), room, false)
    }

    /// **A weight's bytes under a name of its own**, for the host unit of record 0 that puts them,
    /// or a part of them, into a staging slot. The next name starts `room` addresses on or later,
    /// as for `name`. `None`: record 0 is over (`close_weights`), the bytes are more than `room`,
    /// or the numbers are used up, and nothing changed. It promises which bytes the name has, but
    /// neither that they are a weight of the model nor that any memory holds them.
    pub fn weight<'a>(&mut self, host_id: u64, tensor: &PinnedTensor<'a>, room: u64) -> (r: Option<
        LiveHostSlice<'a>,
    >)
        ensures
            final(self).start() == old(self).start() && final(self).sid() == old(self).sid(),
            r matches Some(s) ==> !old(self).loaded() && s@ == tensor@ && s.sid() == old(self).sid()
                && s.range().device() == DeviceId(host_id as nat) && s.range().len()
                == tensor@.len() && old(self).next() <= s.range().base() && s.range().base() as int
                % NAME_ALIGN as int == 0 && s.range().base() + room < final(self).next()
                && s.range().len() <= room && s.range().base() < final(self).next()
                && final(self).names() == old(self).names().push((s.range(), tensor@))
                && !final(self).loaded(),
            r is None ==> *final(self) == *old(self),
    {
        self.fresh(host_id, tensor.bytes(), room, true)
    }

    /// **The end of record 0**: from here on `weight` gives nothing.
    pub fn close_weights(&mut self)
        ensures
            final(self).loaded(),
            final(self).start() == old(self).start() && final(self).next() == old(self).next()
                && final(self).sid() == old(self).sid(),
            final(self).names() == old(self).names(),
    {
        proof {
            use_type_invariant(&*self);
        }
        *self =
        HostAddresses {
            start: self.start,
            next: self.next,
            loaded: true,
            sid: self.sid,
            log: self.log,
        };
    }
}

// ---------------------------------------------------------------- One address, one content
/// The bytes `b` at `r` are a part of a name of `names`.
// verus-lint: allow(bytes): host bytes, as the core memory model's Mem.bytes holds them
#[verifier::opaque]
pub open spec fn gave(names: Seq<(DevRange, Seq<u8>)>, r: MemRange, b: Seq<u8>) -> bool {
    exists|n: int| 0 <= n < names.len() && part_of(#[trigger] names[n], r, b)
}

/// **One address, one content**: parts of names agree at every address both have. `names_honest` of
/// a session is this at each pair of units.
// verus-lint: allow(bytes): host bytes, as the core memory model's Mem.bytes holds them
pub proof fn lemma_one_content(
    l: (Seq<(DevRange, Seq<u8>)>, int, int),
    x: (MemRange, Seq<u8>, int),
    y: (MemRange, Seq<u8>, int),
)
    requires
        names_ok(l.0, l.1, l.2),
        gave(l.0, x.0, x.1) && gave(l.0, y.0, y.1),
        0 <= x.2 < x.1.len() && 0 <= y.2 < y.1.len(),
        x.0.device() == y.0.device() && x.0.base() + x.2 == y.0.base() + y.2,
    ensures
        x.1[x.2] == y.1[y.2],
{
    reveal(gave);
    reveal(names_ok);
    let n = choose|n: int| 0 <= n < l.0.len() && part_of(#[trigger] l.0[n], x.0, x.1);
    let m = choose|m: int| 0 <= m < l.0.len() && part_of(#[trigger] l.0[m], y.0, y.1);
    assert(n == m);
}

/// **No name meets a range given at open**, whatever their device ids: so no slot, outbox or home
/// shares an address with a record's bytes (`sources_apart`).
pub proof fn lemma_name_meets_nothing(
    given: Seq<DevRange>,
    l: (Seq<(DevRange, Seq<u8>)>, int, int),
    n: int,
    g: int,
)
    requires
        names_ok(l.0, l.1, l.2),
        ranges_below(given, l.1 - 1),
        0 <= n < l.0.len() && 0 <= g < given.len(),
    ensures
        l.0[n].0.addrs().disjoint(given[g].addrs()),
        given[g].base() + given[g].len() < l.0[n].0.base(),
{
    reveal(ranges_below);
    reveal(names_ok);
    assert(given[g].base() + given[g].len() <= l.1 - 1);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{HostAddresses, NAME_ALIGN};
    use crate::plugin::checkpoint::{file::CheckpointFile, CheckpointFormat, FormatError, TensorEntry};
    use coral_runtime_submission::registration::SessionAuthority;
    use crate::plugin::checkpoint::pieces::file_digest;

    /// A session's names above address `end`.
    fn names(end: u64) -> Option<HostAddresses> {
        HostAddresses::above(SessionAuthority::open().close(), end)
    }

    #[test]
    fn no_name_is_given_twice_and_none_meets_memory() {
        // The last byte given at open is 5009.
        let mut n = names(5010).unwrap();
        // The second is empty, the third has 1 byte in a home of 300.
        let firsts: Vec<u64> = [(300, 300), (0, 0), (1, 300), (2, 2)]
            .map(|(len, room)| n.name(0, &vec![7; len], room).unwrap().at().base_addr())
            .to_vec();
        assert_eq!(firsts, [5120, 5632, 5888, 6400]);
        assert!(firsts.iter().all(|a| a % NAME_ALIGN == 0));
        assert!(n.name(0, &[0; 3], 2).is_none(), "more bytes than room");
    }

    #[test]
    fn the_end_of_the_numbers_is_a_refusal_that_changes_nothing() {
        let mut n = names(u64::MAX - 256).unwrap();
        assert!(n.name(0, &[1], 200).is_some());
        let before = n.first_free();
        assert!(n.name(0, &[1], 200).is_none());
        assert_eq!(n.first_free(), before);
        assert!(names(u64::MAX).is_none(), "no number is above it");
    }

    #[test]
    fn homes_reserved_at_open_lie_apart_and_below_every_name() {
        let mut n = names(5010).unwrap();
        // Two inboxes of 100 and 0 bytes, and a weight of 1 GiB.
        let homes = [100, 0, 1 << 30].map(|room| n.reserve(room).unwrap());
        assert_eq!(homes, [5120, 5376, 5632]);
        let first = n.name(0, &[1], 1).unwrap().at().base_addr();
        assert!(
            first > homes[2] + (1 << 30),
            "the first name is above the weight's home"
        );
        // The start went up with each range reserved, and stays once there is a name.
        assert_eq!(n.first_start(), homes[2] + (1 << 30) + 1);
        let before = n.first_free();
        assert!(n.reserve(u64::MAX - 5000).is_none(), "no numbers left");
        assert_eq!(n.first_free(), before);
    }

    #[test]
    fn a_part_keeps_its_address_and_its_bytes() {
        let mut n = names(0).unwrap();
        let s = n.name(3, &[1, 2, 3, 4], 4).unwrap();
        let p = s.part(1, 2).unwrap();
        assert_eq!(
            (
                p.bytes().to_vec().as_slice(),
                p.at().device_id(),
                p.at().base_addr()
            ),
            (&[2, 3][..], 3, s.at().base_addr() + 1)
        );
        assert_eq!(p.part(1, 1).unwrap().bytes().to_vec(), [3]);
        assert!(
            s.part(4, 0).is_some()
                && s.part(2, 3).is_none()
                && s.part(5, 0).is_none()
                && s.part(1, usize::MAX).is_none()
        );
    }

    /// A format whose file is one tensor of bytes and no header.
    struct Whole;

    impl CheckpointFormat for Whole {
        fn prefix_len() -> usize {
            0
        }

        fn header_len(_prefix: &[u8]) -> Option<u64> {
            Some(0)
        }

        fn open(_header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
            let shape = vec![file_len];
            Ok(vec![TensorEntry {
                name: vec![b'w'],
                dtype: vec![b'b'],
                shape,
                elem_bytes: 1,
                lo: 0,
                hi: file_len,
            }])
        }
    }

    #[test]
    fn a_weight_is_a_pinned_files_and_gets_no_name_after_record_0() {
        let pin = file_digest(&[5, 6]);
        let file = CheckpointFile::<Whole>::check(vec![], vec![5, 6], &pin).unwrap();
        assert!(file.pinned(0, &[0; 32]).is_none(), "another digest");
        assert!(file.pinned(1, &pin).is_none(), "no such tensor");
        let w = file.pinned(0, &pin).unwrap();
        let mut n = names(0).unwrap();
        let a = n.name(0, &[1], 1).unwrap();
        let s = n.weight(0, &w, 4).unwrap();
        assert_eq!(s.bytes().to_vec(), [5, 6]);
        assert!(a.at().base_addr() < s.at().base_addr());
        assert_eq!(
            n.first_free(),
            s.at().base_addr() + 5,
            "one past the room, not the bytes"
        );
        assert!(n.weight(0, &w, 1).is_none(), "more bytes than room");
        n.close_weights();
        assert!(n.weight(0, &w, 4).is_none());
        assert!(n.name(0, &[1], 1).is_some(), "an inbox still gets one");
    }
}
