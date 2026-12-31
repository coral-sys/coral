//! **The communicators of one device** ([`Comms`]): which were joined, which ended, and what the
//! end of one still needs.
use vstd::prelude::*;

verus! {

/// What is known of a communicator's abort when somebody waited for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortSeen {
    /// It did not begin.
    NotBegun,
    /// It began, and has not ended: the library may still use the communicator.
    Running,
    /// It ended well: the library is done with the communicator.
    EndedOk,
    /// It ended with an error, or its thread did not start.
    EndedErr,
}

/// The communicators of one device, by number.
pub struct Comms {
    /// For each that was joined, whether it ended.
    ended: Vec<bool>,
}

impl Comms {
    /// For each communicator that was joined, whether it ended.
    pub closed spec fn ended(&self) -> Seq<bool> {
        self.ended@
    }

    /// If one that was joined has not ended, it has a number that is open.
    pub proof fn lemma_some_open(&self) -> (c: u64)
        requires
            self.ended().len() <= u64::MAX,
            !(forall|c: int| 0 <= c < self.ended().len() ==> #[trigger] self.ended()[c]),
        ensures
            c < self.ended().len() && !self.ended()[c as int],
    {
        let c = choose|c: int| 0 <= c < self.ended().len() && !#[trigger] self.ended()[c];
        c as u64
    }

    /// No communicator yet.
    pub fn new() -> (r: Comms)
        ensures
            r.ended().len() == 0,
    {
        Comms { ended: Vec::new() }
    }

    /// Whether this device joined a communicator, ended or not.
    pub fn joined_any(&self) -> (r: bool)
        ensures
            r <==> self.ended().len() > 0,
    {
        !self.ended.is_empty()
    }

    /// The number of the communicator that was just joined.
    pub fn joined(&mut self) -> (c: u64)
        ensures
            c == old(self).ended().len() && final(self).ended() == old(self).ended().push(false),
    {
        let c = self.ended.len() as u64;
        self.ended.push(false);
        c
    }

    /// Whether communicator `c` was joined here and has not ended.
    pub fn is_open(&self, c: u64) -> (r: bool)
        ensures
            r <==> c < self.ended().len() && !self.ended()[c as int],
    {
        c < self.ended.len() as u64 && !self.ended[c as usize]
    }

    /// Whether each communicator that was joined has ended.
    pub fn all_ended(&self) -> (r: bool)
        ensures
            r <==> forall|c: int| 0 <= c < self.ended().len() ==> #[trigger] self.ended()[c],
            self.ended().len() <= u64::MAX,
    {
        proof {
            assert(self.ended.len() == self.ended@.len());
        }
        let mut i: usize = 0;
        while i < self.ended.len()
            invariant
                i <= self.ended@.len() && forall|c: int| 0 <= c < i ==> #[trigger] self.ended@[c],
            decreases self.ended@.len() - i,
        {
            if !self.ended[i] {
                assert(!self.ended()[i as int]);
                return false;
            }
            i += 1;
        }
        true
    }

    /// **Communicator `c` has ended.** Refused for one that is not open.
    pub fn end(&mut self, c: u64) -> (r: bool)
        ensures
            r <==> c < old(self).ended().len() && !old(self).ended()[c as int],
            final(self).ended() == if r {
                old(self).ended().update(c as int, true)
            } else {
                old(self).ended()
            },
    {
        if self.is_open(c) {
            assert(self.ended.len() == self.ended@.len() && c as usize as int == c as int);
            self.ended.set(c as usize, true);
            true
        } else {
            false
        }
    }
}

} // verus!
