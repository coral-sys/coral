//! **The event slots of one device** ([`Slots`]): which are free, which wait with copies that were
//! not handed over yet, and how many tickets name each.
//!
//! A slot is recorded only after it was taken from the pool, and it is in the pool only while no
//! ticket names it. So an event is never recorded again while a ticket of it is out. A slot whose
//! event could not be recorded is not used again: a failed record says nothing of the event.
//!
//! No call here asks anything of its caller, which may be code that nobody checks. The invariant
//! ([`Slots::inv`]) holds of a new value and is kept by every call, and the fields are private, so
//! it holds always. It is no type invariant, since one would have each call move the whole value
//! out and back.
use vstd::prelude::*;

verus! {

/// Where one slot is.
pub enum Phase {
    /// In the pool.
    Free,
    /// Out of the pool and not recorded: about to be, or never again, when its record failed or its
    /// copies were dropped.
    Taken,
    /// Its event goes behind copies that wait to be handed over, and so many tickets name it.
    Gathered(u32),
    /// Its event was recorded, and so many tickets name it.
    Recorded(u32),
}

/// The slots of one device.
pub struct Slots {
    phases: Vec<Phase>,
    /// The slots in the pool.
    free: Vec<usize>,
    /// The slot of the copies that wait.
    waiting: Option<usize>,
}

/// Where a slot at `p` is once one more copy waits on its event.
pub closed spec fn one_more(p: Phase) -> Phase {
    match p {
        Phase::Gathered(n) => Phase::Gathered((n + 1) as u32),
        _ => Phase::Gathered(1),
    }
}

/// Where a gathered slot at `p` is once its copies were handed over (`went`) or were not.
pub closed spec fn after_hand_over(p: Phase, went: bool) -> Phase {
    match p {
        Phase::Gathered(n) if went => Phase::Recorded(n),
        _ => Phase::Taken,
    }
}

/// Where a recorded slot at `p` is once one of its tickets was given back.
pub closed spec fn one_less(p: Phase) -> Phase {
    match p {
        Phase::Recorded(n) if n > 1 => Phase::Recorded((n - 1) as u32),
        _ => Phase::Free,
    }
}

impl Slots {
    /// Where each slot is.
    pub closed spec fn phases(&self) -> Seq<Phase> {
        self.phases@
    }

    /// The slot of the copies that wait.
    pub closed spec fn waiting(&self) -> Option<usize> {
        self.waiting
    }

    /// The pool has only free slots, each once; the copies that wait have the one gathered slot;
    /// and a slot that is named has a ticket.
    pub closed spec fn inv(&self) -> bool {
        &&& forall|i: int|
            0 <= i < self.free@.len() ==> (#[trigger] self.free@[i]) < self.phases@.len()
                && self.phases@[self.free@[i] as int] is Free
        &&& forall|i: int, j: int|
            0 <= i < j < self.free@.len() ==> #[trigger] self.free@[i] != #[trigger] self.free@[j]
        &&& forall|s: int|
            0 <= s < self.phases@.len() ==> ((#[trigger] self.phases@[s]) is Gathered
                <==> self.waiting == Some(s as usize))
        &&& self.waiting matches Some(s) ==> s < self.phases@.len()
        &&& forall|s: int|
            0 <= s < self.phases@.len() ==> match #[trigger] self.phases@[s] {
                Phase::Gathered(n) | Phase::Recorded(n) => n > 0,
                _ => true,
            }
    }

    /// No slot yet.
    pub fn new() -> (r: Slots)
        ensures
            r.inv() && r.phases().len() == 0 && r.waiting() is None,
    {
        Slots { phases: Vec::new(), free: Vec::new(), waiting: None }
    }

    /// The slot of the copies that wait to be handed over.
    pub fn waits(&self) -> (r: Option<usize>)
        ensures
            r == self.waiting(),
    {
        self.waiting
    }

    /// **Takes a slot from the pool.** `None`: the pool is empty, and the caller makes an event and
    /// adds its slot ([`Slots::add`]).
    pub fn take(&mut self) -> (r: Option<usize>)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).waiting() == old(self).waiting(),
            r matches Some(s) ==> s < old(self).phases().len() && old(
                self,
            ).phases()[s as int] is Free && final(self).phases() == old(self).phases().update(
                s as int,
                Phase::Taken,
            ),
            r is None ==> final(self).phases() == old(self).phases(),
    {
        let s = self.free.pop()?;
        if s < self.phases.len() && matches!(self.phases[s], Phase::Free) {
            self.phases.set(s, Phase::Taken);
            Some(s)
        } else {
            None
        }
    }

    /// The slot of an event just made, taken.
    pub fn add(&mut self) -> (s: usize)
        ensures
            old(self).inv() ==> final(self).inv(),
            s == old(self).phases().len() && final(self).phases() == old(self).phases().push(
                Phase::Taken,
            ) && final(self).waiting() == old(self).waiting(),
    {
        let s = self.phases.len();
        self.phases.push(Phase::Taken);
        s
    }

    /// **The event of `s` was recorded**, and one ticket names it. Refused for a slot that was not
    /// taken from the pool.
    pub fn recorded(&mut self, s: usize) -> (r: bool)
        ensures
            old(self).inv() ==> final(self).inv(),
            r <==> s < old(self).phases().len() && old(self).phases()[s as int] is Taken,
            final(self).phases() == if r {
                old(self).phases().update(s as int, Phase::Recorded(1))
            } else {
                old(self).phases()
            },
            final(self).waiting() == old(self).waiting(),
    {
        if s < self.phases.len() && matches!(self.phases[s], Phase::Taken) {
            self.phases.set(s, Phase::Recorded(1));
            true
        } else {
            false
        }
    }

    /// **A copy waits with the event of `s` behind it**, and one more ticket names it: the first of
    /// a list, whose slot was taken, or one more of the list that waits. Refused for any other
    /// slot, and past the most tickets that can be counted.
    pub fn gathers(&mut self, s: usize) -> (r: bool)
        ensures
            old(self).inv() ==> final(self).inv(),
            r ==> s < old(self).phases().len() && (old(self).phases()[s as int] is Gathered || old(
                self,
            ).phases()[s as int] is Taken && old(self).waiting() is None),
            r ==> final(self).phases() == old(self).phases().update(
                s as int,
                one_more(old(self).phases()[s as int]),
            ) && final(self).waiting() == Some(s),
            !r ==> final(self).phases() == old(self).phases() && final(self).waiting() == old(
                self,
            ).waiting(),
    {
        if s >= self.phases.len() {
            return false;
        }
        let n = match self.phases[s] {
            Phase::Gathered(n) if n < u32::MAX => n + 1,
            Phase::Taken if self.waiting.is_none() => 1,
            _ => return false,
        };
        self.phases.set(s, Phase::Gathered(n));
        self.waiting = Some(s);
        true
    }

    /// **The copies that waited were handed over, with their event behind them** (`went`), or were
    /// not: then their slot is not used again, and the caller loses the device
    /// ([`Core::lose`](super::core::Core::lose)).
    pub fn handed_over(&mut self, went: bool)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).waiting() is None,
            old(self).waiting() is None ==> final(self).phases() == old(self).phases(),
            old(self).inv() ==> (old(self).waiting() matches Some(s) ==> s < old(
                self,
            ).phases().len() && final(self).phases() == old(self).phases().update(
                s as int,
                after_hand_over(old(self).phases()[s as int], went),
            )),
    {
        if let Some(s) = self.waiting {
            if s < self.phases.len() {
                let now = match self.phases[s] {
                    Phase::Gathered(n) if went => Phase::Recorded(n),
                    _ => Phase::Taken,
                };
                self.phases.set(s, now);
            }
            self.waiting = None;
        }
    }

    /// **One ticket of `s` is given back.** The slot goes to the pool once no ticket names it.
    /// Refused for a slot that is not recorded: nobody can have seen its event complete.
    pub fn recycles(&mut self, s: usize) -> (r: bool)
        ensures
            old(self).inv() ==> final(self).inv(),
            r <==> s < old(self).phases().len() && old(self).phases()[s as int] is Recorded,
            final(self).waiting() == old(self).waiting(),
            final(self).phases() == if r {
                old(self).phases().update(s as int, one_less(old(self).phases()[s as int]))
            } else {
                old(self).phases()
            },
    {
        if s >= self.phases.len() {
            return false;
        }
        let n = match self.phases[s] {
            Phase::Recorded(n) => n,
            _ => return false,
        };
        if n > 1 {
            self.phases.set(s, Phase::Recorded(n - 1));
        } else {
            proof {
                if self.inv() {
                    assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
                        != s by {
                        assert(self.phases@[self.free@[i] as int] is Free);
                    }
                }
            }
            self.phases.set(s, Phase::Free);
            self.free.push(s);
        }
        true
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{Phase, Slots};

    /// A list whose tickets cannot be counted any further takes no more copies, and nothing
    /// changes. No list of a GPU gets there, so the count is laid.
    #[test]
    fn a_full_count_takes_no_more_copies() {
        let mut s = Slots::new();
        let a = s.add();
        assert!(s.gathers(a));
        s.phases[a] = Phase::Gathered(u32::MAX - 1);
        assert!(
            s.gathers(a) && !s.gathers(a),
            "the last that fits, and one more"
        );
        assert!(matches!(s.phases[a], Phase::Gathered(u32::MAX)));
        assert_eq!(s.waits(), Some(a));
    }
}
