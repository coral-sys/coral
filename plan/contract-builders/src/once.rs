//! `once!`: launches that run once a step and not in every unit of the contract. They are the first
//! of their contract; `coral_plan_schema::once` cuts it behind them.
use crate::boxes::IntoFacts;
use crate::contract::{Builder, LaunchRef};
#[cfg(verus_keep_ghost)]
use crate::contract::events_counted;
use crate::said::*;
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// The first launches up to `l` run once in a step; those before `l` did so already, or `l` too.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_next_once(s: Said, l: LaunchRef) -> bool {
    l.event < s.contract.events.len() && (s.once == l.event || s.once == l.event + 1)
}

impl Builder {
    /// The launch `l` runs once a step, as all before it do, and leaves the facts `f`; said again
    /// for each of its facts. Refused: a launch behind one that runs in every unit.
    pub fn once<F: IntoFacts>(&mut self, l: LaunchRef, f: F)
        ensures
            final(self).ok() ==> old(self).ok() && f.fine() && is_next_once(old(self).said(), l),
            final(self).ok() ==> final(self).said() == (Said {
                once: (l.event + 1) as nat,
                ..at(old(self).said(), seq![l], more_facts(f.says(), true))
            }),
    {
        proof {
            reveal(at);
            events_counted(self.contract);
        }
        let had = self.left_at(l);
        self.ensures_at(l, f);
        self.say_once(l, had);
        self.first_launch(l);
    }

    /// How many facts launch `l` leaves so far.
    fn left_at(&self, l: LaunchRef) -> usize {
        if l.event < self.contract.events.len() {
            self.contract.events[l.event].int_post.len()
        } else {
            0
        }
    }

    /// What launch `l` leaves from its fact `had` on is said by `once!`: it holds for the whole
    /// step, so a launch that writes over it leaves it as it was. A fact by `ensures!` promises no
    /// such thing.
    fn say_once(&mut self, l: LaunchRef, had: usize)
        ensures
            final(self).said() == old(self).said(),
            final(self).ok() == old(self).ok(),
    {
        let mut i = had;
        let all = self.left_at(l);
        while i < all
            invariant
                self.said() == old(self).said(),
                self.ok() == old(self).ok(),
            decreases all - i,
        {
            self.once_facts.push((l.event, i));
            i += 1;
        }
    }

    /// `l` is the next of the launches that run once, or the last that was said.
    fn first_launch(&mut self, l: LaunchRef)
        ensures
            final(self).ok() ==> old(self).ok() && is_next_once(old(self).said(), l),
            final(self).ok() ==> final(self).said() == (Said {
                once: (l.event + 1) as nat,
                ..old(self).said()
            }),
    {
        proof {
            events_counted(self.contract);
        }
        if l.event >= self.contract.events.len() {
            self.refuse("the contract has no such launch");
        } else if l.event == self.once {
            self.once += 1;
        } else if self.once == 0 || l.event != self.once - 1 {
            self.refuse("a launch of `once!` stands behind one that runs in every unit");
        }
    }
}

} // verus!
