//! Looking a step up: the row that a token names, and the token that a slot and a generation name.
//! Who keeps numbers instead of a token gets the token here, from the table that owns the step.
use super::*;
use crate::ids::StepSlot;

verus! {

impl StepHandle {
    /// The slot and the generation it names. `Lineage::step_at` turns them back into a token.
    pub fn parts(&self) -> (p: (StepSlot, u64))
        ensures
            (p.0.0 as nat, p.1) == self.place(),
    {
        (StepSlot(self.slot as u64), self.generation)
    }
}

impl Lineage {
    /// The line of the step that `t` names: one array access.
    pub(super) fn find(&self, t: &StepHandle) -> (r: Option<&Line>)
        ensures
            match r {
                Some(x) => t.slot < self.slots@.len() && self.slots@[t.slot as int].step is Some
                    && self.row(*t) == self.slots@[t.slot as int].step && *x == self.slots.line(
                    t.slot as int,
                ) && self.slots.line_matches_step(*x, self.slots@[t.slot as int].step->0),
                None => self.row(*t) is None,
            },
    {
        self.slots.at(t.slot, t.generation)
    }

    /// A step that was live has the same facts and the same holder in a state that keeps all of
    /// `old`.
    pub proof fn lemma_keeps_step(&self, old: Lineage, u: StepHandle)
        requires
            self.all_steps_unchanged(old),
            old.fact(u) is Some,
        ensures
            self.fact(u) == old.fact(u),
            self.is_claimed(u) == old.is_claimed(u),
    {
        assert(self.keeps(old, u));
    }

    /// What keeps all of a state that kept all of another keeps all of that one.
    pub proof fn lemma_keeps_through(a: Lineage, b: Lineage, c: Lineage)
        requires
            b.all_steps_unchanged(a) && c.all_steps_unchanged(b),
        ensures
            c.all_steps_unchanged(a),
    {
        assert forall|u: StepHandle| #[trigger] a.fact(u) is Some implies c.keeps(a, u) by {
            assert(b.keeps(a, u) && b.fact(u) is Some);
            assert(c.keeps(b, u));
        }
    }

    /// A state keeps all of itself.
    pub proof fn lemma_keeps_self(&self)
        ensures
            self.all_steps_unchanged(*self),
    {
    }

    /// Whether `t` names a live step.
    pub fn is_live(&self, t: &StepHandle) -> (ok: bool)
        ensures
            ok == (self.fact(*t) is Some),
    {
        self.find(t).is_some()
    }

    /// Whether the session was opened with the number `session`.
    pub fn is_session(&self, session: u64) -> (same: bool)
        ensures
            same == (session == self.number()),
    {
        session == self.number
    }

    /// The live step in slot `slot`, generation `generation`, as a token. Refused (`NotLive`): no
    /// live step is there. The token says no more than its place: it holds no claim, and whoever
    /// takes it looks it up again.
    pub fn step_at(&self, slot: StepSlot, generation: u64) -> (r: Result<StepHandle, CallRefusal>)
        ensures
            match r {
                Ok(t) => t.place() == (slot.0 as nat, generation) && self.fact(t) is Some,
                Err(why) => why is NotLive && forall|t: StepHandle| #[trigger]
                    t.place() == (slot.0 as nat, generation) ==> self.fact(t) is None,
            },
    {
        if slot.0 >= self.slots.len() as u64 {
            return Err(CallRefusal::NotLive);
        }
        let t = StepHandle { session: self.number, slot: slot.0 as usize, generation };
        let live = self.is_live(&t);
        if live {
            Ok(t)
        } else {
            proof {
                assert forall|u: StepHandle| #[trigger]
                    u.place() == (slot.0 as nat, generation) implies self.fact(u) is None by {
                    self.lemma_same_place(u, t);
                }
            }
            Err(CallRefusal::NotLive)
        }
    }
}

} // verus!
