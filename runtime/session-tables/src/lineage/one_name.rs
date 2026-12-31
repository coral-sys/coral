//! **A step of the run has one name** ([`Lineage::lemma_one_name`]), and no move but a release
//! gives an old step a name that nobody holds ([`Lineage::no_old_step_unclaimed`]).
//!
//! A new step's number is above that of every step before it, so a slot that gets it is the only
//! one that has it. A request's root is no step yet: of roots, `ends_ok` says that a request has
//! one.
//!
//! Verified code that keeps a step claims its name ([`Lineage::claim`]) and gives it back
//! ([`Lineage::release`]); a name that nobody holds can be dropped ([`Lineage::forget_live_step`]).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs read them")
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
use vstd::prelude::*;

verus! {

/// The step in slot `k`. `None`: the slot is empty, or has a request's root.
pub(super) open spec fn step_at(slots: Seq<Slot>, k: int) -> Option<StepId> {
    step_in(slots[k])
}

/// The step that `s` holds.
pub(super) open spec fn step_in(s: Slot) -> Option<StepId> {
    match s.step {
        Some(r) => r.step,
        None => None,
    }
}

/// **No two slots have one step.**
#[verifier::opaque]
pub(super) open spec fn one_slot_each(slots: Seq<Slot>) -> bool {
    forall|a: int, b: int|
        #![trigger step_at(slots, a), step_at(slots, b)]
        0 <= a < slots.len() && 0 <= b < slots.len() && step_at(slots, a) is Some && step_at(
            slots,
            a,
        ) == step_at(slots, b) ==> a == b
}

/// Every step that has a slot is below `n`.
#[verifier::opaque]
pub(super) open spec fn steps_below(slots: Seq<Slot>, n: nat) -> bool {
    forall|k: int|
        0 <= k < slots.len() ==> (#[trigger] step_at(slots, k) matches Some(s) ==> s.0 < n)
}

/// **Every name of step `s` is held** (`is_claimed`): no name that nobody holds is of it.
#[verifier::opaque]
pub open spec fn all_handles_claimed(line: Lineage, s: StepId) -> bool {
    forall|t: StepHandle|
        (#[trigger] line.fact(t)) is Some && !line.is_claimed(t) ==> line.fact(t)->0.step != Some(s)
}

/// A new session has no slot.
pub(super) proof fn lemma_one_slot_open()
    ensures
        one_slot_each(Seq::empty()),
{
    reveal(one_slot_each);
}

/// A slot that gets a step above all others, or none, keeps [`one_slot_each`], and the steps end
/// after it then.
pub(super) proof fn lemma_name_set(slots: Seq<Slot>, k: int, s: Slot)
    requires
        one_slot_each(slots),
        0 <= k <= slots.len(),
        step_in(s) matches Some(x) ==> steps_below(slots, x.0),
    ensures
        ({
            let new = if k < slots.len() {
                slots.update(k, s)
            } else {
                slots.push(s)
            };
            &&& one_slot_each(new)
            &&& step_in(s) matches Some(x) ==> steps_below(new, x.0 + 1)
        }),
        k == slots.len() && step_in(s) is None ==> forall|n: nat|
            steps_below(slots, n) ==> #[trigger] steps_below(slots.push(s), n),
{
    reveal(one_slot_each);
    reveal(steps_below);
    let new = if k < slots.len() {
        slots.update(k, s)
    } else {
        slots.push(s)
    };
    assert forall|i: int| 0 <= i < new.len() && i != k implies #[trigger] step_at(new, i)
        == step_at(slots, i) by {
        assert(new[i] == slots[i]);
    }
    assert(new[k] == s);
}

/// A slot whose step stays keeps [`one_slot_each`].
pub(super) proof fn lemma_name_stays(slots: Seq<Slot>, k: int, s: Slot)
    requires
        one_slot_each(slots),
        0 <= k < slots.len(),
        step_in(s) == step_in(slots[k]),
    ensures
        one_slot_each(slots.update(k, s)),
{
    reveal(one_slot_each);
    let new = slots.update(k, s);
    assert forall|i: int| 0 <= i < new.len() implies #[trigger] step_at(new, i) == step_at(
        slots,
        i,
    ) by {
        if i != k {
            assert(new[i] == slots[i]);
        }
    }
}

/// Where the steps end below `n`, they do below a larger number.
pub(super) proof fn lemma_below_more(slots: Seq<Slot>, n: nat, m: nat)
    requires
        steps_below(slots, n) && n <= m,
    ensures
        steps_below(slots, m),
{
    reveal(steps_below);
}

/// The steps of `steps` are at or above `n`, and rise.
#[verifier::opaque]
pub(super) open spec fn steps_rise(steps: Seq<UnplacedLiveStep>, n: nat) -> bool {
    &&& forall|x: int|
        0 <= x < steps.len() ==> ((#[trigger] steps[x]).step@.step matches Some(s) && n <= s.0)
    &&& forall|x: int, y: int|
        0 <= x < y < steps.len() ==> ((#[trigger] steps[x]).step@.step->0).0 < ((
        #[trigger] steps[y]).step@.step->0).0
}

/// Where the steps end once the first `x` of `steps` are in.
#[verifier::opaque]
pub(super) open spec fn end_with(steps: Seq<UnplacedLiveStep>, n: nat, x: int) -> nat {
    if x > 0 {
        (steps[x - 1].step@.step->0).0 + 1
    } else {
        n
    }
}

/// Step `x` of `steps` is above all that is there before it.
pub(super) proof fn lemma_rise_at(slots: Seq<Slot>, steps: Seq<UnplacedLiveStep>, n: nat, x: int)
    requires
        steps_rise(steps, n) && 0 <= x < steps.len(),
        steps_below(slots, end_with(steps, n, x)),
    ensures
        steps[x].step@.step matches Some(s) && n <= s.0 && steps_below(slots, s.0) && end_with(
            steps,
            n,
            x + 1,
        ) == s.0 + 1,
{
    reveal(steps_rise);
    reveal(end_with);
    lemma_below_more(slots, end_with(steps, n, x), (steps[x].step@.step->0).0);
}

impl Lineage {
    /// The live step of new step `pos` has a higher number than every step that has a name.
    pub(super) proof fn lemma_made_above(&self, l: StepsToLink, pos: int, r: LiveStep)
        requires
            self.inv() && 0 <= pos && self.made_live_step(l, pos, r),
        ensures
            r.step matches Some(s) && self.step_graph().steps.len() <= s.0 && steps_below(
                self.slots@,
                s.0,
            ),
    {
        self.lemma_steps_below();
        assert(r.fact().step == r.step);
        lemma_below_more(self.slots@, self.step_graph().steps.len(), (r.step->0).0);
    }

    /// The steps of a link that get a name rise, and come after the steps before the link: its
    /// marks rise, and its last step is after them.
    pub(super) proof fn lemma_rows_rise(&self, l: StepsToLink, steps: Seq<UnplacedLiveStep>)
        requires
            shape_ok(self.schema(), l) && steps.len() == l.marks@.len() + 1,
            forall|x: int|
                0 <= x < steps.len() ==> self.made_live_step(
                    l,
                    self.marked(l, x),
                    (#[trigger] steps[x]).step@,
                ) && 0 <= self.marked(l, x),
        ensures
            steps_rise(steps, self.step_graph().steps.len()),
    {
        reveal(steps_rise);
        let n = self.step_graph().steps.len();
        assert forall|x: int| 0 <= x < steps.len() implies (#[trigger] steps[x]).step@.step == Some(
            StepId((n + self.marked(l, x)) as nat),
        ) by {
            assert(steps[x].step@.fact().step == steps[x].step@.step);
        }
        assert forall|x: int, y: int| 0 <= x < y < steps.len() implies ((
        #[trigger] steps[x]).step@.step->0).0 < ((#[trigger] steps[y]).step@.step->0).0 by {
            self.lemma_marks_rise(l, x, y);
        }
    }

    /// A later token of a link names a later step.
    proof fn lemma_marks_rise(&self, l: StepsToLink, x: int, y: int)
        requires
            shape_ok(self.schema(), l) && 0 <= x < y <= l.marks@.len(),
        ensures
            self.marked(l, x) < self.marked(l, y),
        decreases y - x,
    {
        assert(l.marks@[y - 1] + 1 < new_steps(self.schema(), l));
        if y < l.marks@.len() {
            assert(l.marks@[y - 1] < l.marks@[y]);
        }
        if x < y - 1 {
            self.lemma_marks_rise(l, x, y - 1);
        }
    }

    /// Every step that has a name is a step of the run.
    pub(super) proof fn lemma_steps_below(&self)
        requires
            self.inv(),
        ensures
            steps_below(self.slots@, self.step_graph().steps.len()),
    {
        reveal(steps_below);
        assert forall|k: int| 0 <= k < self.slots@.len() implies (#[trigger] step_at(
            self.slots@,
            k,
        ) matches Some(s) ==> s.0 < self.step_graph().steps.len()) by {
            if let Some(r) = self.slots@[k].step {
                assert(self.live_step_ok(r));
            }
        }
    }

    /// **Two names of one step are one name.**
    pub proof fn lemma_one_name(&self, t: StepHandle, u: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
            self.fact(u) matches Some(f) && f.step == self.fact(t)->0.step,
        ensures
            t.place() == u.place(),
    {
        reveal(one_slot_each);
        assert(step_at(self.slots@, t.slot as int) == self.fact(t)->0.step);
        assert(step_at(self.slots@, u.slot as int) == self.fact(u)->0.step);
    }

    /// Every name but `t` says what it said in `old`, and one that named nothing then names nothing
    /// now.
    #[verifier::opaque]
    pub open spec fn unchanged_except_handle(&self, old: Lineage, t: StepHandle) -> bool {
        forall|u: StepHandle|
            u.place() != t.place() ==> #[trigger] self.fact(u) == old.fact(u) && self.is_claimed(u)
                == old.is_claimed(u)
    }

    /// `u` names a step below `n`, and nobody holds it.
    // verus-lint: allow(no-new-open-spec): who asks whether a step is free reads its parts
    pub open spec fn free_below(&self, u: StepHandle, n: nat) -> bool {
        self.fact(u) is Some && !self.is_claimed(u) && (self.fact(u)->0.step matches Some(s) && s.0
            < n)
    }

    /// A name that nobody holds, of a step below `n`, was one of the same step in `old`.
    #[verifier::opaque]
    pub open spec fn frees_none_below(&self, old: Lineage, n: nat) -> bool {
        forall|u: StepHandle|
            (#[trigger] self.fact(u)) is Some && self.free_below(u, n) ==> old.free_below(u, n)
                && old.fact(u)->0.step == self.fact(u)->0.step
    }

    /// **No step of `old` got a name that nobody holds**: a step that has such a name in this
    /// session had it in `old`. It is so of every change but a release.
    // verus-lint: allow(no-new-open-spec): the bound of [`Lineage::frees_none_below`], for who chains two moves
    pub open spec fn no_old_step_unclaimed(&self, old: Lineage) -> bool {
        self.frees_none_below(old, old.step_graph().steps.len())
    }

    /// **A step that had no free name in `old` has none in `now`**: a step that the run had in
    /// `old`, or any step if the run got none since.
    pub proof fn lemma_none_freed(old: Lineage, now: Lineage, s: StepId)
        requires
            now.no_old_step_unclaimed(old),
            s.0 < old.step_graph().steps.len() || now.inv() && now.step_graph().steps.len()
                == old.step_graph().steps.len(),
        ensures
            all_handles_claimed(old, s) ==> all_handles_claimed(now, s),
    {
        reveal(Lineage::frees_none_below);
        reveal(all_handles_claimed);
        if s.0 >= old.step_graph().steps.len() {
            now.lemma_steps_below();
            reveal(steps_below);
        }
        if all_handles_claimed(old, s) {
            assert forall|t: StepHandle|
                (#[trigger] now.fact(t)) is Some && !now.is_claimed(t) implies now.fact(t)->0.step
                != Some(s) by {
                if now.fact(t)->0.step == Some(s) {
                    assert(step_at(now.slots@, t.slot as int) == Some(s));
                    assert(now.free_below(t, old.step_graph().steps.len()));
                    assert(old.fact(t) is Some);
                }
            }
        }
    }

    /// **A claimed name is the only name of its step.**
    pub proof fn lemma_claimed_alone(&self, t: StepHandle)
        requires
            self.inv() && self.is_claimed(t),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            all_handles_claimed(*self, self.fact(t)->0.step->0),
    {
        reveal(all_handles_claimed);
        assert forall|u: StepHandle|
            (#[trigger] self.fact(u)) is Some && !self.is_claimed(u) implies self.fact(u)->0.step
            != self.fact(t)->0.step by {
            if self.fact(u)->0.step == self.fact(t)->0.step {
                self.lemma_one_name(t, u);
                self.lemma_same_place(t, u);
            }
        }
    }

    /// A link gives no old step a free name.
    pub proof fn lemma_linked_frees_none(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
    )
        requires
            new.linked(old, l, o),
        ensures
            new.no_old_step_unclaimed(old),
    {
    }

    /// Where nothing was done, no old step got a free name.
    pub proof fn lemma_freed_itself(&self)
        ensures
            self.no_old_step_unclaimed(*self),
    {
        reveal(Lineage::frees_none_below);
    }

    /// If neither of two changes, one after the other, gives an old step a free name, both together
    /// do not.
    pub proof fn lemma_freed_twice(old: Lineage, mid: Lineage, new: Lineage)
        requires
            mid.no_old_step_unclaimed(old) && new.no_old_step_unclaimed(mid),
            old.step_graph().steps.len() <= mid.step_graph().steps.len(),
        ensures
            new.no_old_step_unclaimed(old),
    {
        reveal(Lineage::frees_none_below);
        let n = old.step_graph().steps.len();
        assert forall|u: StepHandle|
            (#[trigger] new.fact(u)) is Some && new.free_below(u, n) implies old.free_below(u, n)
            && old.fact(u)->0.step == new.fact(u)->0.step by {
            assert(new.free_below(u, mid.step_graph().steps.len()));
            assert(mid.fact(u) is Some && mid.free_below(u, n));
        }
    }

    /// A change that keeps the facts and the claim of every name gives no old step a free name.
    pub(super) proof fn lemma_freed_same(old: Lineage, new: Lineage, n: nat)
        requires
            forall|u: StepHandle| #[trigger]
                new.fact(u) == old.fact(u) && new.is_claimed(u) == old.is_claimed(u),
        ensures
            new.frees_none_below(old, n),
    {
        reveal(Lineage::frees_none_below);
    }

    /// A change that keeps the slots and their claims gives no old step a free name.
    pub(super) proof fn lemma_freed_slots(old: Lineage, new: Lineage, n: nat)
        requires
            new.slots@ == old.slots@ && new.claimed@ == old.claimed@,
        ensures
            new.frees_none_below(old, n),
    {
        assert forall|u: StepHandle| #[trigger]
            new.fact(u) == old.fact(u) && new.is_claimed(u) == old.is_claimed(u) by {}
        Lineage::lemma_freed_same(old, new, n);
    }

    /// A new name `t`, of no step below `n`, gives no step below `n` a free name: `mid` has the
    /// slots of `old`, and `new` has that name besides.
    pub(super) proof fn lemma_freed_new(
        old: Lineage,
        mid: Lineage,
        new: Lineage,
        t: StepHandle,
        n: nat,
    )
        requires
            mid.slots@ == old.slots@ && mid.claimed@ == old.claimed@,
            new.unchanged_except_handle(mid, t) && !new.free_below(t, n),
        ensures
            new.frees_none_below(old, n),
    {
        Lineage::lemma_freed_slots(old, mid, n);
        Lineage::lemma_freed_beside(old, mid, new, t, n);
    }

    /// If a change after `mid` gives no step below `n` a free name, it gives none counted from
    /// `old` either, whose slots are the same.
    pub(super) proof fn lemma_freed_through(old: Lineage, mid: Lineage, new: Lineage, n: nat)
        requires
            mid.slots@ == old.slots@ && mid.claimed@ == old.claimed@,
            new.frees_none_below(mid, n),
        ensures
            new.frees_none_below(old, n),
    {
        reveal(Lineage::frees_none_below);
        assert forall|u: StepHandle|
            (#[trigger] new.fact(u)) is Some && new.free_below(u, n) implies old.free_below(u, n)
            && old.fact(u)->0.step == new.fact(u)->0.step by {
            assert(mid.fact(u) == old.fact(u) && mid.is_claimed(u) == old.is_claimed(u));
        }
    }

    /// A change of the name `t` alone gives no step below `n` a free name, if afterwards `t` is
    /// gone, or held, or of no step below `n`, or what it was.
    pub(super) proof fn lemma_freed_beside(
        old: Lineage,
        mid: Lineage,
        new: Lineage,
        t: StepHandle,
        n: nat,
    )
        requires
            mid.frees_none_below(old, n) && new.unchanged_except_handle(mid, t),
            new.free_below(t, n) ==> mid.free_below(t, n) && mid.fact(t)->0.step == new.fact(
                t,
            )->0.step,
        ensures
            new.frees_none_below(old, n),
    {
        reveal(Lineage::frees_none_below);
        reveal(Lineage::unchanged_except_handle);
        assert forall|u: StepHandle|
            (#[trigger] new.fact(u)) is Some && new.free_below(u, n) implies old.free_below(u, n)
            && old.fact(u)->0.step == new.fact(u)->0.step by {
            if u.place() == t.place() {
                new.lemma_same_place(u, t);
                mid.lemma_same_place(u, t);
            }
            assert(mid.fact(u) is Some && mid.free_below(u, n) && mid.fact(u)->0.step == new.fact(
                u,
            )->0.step);
        }
    }

    /// **A step that is released and dropped at once leaves no free name**: after the release alone
    /// nobody would hold its name.
    pub proof fn lemma_let_go_frees_none(old: Lineage, mid: Lineage, new: Lineage, t: StepHandle)
        requires
            mid.unchanged_except_handle(old, t) && new.unchanged_except_handle(mid, t) && new.fact(
                t,
            ) is None,
        ensures
            new.no_old_step_unclaimed(old),
    {
        old.lemma_freed_itself();
        assert(new.unchanged_except_handle(old, t)) by {
            reveal(Lineage::unchanged_except_handle);
            assert forall|u: StepHandle| u.place() != t.place() implies #[trigger] new.fact(u)
                == old.fact(u) && new.is_claimed(u) == old.is_claimed(u) by {
                assert(mid.fact(u) == old.fact(u));
            }
        }
        Lineage::lemma_freed_beside(old, old, new, t, old.step_graph().steps.len());
    }

    // ------------------------------------------------------------ A name held and let go
    /// Hands a live step to verified code. Refused if it is held already.
    pub fn claim(&mut self, t: StepHandle) -> (r: Result<ClaimedStep, Refused<StepHandle>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).same_run(*old(self)),
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            final(self).fact(t) == old(self).fact(t),
            final(self).unchanged_except_handle(*old(self), t) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            old(self).fact(t) is Some && !old(self).is_claimed(t) ==> r is Ok,
            match r {
                Ok(s) => s.name() == final(self).name() && s.named() == t && old(self).fact(t)
                    == Some(s.fact()) && !old(self).is_claimed(t),
                Err(e) => *final(self) == *old(self) && e.back == t,
            },
    {
        proof {
            self.lemma_freed_itself();
            reveal(Lineage::unchanged_except_handle);
        }
        if !self.is_live(&t) || self.claimed[t.slot] {
            return Err(Refused { why: CallRefusal::NotLive, back: t });
        }
        let slot = t.slot;
        self.claimed.set(slot, true);
        let tracked live;
        proof {
            assert(!old(self).table@@.contains_key(slot as nat));
            live =
            self.table.borrow_mut().insert(
                slot as nat,
                (t.generation, self.slots@[slot as int].step->0.fact()),
            );
            Lineage::lemma_freed_beside(
                *old(self),
                *old(self),
                *self,
                t,
                old(self).step_graph().steps.len(),
            );
        }
        Ok(ClaimedStep { token: t, live: Tracked(live) })
    }

    /// Takes a claimed step back. Its token names it as before.
    pub fn release(&mut self, s: ClaimedStep) -> (t: StepHandle)
        requires
            old(self).inv(),
            s.name() == old(self).name(),
        ensures
            final(self).inv(),
            final(self).same_run(*old(self)),
            t == s.named(),
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            final(self).fact(t) == Some(s.fact()),
            !final(self).is_claimed(t),
            final(self).unchanged_except_handle(*old(self), t),
    {
        proof {
            reveal(Lineage::unchanged_except_handle);
            self.lemma_held(&s);
            use_type_invariant(&s);
        }
        let token = s.token;
        let Tracked(live) = s.live;
        self.claimed.set(token.slot, false);
        proof {
            self.table.borrow_mut().delete_points_to(live);
        }
        token
    }

    /// Forgets a step that nobody will continue from. Refused while verified code holds it.
    pub fn forget_live_step(&mut self, t: StepHandle) -> (r: Result<(), Refused<StepHandle>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).same_run(*old(self)),
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            final(self).unchanged_except_handle(*old(self), t) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            old(self).fact(t) is Some && !old(self).is_claimed(t) ==> r is Ok,
            match r {
                Ok(_) => final(self).fact(t) is None && !old(self).is_claimed(t),
                Err(e) => *final(self) == *old(self) && e.back == t,
            },
    {
        proof {
            self.lemma_freed_itself();
            reveal(Lineage::unchanged_except_handle);
        }
        if !self.is_live(&t) || self.claimed[t.slot] {
            return Err(Refused { why: CallRefusal::NotLive, back: t });
        }
        self.empty_slot(t);
        proof {
            Lineage::lemma_freed_beside(
                *old(self),
                *old(self),
                *self,
                t,
                old(self).step_graph().steps.len(),
            );
        }
        Ok(())
    }

    /// Empties the slot of the live, unclaimed step `t`. The slot gets its next generation and is
    /// free again; if no generation is left, it is never used again.
    fn empty_slot(&mut self, t: StepHandle)
        requires
            old(self).inv(),
            old(self).fact(t) is Some,
            !old(self).is_claimed(t),
        ensures
            final(self).inv(),
            final(self).same_run(*old(self)),
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            final(self).fact(t) is None,
            final(self).unchanged_except_handle(*old(self), t),
            final(self).inputs == old(self).inputs,
    {
        let slot = t.slot;
        if t.generation == u64::MAX {
            self.retire_slot(t);
        } else {
            proof {
                lemma_inputs_set(
                    self.slots@,
                    self.inputs@,
                    self.next_req,
                    self.schema.input_form.width,
                    slot as int,
                    Slot { generation: (t.generation + 1) as u64, step: None },
                );
                lemma_record_set(
                    self.slots@,
                    self.known_requests@,
                    self.step_graph@,
                    self.schema,
                    slot as int,
                    Slot { generation: (t.generation + 1) as u64, step: None },
                );
                lemma_ends_clear(
                    self.slots@,
                    self.input_complete@,
                    self.known_requests@,
                    slot as int,
                    Slot { generation: (t.generation + 1) as u64, step: None },
                );
                lemma_name_set(
                    self.slots@,
                    slot as int,
                    Slot { generation: (t.generation + 1) as u64, step: None },
                );
            }
            self.slots.clear(slot, t.generation + 1);
            self.free.push(slot);
            proof {
                assert(self.unchanged_except_handle(*old(self), t)) by {
                    reveal(Lineage::unchanged_except_handle);
                }
            }
        }
    }

    /// Empties the slot of `t` for good: it has no generation left.
    fn retire_slot(&mut self, t: StepHandle)
        requires
            old(self).inv(),
            old(self).fact(t) is Some,
            !old(self).is_claimed(t),
            t.generation == u64::MAX,
        ensures
            final(self).inv(),
            final(self).same_run(*old(self)),
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            final(self).fact(t) is None,
            final(self).unchanged_except_handle(*old(self), t),
            final(self).inputs == old(self).inputs,
    {
        let slot = t.slot;
        proof {
            lemma_inputs_set(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                slot as int,
                Slot { generation: t.generation, step: None },
            );
            lemma_record_set(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                slot as int,
                Slot { generation: t.generation, step: None },
            );
            lemma_ends_clear(
                self.slots@,
                self.input_complete@,
                self.known_requests@,
                slot as int,
                Slot { generation: t.generation, step: None },
            );
            lemma_name_set(self.slots@, slot as int, Slot { generation: t.generation, step: None });
        }
        self.slots.clear(slot, t.generation);
        proof {
            assert(self.unchanged_except_handle(*old(self), t)) by {
                reveal(Lineage::unchanged_except_handle);
            }
        }
    }
}

/// The step that name `j` of link `i` stands for, by its number: that many steps were there before
/// the link, and as many as its mark says of the link's own come before it.
#[verifier::opaque]
spec fn number_of(ls: Seq<Lineage>, links: Seq<StepsToLink>, i: int, j: int) -> int {
    ls[i].step_graph().steps.len() + ls[i].marked(links[i], j)
}

/// How many steps there are before link `i`.
#[verifier::opaque]
spec fn steps_at(ls: Seq<Lineage>, i: int) -> int {
    ls[i].step_graph().steps.len() as int
}

/// The number of the step that `t` names in `b`.
#[verifier::opaque]
spec fn step_number(b: Lineage, t: StepHandle) -> int {
    (b.fact(t)->0.step->0).0 as int
}

/// Name `j` of link `i` stands for a step of that link, not for an earlier or a later one. It named
/// nothing at the start.
proof fn lemma_new_name(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    j: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i < links.len() && 0 <= j < o@[i].len(),
        shape_ok(a.schema(), links[i]),
    ensures
        a.fact(o@[i][j]) is None,
        shape_ok(ls[i].schema(), links[i]) && o@[i].len() == links[i].marks@.len() + 1,
        b.fact(o@[i][j]) matches Some(f) && f.step == Some(
            StepId(number_of(ls, links, i, j) as nat),
        ),
        ls[i].step_graph().steps.len() <= number_of(ls, links, i, j) < ls[i
            + 1].step_graph().steps.len(),
{
    reveal(number_of);
    let (t, m, n, l) = (o@[i][j], ls[i], ls[i + 1], links[i]);
    let k = links.len() as int;
    assert(linked_each(ls, links, o) && ls[0] == a && ls[k] == b && m.inv() && n.linked(
        m,
        l,
        o@[i],
    )) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    lemma_links_later(ls, a, links, b, o, 0, i);
    assert(n.fact(o@[i][j]) == Some(m.fact_after(l, m.marked(l, j))));
    assert(0 <= m.marked(l, j) < new_steps(m.schema(), l)) by {
        if j < l.marks@.len() {
            assert(l.marks@[j] + 1 < new_steps(m.schema(), l));
        }
    }
    assert(n.step_graph().steps.len() == m.step_graph().steps.len() + new_steps(m.schema(), l));
    lemma_fact_through(ls, links, o, i + 1, k, t);
    if a.fact(t) is Some {
        // Then it named the same step before its own link as after it, and that one was not there
        // yet.
        lemma_fact_through(ls, links, o, 0, i, t);
        lemma_fact_through(ls, links, o, i, i + 1, t);
        m.lemma_steps_below();
        reveal(steps_below);
        assert(step_at(m.slots@, t.slot as int) == m.fact(t)->0.step);
        assert(false);
    }
}

/// The number of the step that a name stands for lies in the name's link: `lemma_new_name`, for the
/// numbers alone.
proof fn lemma_number_within(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    j: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i < links.len() && 0 <= j < o@[i].len(),
        shape_ok(a.schema(), links[i]),
    ensures
        steps_at(ls, i) <= number_of(ls, links, i, j) < steps_at(ls, i + 1),
{
    reveal(steps_at);
    lemma_new_name(ls, a, links, b, o, i, j);
}

/// `number_of` a name is the number of the step that the name stands for at the end.
proof fn lemma_number_named(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    j: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i < links.len() && 0 <= j < o@[i].len(),
        shape_ok(a.schema(), links[i]),
    ensures
        step_number(b, o@[i][j]) == number_of(ls, links, i, j),
{
    reveal(step_number);
    lemma_new_name(ls, a, links, b, o, i, j);
}

/// Two names of one place stand for one number.
proof fn lemma_place_number(b: Lineage, t: StepHandle, u: StepHandle)
    requires
        t.place() == u.place(),
    ensures
        step_number(b, t) == step_number(b, u),
{
    reveal(step_number);
    b.lemma_same_place(t, u);
}

/// No link takes a step away.
proof fn lemma_steps_rise(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i <= k <= links.len(),
    ensures
        steps_at(ls, i) <= steps_at(ls, k),
{
    reveal(steps_at);
    lemma_links_later(ls, a, links, b, o, i, k);
}

/// The names of one link stand for its steps in their order: name `at.1` of link `at.0` before its
/// name `m`.
proof fn lemma_number_rises_in_link(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    at: (int, int),
    m: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= at.0 < links.len() && 0 <= at.1 < m < o@[at.0].len(),
        shape_ok(a.schema(), links[at.0]),
    ensures
        number_of(ls, links, at.0, at.1) < number_of(ls, links, at.0, m),
{
    reveal(number_of);
    let (i, j) = at;
    lemma_new_name(ls, a, links, b, o, i, j);
    ls[i].lemma_marks_rise(links[i], j, m);
}

/// Names `x` and `y` are names of these links, each its link and its place in it, and the links
/// have a shape that the graph allows. What the lemmas of two names ask.
#[verifier::opaque]
spec fn two_names(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    x: (int, int),
    y: (int, int),
) -> bool {
    &&& linked_through(ls, a, links, b, o)
    &&& 0 <= x.0 < links.len() && 0 <= x.1 < o@[x.0].len() && 0 <= y.0 < links.len() && 0 <= y.1
        < o@[y.0].len()
    &&& shape_ok(a.schema(), links[x.0]) && shape_ok(a.schema(), links[y.0])
}

/// Two names of one place stand for one step: they have one number.
proof fn lemma_one_place_one_number(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    x: (int, int),
    y: (int, int),
)
    requires
        two_names(ls, a, links, b, o, x, y),
        o@[x.0][x.1].place() == o@[y.0][y.1].place(),
    ensures
        number_of(ls, links, x.0, x.1) == number_of(ls, links, y.0, y.1),
{
    reveal(two_names);
    lemma_number_named(ls, a, links, b, o, x.0, x.1);
    lemma_number_named(ls, a, links, b, o, y.0, y.1);
    lemma_place_number(b, o@[x.0][x.1], o@[y.0][y.1]);
}

/// A name of a later link stands for a later step.
proof fn lemma_number_rises_across(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    at: (int, int),
    then: (int, int),
)
    requires
        two_names(ls, a, links, b, o, at, then) && at.0 < then.0,
    ensures
        number_of(ls, links, at.0, at.1) < number_of(ls, links, then.0, then.1),
{
    reveal(two_names);
    lemma_number_within(ls, a, links, b, o, at.0, at.1);
    lemma_number_within(ls, a, links, b, o, then.0, then.1);
    lemma_steps_rise(ls, a, links, b, o, at.0 + 1, then.0);
}

/// A later name of the same link stands for a later step.
proof fn lemma_number_rises_inside(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    at: (int, int),
    then: (int, int),
)
    requires
        two_names(ls, a, links, b, o, at, then) && at.0 == then.0 && at.1 < then.1,
    ensures
        number_of(ls, links, at.0, at.1) < number_of(ls, links, then.0, then.1),
{
    reveal(two_names);
    lemma_number_rises_in_link(ls, a, links, b, o, at, then.1);
}

/// Two names with one number are one name: neither comes before the other.
proof fn lemma_one_number_one_name(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    x: (int, int),
    y: (int, int),
)
    requires
        two_names(ls, a, links, b, o, x, y) && two_names(ls, a, links, b, o, y, x),
        number_of(ls, links, x.0, x.1) == number_of(ls, links, y.0, y.1),
    ensures
        x == y,
{
    if x.0 < y.0 {
        lemma_number_rises_across(ls, a, links, b, o, x, y);
    } else if y.0 < x.0 {
        lemma_number_rises_across(ls, a, links, b, o, y, x);
    } else if x.1 < y.1 {
        lemma_number_rises_inside(ls, a, links, b, o, x, y);
    } else if y.1 < x.1 {
        lemma_number_rises_inside(ls, a, links, b, o, y, x);
    }
}

/// Two names of one place are one name: one place has one step, one step has one number, and each
/// name has its own.
proof fn lemma_one_place_one_name(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    x: (int, int),
    y: (int, int),
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= x.0 < links.len() && 0 <= x.1 < o@[x.0].len() && 0 <= y.0 < links.len() && 0 <= y.1
            < o@[y.0].len(),
        shape_ok(a.schema(), links[x.0]) && shape_ok(a.schema(), links[y.0]),
        o@[x.0][x.1].place() == o@[y.0][y.1].place(),
    ensures
        x == y,
{
    assert(two_names(ls, a, links, b, o, x, y) && two_names(ls, a, links, b, o, y, x)) by {
        reveal(two_names);
    }
    lemma_one_place_one_number(ls, a, links, b, o, x, y);
    lemma_one_number_one_name(ls, a, links, b, o, x, y);
}

/// **The names that a record's links give are new**: none of them named anything before, and no two
/// of them name one place.
pub proof fn lemma_new_names(a: Lineage, links: Seq<StepsToLink>, b: Lineage, o: Ragged<StepHandle>)
    requires
        linked_in_turn(a, links, b, o),
        forall|i: int| 0 <= i < links.len() ==> shape_ok(a.schema(), #[trigger] links[i]),
    ensures
        o@.len() == links.len(),
        forall|i: int, j: int|
            0 <= i < o@.len() && 0 <= j < o@[i].len() ==> a.fact(#[trigger] o@[i][j]) is None,
        forall|i: int, j: int, k: int, m: int|
            0 <= i < o@.len() && 0 <= j < o@[i].len() && 0 <= k < o@.len() && 0 <= m < o@[k].len()
                && (#[trigger] o@[i][j]).place() == (#[trigger] o@[k][m]).place() ==> i == k && j
                == m,
{
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_through(ls, a, links, b, o)) by {
        reveal(linked_in_turn);
    }
    assert(o@.len() == links.len()) by {
        reveal(linked_through);
    }
    assert forall|i: int, j: int| 0 <= i < o@.len() && 0 <= j < o@[i].len() implies a.fact(
        #[trigger] o@[i][j],
    ) is None by {
        lemma_new_name(ls, a, links, b, o, i, j);
    }
    assert forall|i: int, j: int, k: int, m: int|
        0 <= i < o@.len() && 0 <= j < o@[i].len() && 0 <= k < o@.len() && 0 <= m < o@[k].len() && (
        #[trigger] o@[i][j]).place() == (#[trigger] o@[k][m]).place() implies i == k && j == m by {
        lemma_one_place_one_name(ls, a, links, b, o, (i, j), (k, m));
    }
}

} // verus!
