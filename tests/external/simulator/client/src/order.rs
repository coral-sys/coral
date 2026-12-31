//! **The orders in which queues may run what was handed to them.** Each step goes to one queue and
//! may wait for steps handed over before it. It may run once every earlier step of its queue and
//! every step it waits for has run. [`Queues::ready`] lists all such steps and no other; who runs
//! one is free to take any of them. So whatever is taken, no wait is broken, and something can
//! always run until everything has.
use vstd::prelude::*;

verus! {

/// One step: its queue, and the steps it waits for.
struct Step {
    queue: u32,
    after: Vec<usize>,
}

/// Every step handed over, in order, and which have run.
pub struct Queues {
    steps: Vec<Step>,
    ran: Vec<bool>,
}

/// One step, for proofs.
pub ghost struct GhostStep {
    /// Its queue.
    pub queue: u32,
    /// The steps it waits for, by number.
    pub after: Seq<usize>,
    /// Whether it has run.
    pub ran: bool,
}

/// All that step `i` waits for has run: the earlier steps of its queue, and the steps it names.
pub open spec fn over(s: Seq<GhostStep>, i: int) -> bool {
    &&& forall|j: int| 0 <= j < i && (#[trigger] s[j]).queue == s[i].queue ==> s[j].ran
    &&& forall|k: int| 0 <= k < s[i].after.len() ==> s[(#[trigger] s[i].after[k]) as int].ran
}

/// Step `i` may run now.
pub open spec fn can_run(s: Seq<GhostStep>, i: int) -> bool {
    0 <= i < s.len() && !s[i].ran && over(s, i)
}

/// Each step waits for steps handed over before it alone.
pub open spec fn names_earlier(s: Seq<GhostStep>) -> bool {
    forall|i: int, k: int|
        0 <= i < s.len() && 0 <= k < s[i].after.len() ==> (#[trigger] s[i].after[k]) < i
}

/// What was over for step `i` in `s` is over in `t`, where at least as much has run.
proof fn lemma_over_kept(s: Seq<GhostStep>, t: Seq<GhostStep>, i: int)
    requires
        0 <= i < s.len() <= t.len(),
        names_earlier(s),
        over(s, i),
        forall|j: int|
            0 <= j <= i ==> (#[trigger] t[j]).queue == s[j].queue && t[j].after == s[j].after && (
            s[j].ran ==> t[j].ran),
    ensures
        over(t, i),
{
    assert(t[i].queue == s[i].queue && t[i].after == s[i].after);
    assert forall|j: int| 0 <= j < i && (#[trigger] t[j]).queue == t[i].queue implies t[j].ran by {
        assert(s[j].queue == s[i].queue);
    }
    assert forall|k: int| 0 <= k < t[i].after.len() implies t[(
    #[trigger] t[i].after[k]) as int].ran by {
        let j = s[i].after[k] as int;
        assert(j < i && s[j].ran);
        assert(t[j].queue == s[j].queue);
    }
}

/// While a step has not run, one can.
proof fn lemma_one_can_run(s: Seq<GhostStep>, i: int)
    requires
        names_earlier(s),
        0 <= i < s.len(),
        !s[i].ran,
    ensures
        exists|j: int| #[trigger] can_run(s, j),
    decreases i,
{
    if over(s, i) {
        assert(can_run(s, i));
    } else if exists|j: int| 0 <= j < i && (#[trigger] s[j]).queue == s[i].queue && !s[j].ran {
        let j = choose|j: int| 0 <= j < i && (#[trigger] s[j]).queue == s[i].queue && !s[j].ran;
        lemma_one_can_run(s, j);
    } else {
        let k = choose|k: int|
            0 <= k < s[i].after.len() && !s[(#[trigger] s[i].after[k]) as int].ran;
        lemma_one_can_run(s, s[i].after[k] as int);
    }
}

/// `x` added at the end is the one element more.
proof fn lemma_one_more(s: Seq<usize>, x: usize)
    ensures
        forall|y: usize| #[trigger] s.push(x).contains(y) <==> s.contains(y) || y == x,
{
    let t = s.push(x);
    assert(t[s.len() as int] == x);
    assert forall|y: usize| s.contains(y) implies #[trigger] t.contains(y) by {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == y;
        assert(t[k] == y);
    }
}

impl Queues {
    /// Each step waits for earlier ones alone, and **whatever has run had nothing left to wait
    /// for**. The fields are private and each function here keeps it, so it holds of every value of
    /// this type.
    pub closed spec fn wf(&self) -> bool {
        &&& self.ran@.len() == self.steps@.len()
        &&& names_earlier(self@)
        &&& forall|i: int| 0 <= i < self@.len() && (#[trigger] self@[i]).ran ==> over(self@, i)
    }

    /// The steps.
    pub closed spec fn view(&self) -> Seq<GhostStep> {
        Seq::new(
            self.steps@.len(),
            |i: int|
                GhostStep {
                    queue: self.steps@[i].queue,
                    after: self.steps@[i].after@,
                    ran: self.ran@[i],
                },
        )
    }

    /// **No wait was broken**: of a step that has run, all it waits for has run too.
    pub proof fn lemma_in_order(&self, i: int)
        requires
            self.wf(),
            0 <= i < self@.len(),
            self@[i].ran,
        ensures
            over(self@, i),
    {
    }

    /// Nothing was handed over yet.
    pub fn empty() -> (q: Queues)
        ensures
            q.wf(),
            q@.len() == 0,
    {
        Queues { steps: Vec::new(), ran: Vec::new() }
    }

    /// One more step for `queue`, after the steps `after`: its number. `None`: it names a step that
    /// was not handed over. Then nothing changed.
    pub fn submit(&mut self, queue: u32, after: Vec<usize>) -> (r: Option<usize>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is None ==> final(self)@ == old(self)@ && exists|k: int|
                0 <= k < after@.len() && #[trigger] after@[k] >= old(self)@.len(),
            r matches Some(i) ==> i == old(self)@.len() && final(self)@ == old(self)@.push(
                GhostStep { queue, after: after@, ran: false },
            ),
    {
        let n = self.steps.len();
        let mut k: usize = 0;
        while k < after.len()
            invariant
                *self == *old(self),
                self.wf(),
                n == self.steps@.len(),
                k <= after@.len(),
                forall|j: int| 0 <= j < k ==> #[trigger] after@[j] < n,
            decreases after@.len() - k,
        {
            if after[k] >= n {
                assert(after@[k as int] >= old(self)@.len());
                return None;
            }
            k += 1;
        }
        let ghost was = self@;
        let ghost added = GhostStep { queue, after: after@, ran: false };
        self.steps.push(Step { queue, after });
        self.ran.push(false);
        proof {
            assert(self@ =~= was.push(added));
            assert forall|i: int, k: int|
                0 <= i < self@.len() && 0 <= k < self@[i].after.len() implies (
            #[trigger] self@[i].after[k]) < i by {
                if i < was.len() {
                    assert(self@[i] == was[i]);
                    assert(was[i].after[k] < i);
                }
            }
            assert forall|i: int| 0 <= i < self@.len() && (#[trigger] self@[i]).ran implies over(
                self@,
                i,
            ) by {
                assert(self@[i] == was[i]);
                lemma_over_kept(was, self@, i);
            }
        }
        Some(n)
    }

    /// Whether step `i` has run.
    pub fn has_run(&self, i: usize) -> (r: bool)
        requires
            self.wf(),
            i < self@.len(),
        ensures
            r == self@[i as int].ran,
    {
        self.ran[i]
    }

    /// Whether all that step `i` waits for has run.
    fn is_over(&self, i: usize) -> (r: bool)
        requires
            self.wf(),
            i < self@.len(),
        ensures
            r == over(self@, i as int),
    {
        let queue = self.steps[i].queue;
        let mut j: usize = 0;
        while j < i
            invariant
                self.wf(),
                j <= i < self@.len(),
                queue == self@[i as int].queue,
                forall|m: int| 0 <= m < j && (#[trigger] self@[m]).queue == queue ==> self@[m].ran,
            decreases i - j,
        {
            if self.steps[j].queue == queue && !self.ran[j] {
                assert(self@[j as int].queue == queue && !self@[j as int].ran);
                return false;
            }
            j += 1;
        }
        let mut k: usize = 0;
        while k < self.steps[i].after.len()
            invariant
                self.wf(),
                i < self@.len(),
                k <= self@[i as int].after.len(),
                forall|m: int|
                    0 <= m < i && (#[trigger] self@[m]).queue == self@[i as int].queue
                        ==> self@[m].ran,
                forall|m: int|
                    0 <= m < k ==> self@[(#[trigger] self@[i as int].after[m]) as int].ran,
            decreases self@[i as int].after.len() - k,
        {
            let at = self.steps[i].after[k];
            assert(at == self@[i as int].after[k as int]);
            assert(at < i);
            if !self.ran[at] {
                assert(!self@[self@[i as int].after[k as int] as int].ran);
                return false;
            }
            k += 1;
        }
        true
    }

    /// **Every step that may run now, and no other.** Empty: everything has run.
    pub fn ready(&self) -> (v: Vec<usize>)
        requires
            self.wf(),
        ensures
            forall|k: int| 0 <= k < v@.len() ==> can_run(self@, (#[trigger] v@[k]) as int),
            forall|i: int| #[trigger] can_run(self@, i) ==> v@.contains(i as usize),
            v@.len() == 0 ==> forall|i: int| 0 <= i < self@.len() ==> (#[trigger] self@[i]).ran,
    {
        let mut v: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < self.steps.len()
            invariant
                self.wf(),
                i <= self@.len(),
                self@.len() == self.steps@.len(),
                forall|k: int| 0 <= k < v@.len() ==> can_run(self@, (#[trigger] v@[k]) as int),
                forall|j: int| j < i && #[trigger] can_run(self@, j) ==> v@.contains(j as usize),
            decreases self.steps@.len() - i,
        {
            assert(self@[i as int].ran == self.ran@[i as int]);
            if !self.ran[i] && self.is_over(i) {
                proof {
                    lemma_one_more(v@, i);
                }
                v.push(i);
            }
            i += 1;
        }
        proof {
            if v@.len() == 0 {
                assert forall|i: int| 0 <= i < self@.len() implies (#[trigger] self@[i]).ran by {
                    if !self@[i].ran {
                        lemma_one_can_run(self@, i);
                    }
                }
            }
        }
        v
    }

    /// Step `i` has run. It asks that the step could: so a step is marked only when all it waits
    /// for has run.
    pub fn mark(&mut self, i: usize)
        requires
            old(self).wf(),
            can_run(old(self)@, i as int),
        ensures
            final(self).wf(),
            final(self)@ == old(self)@.update(
                i as int,
                GhostStep { ran: true, ..old(self)@[i as int] },
            ),
    {
        let ghost was = self@;
        self.ran.set(i, true);
        proof {
            assert(self@ =~= was.update(i as int, GhostStep { ran: true, ..was[i as int] }));
            assert forall|j: int, k: int|
                0 <= j < self@.len() && 0 <= k < self@[j].after.len() implies (
            #[trigger] self@[j].after[k]) < j by {
                assert(self@[j].after == was[j].after);
                assert(was[j].after[k] < j);
            }
            assert forall|j: int| 0 <= j < self@.len() && (#[trigger] self@[j]).ran implies over(
                self@,
                j,
            ) by {
                assert(j == i || was[j].ran);
                assert(over(was, j));
                lemma_over_kept(was, self@, j);
            }
        }
    }
}

} // verus!
