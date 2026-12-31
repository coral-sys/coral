//! **The start of one group, as its ranks see it** ([`GroupStart`]): who is ready to call the
//! library, who has its communicator, whether a rank was refused, and what each rank's call gave.
//! The lock, the clock and the threads around it are `device/comm/join.rs`.
//!
//! Two gates ([`GroupStart::lets_call`], [`GroupStart::all_have`]) pass only while no rank was
//! refused, so nobody enters a call in which it would wait for a rank that never comes. The first
//! gate gives a [`Pass`], and only for one does a start take what a call gave
//! ([`GroupStart::gives`]). That is taken once ([`GroupStart::take_gave`]), also after a refusal: a
//! call that was under way may still end, and its rank then ends what it gave.
//!
//! The calls that a new communicator makes behind the second gate are [`first_calls`].
use coral_driver_ffi::gpu::RankOf;
use vstd::prelude::*;

pub mod first_calls;

verus! {

/// What one rank's call gave, until the rank takes it.
struct Gave<G> {
    rank: u32,
    what: G,
    /// Which of all that was given it is.
    nth: Ghost<nat>,
}

/// One group's start.
pub struct GroupStart<G> {
    /// The ranks that are ready to call the library, each once.
    ready: Vec<u32>,
    /// The ranks that have their communicator, each once.
    have: Vec<u32>,
    refused: bool,
    gave: Vec<Gave<G>>,
    /// How many passes the first gate gave.
    passed: Ghost<nat>,
    /// How many were given so far, and which of them were taken.
    given: Ghost<nat>,
    taken: Ghost<ISet<nat>>,
}

/// **Leave for one rank to call the library**: every rank was ready then, and none was refused.
/// Only the first gate makes one ([`GroupStart::lets_call`]), nothing copies it, and it is spent on
/// what the call gives.
pub struct Pass {
    rank: u32,
    /// Which of all that this start gave it is.
    nth: Ghost<nat>,
}

impl Pass {
    /// Whose it is.
    pub closed spec fn rank(&self) -> u32 {
        self.rank
    }

    /// Which of all that its start gave it is: no two have one number.
    pub closed spec fn nth(&self) -> nat {
        self.nth@
    }
}

/// Whether `at` is a place in a group of a library that was opened for groups of `world`.
pub fn has_place(world: u32, at: RankOf) -> (r: bool)
    ensures
        r <==> at.nranks == world && at.rank < at.nranks,
{
    at.nranks == world && at.rank < at.nranks
}

/// **Whether the tuner plugin counts every communicator that the process `joined`**, so that the
/// library initialized it for each. `live` is its own count, `None` when it cannot be read. A
/// library that could not load the plugin may use a tuner of its own and say nothing, as RCCL does.
pub fn tuned(live: Option<u64>, joined: u64) -> (r: bool)
    ensures
        r <==> (live matches Some(n) && joined <= n),
{
    match live {
        Some(n) => joined <= n,
        None => false,
    }
}

/// Each number is in `v` once.
spec fn each_once(v: Seq<u32>) -> bool {
    forall|i: int, j: int| 0 <= i < j < v.len() ==> #[trigger] v[i] != #[trigger] v[j]
}

/// The names in `v` with `x` behind it.
proof fn lemma_added(v: Seq<u32>, x: u32)
    ensures
        forall|y: u32| #[trigger] v.push(x).contains(y) <==> v.contains(y) || y == x,
{
    assert forall|y: u32| #[trigger] v.push(x).contains(y) <==> v.contains(y) || y == x by {
        if v.contains(y) {
            let k = choose|k: int| 0 <= k < v.len() && v[k] == y;
            assert(v.push(x)[k] == y);
        }
        assert(v.push(x)[v.len() as int] == x);
    }
}

/// Adds `x` to `v` unless it is there.
fn note(v: &mut Vec<u32>, x: u32)
    ensures
        each_once(old(v)@) ==> each_once(final(v)@),
        forall|y: u32| #[trigger] final(v)@.contains(y) <==> old(v)@.contains(y) || y == x,
{
    let ghost was = v@;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len() && v@ == was && forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            return;
        }
        i += 1;
    }
    v.push(x);
    proof {
        lemma_added(was, x);
    }
}

impl<G> GroupStart<G> {
    /// The ranks that are ready.
    pub closed spec fn ready(&self) -> Seq<u32> {
        self.ready@
    }

    /// The ranks that have their communicator.
    pub closed spec fn have(&self) -> Seq<u32> {
        self.have@
    }

    /// A rank was refused.
    pub closed spec fn refused(&self) -> bool {
        self.refused
    }

    /// How many passes the first gate gave.
    pub closed spec fn passed(&self) -> nat {
        self.passed@
    }

    /// How many were given so far.
    pub closed spec fn given(&self) -> nat {
        self.given@
    }

    /// Which of all that was given were taken.
    pub closed spec fn taken(&self) -> ISet<nat> {
        self.taken@
    }

    /// Each rank is noted once, and what waits to be taken was given and not taken, each once.
    pub closed spec fn inv(&self) -> bool {
        &&& each_once(self.ready@) && each_once(self.have@)
        &&& forall|i: int|
            0 <= i < self.gave@.len() ==> (#[trigger] self.gave@[i]).nth@ < self.given@
                && !self.taken@.contains(self.gave@[i].nth@)
        &&& forall|i: int, j: int|
            0 <= i < j < self.gave@.len() ==> (#[trigger] self.gave@[i]).nth@ != (
            #[trigger] self.gave@[j]).nth@
        &&& forall|n: nat| #[trigger] self.taken@.contains(n) ==> n < self.given@
    }

    /// A start in which no rank did anything.
    pub fn new() -> (r: GroupStart<G>)
        ensures
            r.inv() && !r.refused() && r.ready().len() == 0 && r.have().len() == 0 && r.given()
                == 0,
    {
        GroupStart {
            ready: Vec::new(),
            have: Vec::new(),
            refused: false,
            gave: Vec::new(),
            passed: Ghost(0),
            given: Ghost(0),
            taken: Ghost(ISet::empty()),
        }
    }

    /// Whether a rank was refused.
    pub fn is_refused(&self) -> (r: bool)
        ensures
            r == self.refused(),
    {
        self.refused
    }

    /// A rank was refused, or stopped waiting: from here on no gate passes.
    pub fn refuse(&mut self)
        ensures
            final(self).passed() == old(self).passed(),
            old(self).inv() ==> final(self).inv(),
            final(self).refused() && final(self).ready() == old(self).ready() && final(self).have()
                == old(self).have(),
            final(self).given() == old(self).given() && final(self).taken() == old(self).taken(),
    {
        self.refused = true;
    }

    /// The rank `at` is ready to call the library.
    pub fn is_ready(&mut self, at: RankOf)
        ensures
            final(self).passed() == old(self).passed(),
            old(self).inv() ==> final(self).inv(),
            forall|y: u32| #[trigger]
                final(self).ready().contains(y) <==> old(self).ready().contains(y) || y == at.rank,
            final(self).refused() == old(self).refused() && final(self).have() == old(self).have(),
            final(self).given() == old(self).given() && final(self).taken() == old(self).taken(),
    {
        note(&mut self.ready, at.rank);
    }

    /// The rank `at` has its communicator.
    pub fn has_its_own(&mut self, at: RankOf)
        ensures
            final(self).passed() == old(self).passed(),
            old(self).inv() ==> final(self).inv(),
            forall|y: u32| #[trigger]
                final(self).have().contains(y) <==> old(self).have().contains(y) || y == at.rank,
            final(self).refused() == old(self).refused() && final(self).ready() == old(
                self,
            ).ready(),
            final(self).given() == old(self).given() && final(self).taken() == old(self).taken(),
    {
        note(&mut self.have, at.rank);
    }

    /// The gate before the library's call: `nranks` ranks are ready, and none was refused.
    pub fn all_ready(&self, nranks: u32) -> (r: bool)
        ensures
            r <==> !self.refused() && self.ready().len() == nranks,
    {
        !self.refused && self.ready.len() == nranks as usize
    }

    /// **The rank `at` passes the gate before the library's call**, once all of its group are
    /// ready, if none was refused.
    pub fn lets_call(&mut self, at: RankOf) -> (r: Option<Pass>)
        ensures
            old(self).inv() ==> final(self).inv(),
            r is Some <==> !old(self).refused() && old(self).ready().len() == at.nranks,
            r matches Some(p) ==> p.rank() == at.rank && p.nth() == old(self).passed()
                && final(self).passed() == old(self).passed() + 1,
            r is None ==> final(self).passed() == old(self).passed(),
            final(self).refused() == old(self).refused() && final(self).ready() == old(self).ready()
                && final(self).have() == old(self).have(),
            final(self).given() == old(self).given() && final(self).taken() == old(self).taken(),
    {
        if !self.all_ready(at.nranks) {
            return None;
        }
        let ghost nth = self.passed@;
        proof {
            self.passed@ = nth + 1;
        }
        Some(Pass { rank: at.rank, nth: Ghost(nth) })
    }

    /// **A rank's wait ended without what it waited for**: it refuses the group. Gives whether
    /// another rank was refused before.
    pub fn ends_unmet(&mut self) -> (r: bool)
        ensures
            final(self).passed() == old(self).passed(),
            r == old(self).refused(),
            old(self).inv() ==> final(self).inv(),
            final(self).refused() && final(self).ready() == old(self).ready() && final(self).have()
                == old(self).have(),
            final(self).given() == old(self).given() && final(self).taken() == old(self).taken(),
    {
        let before = self.refused;
        self.refused = true;
        before
    }

    /// The gate before the first calls: `nranks` ranks have their communicator, and none was
    /// refused.
    pub fn all_have(&self, nranks: u32) -> (r: bool)
        ensures
            r <==> !self.refused() && self.have().len() == nranks,
    {
        !self.refused && self.have.len() == nranks as usize
    }

    /// The call that `pass` was given for gave `what`: it is for the rank of the pass.
    pub fn gives(&mut self, pass: Pass, what: G)
        ensures
            final(self).passed() == old(self).passed(),
            old(self).inv() ==> final(self).inv(),
            final(self).given() == old(self).given() + 1 && final(self).taken() == old(
                self,
            ).taken(),
            final(self).refused() == old(self).refused() && final(self).ready() == old(self).ready()
                && final(self).have() == old(self).have(),
    {
        let ghost n = self.given@;
        self.gave.push(Gave { rank: pass.rank, what, nth: Ghost(n) });
        proof {
            self.given@ = n + 1;
        }
    }

    /// **The rank `at` takes what its call gave**, if that has come. Each thing that was given is
    /// taken at most once: `nth` says which it was, and it was not taken before.
    pub fn take_gave(&mut self, at: RankOf) -> (r: Option<(G, Ghost<nat>)>)
        ensures
            final(self).passed() == old(self).passed(),
            old(self).inv() ==> final(self).inv(),
            old(self).inv() ==> (r matches Some((_, nth)) ==> nth@ < old(self).given() && !old(
                self,
            ).taken().contains(nth@) && final(self).taken() == old(self).taken().insert(nth@)),
            r is None ==> final(self).taken() == old(self).taken(),
            final(self).given() == old(self).given() && final(self).refused() == old(
                self,
            ).refused(),
            final(self).ready() == old(self).ready() && final(self).have() == old(self).have(),
    {
        let ghost was = *self;
        let mut i: usize = 0;
        while i < self.gave.len()
            invariant
                i <= self.gave@.len() && *self == was && was == *old(self),
            decreases self.gave@.len() - i,
        {
            if self.gave[i].rank == at.rank {
                let Gave { what, nth, .. } = self.gave.remove(i);
                proof {
                    self.taken@ = self.taken@.insert(nth@);
                    let (a, b) = (was.gave@, self.gave@);
                    assert(a[i as int].nth == nth);
                    if was.inv() {
                        assert forall|j: int| 0 <= j < b.len() implies #[trigger] b[j] == a[if j
                            < i {
                            j
                        } else {
                            j + 1
                        }] by {}
                        assert forall|j: int| 0 <= j < b.len() implies (#[trigger] b[j]).nth@
                            < self.given@ && !self.taken@.contains(b[j].nth@) by {
                            let k = if j < i {
                                j
                            } else {
                                j + 1
                            };
                            assert(b[j] == a[k]);
                            if k < i {
                                assert(a[k].nth@ != a[i as int].nth@);
                            } else {
                                assert(a[i as int].nth@ != a[k].nth@);
                            }
                        }
                    }
                }
                return Some((what, nth));
            }
            i += 1;
        }
        None
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn at(rank: u32, nranks: u32) -> RankOf {
        RankOf { rank, nranks }
    }

    /// Both gates need every rank and no refusal; what a call gave is taken once, also after a
    /// refusal.
    #[test]
    fn a_start_passes_whole_or_not_at_all() {
        let (zero, one) = (at(0, 2), at(1, 2));
        let mut s = GroupStart::<u8>::new();
        s.is_ready(one);
        s.is_ready(one);
        assert!(
            !s.all_ready(2) && s.lets_call(one).is_none(),
            "one rank said it twice"
        );
        s.is_ready(zero);
        assert!(s.all_ready(2) && !s.all_have(2));
        let pass = s.lets_call(one).expect("both are ready");
        s.has_its_own(zero);
        s.has_its_own(one);
        assert!(s.all_have(2));
        s.gives(pass, 11);
        assert!(!s.ends_unmet(), "nobody was refused before");
        assert!(s.is_refused() && !s.all_ready(2) && !s.all_have(2));
        assert!(s.lets_call(one).is_none() && s.ends_unmet());
        assert!(s.take_gave(zero).is_none());
        assert_eq!(s.take_gave(one).map(|(what, _)| what), Some(11));
        assert!(s.take_gave(one).is_none(), "taken");
    }

    /// A rank has a place only in a group of the size that the library was opened for.
    #[test]
    fn a_place_is_inside_a_group_of_the_librarys_size() {
        assert!(has_place(2, at(0, 2)) && has_place(2, at(1, 2)));
        assert!(!has_place(2, at(2, 2)) && !has_place(2, at(0, 4)) && !has_place(4, at(1, 2)));
    }

    /// A join needs the tuner plugin's own count to cover it. Controls: a library without the
    /// plugin (the count stays 0), one tuned communicator of two, and a count that cannot be read.
    #[test]
    fn a_join_the_tuner_does_not_count_is_refused() {
        assert!(tuned(Some(1), 1));
        assert!(tuned(Some(2), 1), "another rank's join is counted already");
        assert!(!tuned(Some(0), 1) && !tuned(Some(1), 2) && !tuned(None, 1));
    }
}
