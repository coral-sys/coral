//! **Which communicators the captured graphs of one device may hold** ([`Graphs`]). Ending a
//! communicator under a live graph that captured a collective on it hangs RCCL, so the device asks
//! here first. The count is made from the list of live graphs, and nobody keeps one beside it.
use coral_collections::nested_lists::NestedLists;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The graphs of one device.
pub struct Graphs {
    /// For each graph that was made, by its number: the communicators that it captured a collective
    /// on. None once it is destroyed.
    comms: NestedLists<u64>,
    /// For each graph that was made, whether it is live.
    live: Vec<bool>,
    /// For each capture whose end failed, its communicators: whether a graph lives that holds them,
    /// nobody can say.
    pinned: NestedLists<u64>,
}

/// One of `lists` has `x`.
spec fn some_has(lists: &NestedLists<u64>, x: u64) -> bool {
    exists|i: int| 0 <= i < lists@.len() && (#[trigger] lists@[i]).contains(x)
}

/// With `v` behind the others, `now` has what `was` had and what `v` has.
proof fn lemma_one_more(was: &NestedLists<u64>, now: &NestedLists<u64>, v: Seq<u64>, x: u64)
    requires
        now@ == was@.push(v),
    ensures
        some_has(now, x) <==> some_has(was, x) || v.contains(x),
{
    let n = was@.len() as int;
    if some_has(was, x) {
        let i = choose|i: int| 0 <= i < n && (#[trigger] was@[i]).contains(x);
        assert(now@[i].contains(x));
    }
    if v.contains(x) {
        assert(now@[n].contains(x));
    }
    if some_has(now, x) {
        let i = choose|i: int| 0 <= i < now@.len() && (#[trigger] now@[i]).contains(x);
        assert(i < n ==> was@[i].contains(x));
    }
}

/// `v` stands behind the others in `lists`.
fn add(lists: &mut NestedLists<u64>, v: Vec<u64>)
    ensures
        final(lists)@ == old(lists)@.push(v@),
{
    let ghost (was, new) = (lists@, v@);
    let r = lists.push_list();
    lists.put_list(r, v);
    assert(lists@ =~= was.push(new));
}

/// `v` has `x`.
fn has(v: &[u64], x: u64) -> (r: bool)
    ensures
        r == v@.contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len() && forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            return true;
        }
        i += 1;
    }
    false
}

/// How many of `lists` have `x`.
fn count_in(lists: &NestedLists<u64>, x: u64) -> (r: usize)
    ensures
        r == 0 <==> !some_has(lists, x),
{
    let n = lists.lists();
    let mut r: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            r <= i <= n && n == lists@.len(),
            r == 0 <==> forall|k: int| 0 <= k < i ==> !(#[trigger] lists@[k]).contains(x),
        decreases n - i,
    {
        if let Some(v) = lists.list(i) {
            if has(v, x) {
                assert(lists@[i as int].contains(x));
                r += 1;
            }
        }
        i += 1;
    }
    r
}

impl Graphs {
    /// Live graph `graph` may hold each of `comms`.
    pub closed spec fn lives(&self, graph: u64, comms: Seq<u64>) -> bool {
        graph < self.live@.len() && self.live@[graph as int] && self.comms@[graph as int] == comms
    }

    /// Whether a graph that nobody can name may hold `comm`.
    pub closed spec fn pins(&self, comm: u64) -> bool {
        some_has(&self.pinned, comm)
    }

    /// The number of the next graph.
    pub closed spec fn next(&self) -> nat {
        self.live@.len()
    }

    /// Some graph may hold `comm`.
    #[verifier::opaque]
    pub open spec fn holds(&self, comm: u64) -> bool {
        self.pins(comm) || exists|graph: u64, comms: Seq<u64>| #[trigger]
            self.lives(graph, comms) && comms.contains(comm)
    }

    /// Each graph has its list, and one that is gone has nothing in it.
    pub closed spec fn inv(&self) -> bool {
        &&& self.comms@.len() == self.live@.len()
        &&& forall|g: int|
            0 <= g < self.live@.len() && !#[trigger] self.live@[g] ==> self.comms@[g].len() == 0
    }

    /// No graph yet.
    pub fn new() -> (r: Graphs)
        ensures
            r.inv() && r.next() == 0,
            forall|graph: u64, comms: Seq<u64>| !#[trigger] r.lives(graph, comms),
            forall|comm: u64| !#[trigger] r.pins(comm),
    {
        Graphs { comms: NestedLists::new(), live: Vec::new(), pinned: NestedLists::new() }
    }

    /// A live graph has a number below the next one, and one list of communicators.
    pub proof fn lemma_lives(&self, graph: u64, a: Seq<u64>, b: Seq<u64>)
        requires
            self.lives(graph, a) && self.lives(graph, b),
        ensures
            graph < self.next() && a == b,
    {
    }

    /// The lists have a communicator exactly when a live graph may hold it.
    proof fn lemma_listed(&self, comm: u64)
        requires
            self.inv() && self.live@.len() <= u64::MAX,
        ensures
            some_has(&self.comms, comm) <==> exists|graph: u64, comms: Seq<u64>| #[trigger]
                self.lives(graph, comms) && comms.contains(comm),
    {
        let l = self.comms@;
        if some_has(&self.comms, comm) {
            let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).contains(comm);
            assert(self.live@[i]);
            assert(self.lives(i as u64, l[i]));
        }
        if exists|graph: u64, comms: Seq<u64>| #[trigger]
            self.lives(graph, comms) && comms.contains(comm) {
            let (g, cs) = choose|g: u64, cs: Seq<u64>| #[trigger]
                self.lives(g, cs) && cs.contains(comm);
            assert(l[g as int].contains(comm));
        }
    }

    /// **A graph was made that may hold `comms`.** Gives its number, which no other graph of the
    /// device had or gets, also once this one is destroyed.
    pub fn made(&mut self, comms: Vec<u64>) -> (g: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            g == old(self).next() && final(self).next() == g + 1,
            forall|graph: u64, cs: Seq<u64>| #[trigger]
                final(self).lives(graph, cs) <==> old(self).lives(graph, cs) || graph == g && cs
                    == comms@,
            forall|comm: u64| #[trigger] final(self).pins(comm) == old(self).pins(comm),
    {
        let g = self.live.len() as u64;
        add(&mut self.comms, comms);
        self.live.push(true);
        g
    }

    /// The end of a capture that may hold `comms` failed.
    pub fn pin(&mut self, comms: &[u64])
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).next() == old(self).next(),
            forall|graph: u64, cs: Seq<u64>| #[trigger]
                final(self).lives(graph, cs) == old(self).lives(graph, cs),
            forall|comm: u64| #[trigger]
                final(self).pins(comm) <==> old(self).pins(comm) || comms@.contains(comm),
    {
        add(&mut self.pinned, slice_to_vec(comms));
        proof {
            assert forall|comm: u64| #[trigger]
                self.pins(comm) <==> old(self).pins(comm) || comms@.contains(comm) by {
                lemma_one_more(&old(self).pinned, &self.pinned, comms@, comm);
            }
        }
    }

    /// Whether graph `g` is live.
    pub fn is_live(&self, g: u64) -> (r: bool)
        ensures
            r <==> exists|cs: Seq<u64>| #[trigger] self.lives(g, cs),
    {
        let r = g < self.live.len() as u64 && self.live[g as usize];
        assert(r ==> self.lives(g, self.comms@[g as int]));
        r
    }

    /// **Graph `g` was destroyed**: it holds nothing any more. Gives whether it was live.
    pub fn unmade(&mut self, g: u64) -> (r: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).next() == old(self).next(),
            r <==> exists|cs: Seq<u64>| #[trigger] old(self).lives(g, cs),
            forall|graph: u64, cs: Seq<u64>| #[trigger]
                final(self).lives(graph, cs) <==> old(self).lives(graph, cs) && graph != g,
            forall|comm: u64| #[trigger] final(self).pins(comm) == old(self).pins(comm),
    {
        if !self.is_live(g) {
            return false;
        }
        proof {
            assert(self.live.len() == self.live@.len());
            assert(g as usize as int == g as int);
        }
        self.live.set(g as usize, false);
        self.comms.put_list(g as usize, Vec::new());
        true
    }

    /// **How many graphs may hold `comm`.** 0 exactly when none may.
    pub fn count(&self, comm: u64) -> (r: usize)
        requires
            self.inv(),
        ensures
            r == 0 <==> !self.holds(comm),
    {
        proof {
            reveal(Graphs::holds);
            assert(self.live.len() == self.live@.len());
            self.lemma_listed(comm);
        }
        count_in(&self.pinned, comm).saturating_add(count_in(&self.comms, comm))
    }
}

} // verus!
