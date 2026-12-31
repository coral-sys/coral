//! Generic facts about a chain read along one edge of the step graph: what an ancestor is by way of
//! a parent, and that steps appended after a prefix change nothing read on the prefix.
use super::Lineage;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{depth, window_steps, DepWindow};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;

verus! {

/// One step further back is one step back from the parent.
pub(super) proof fn lemma_ancestor_step(d: StepGraph, s: StepId, e: EdgeId, k: nat)
    ensures
        ancestor(d, s, e, k + 1) == (match parent(d, s, e) {
            Some(p) => ancestor(d, p, e, k),
            None => None,
        }),
    decreases k,
{
    reveal_with_fuel(ancestor, 2);
    assert(ancestor(d, s, e, 0) == Some(s));
    if k > 0 {
        lemma_ancestor_step(d, s, e, (k - 1) as nat);
    } else {
        if let Some(p) = parent(d, s, e) {
            assert(ancestor(d, p, e, 0) == Some(p));
        }
    }
}

/// A step whose parent on `e` is `p` has `p`'s chain, then itself.
pub proof fn lemma_chain_parent(d: StepGraph, s: StepId, e: EdgeId, p: StepId, cp: Seq<StepId>)
    requires
        parent(d, s, e) == Some(p),
        is_chain_to(d, p, e, cp),
    ensures
        is_chain_to(d, s, e, cp.push(s)),
{
    reveal_with_fuel(ancestor, 2);
    let c = cp.push(s);
    assert forall|back: nat| #[trigger]
        ancestor(d, s, e, back) == (if back < c.len() {
            Some(c[c.len() - 1 - back])
        } else {
            None
        }) by {
        if back == 0 {
            assert(ancestor(d, s, e, 0) == Some(s));
        } else {
            lemma_ancestor_step(d, s, e, (back - 1) as nat);
            assert(ancestor(d, p, e, (back - 1) as nat) == (if back - 1 < cp.len() {
                Some(cp[cp.len() - 1 - (back - 1)])
            } else {
                None
            }));
        }
    }
}

/// A step with no parent on `e` is its own chain.
pub proof fn lemma_chain_first(d: StepGraph, s: StepId, e: EdgeId)
    requires
        parent(d, s, e) is None,
    ensures
        is_chain_to(d, s, e, Seq::<StepId>::empty().push(s)),
{
    reveal_with_fuel(ancestor, 2);
    let c = Seq::<StepId>::empty().push(s);
    assert forall|back: nat| #[trigger]
        ancestor(d, s, e, back) == (if back < c.len() {
            Some(c[c.len() - 1 - back])
        } else {
            None
        }) by {
        if back == 0 {
            assert(ancestor(d, s, e, 0) == Some(s));
        } else {
            lemma_ancestor_step(d, s, e, (back - 1) as nat);
        }
    }
}

/// Steps appended after a prefix change no ancestor of a step of the prefix.
pub(super) proof fn lemma_ancestor_prefix(
    d0: StepGraph,
    d1: StepGraph,
    s: StepId,
    e: EdgeId,
    k: nat,
)
    requires
        d0.steps.len() <= d1.steps.len(),
        forall|i: int| 0 <= i < d0.steps.len() ==> d1.steps[i] == d0.steps[i],
        s.0 < d0.steps.len(),
    ensures
        ancestor(d1, s, e, k) == ancestor(d0, s, e, k),
        ancestor(d0, s, e, k) matches Some(a) ==> a.0 <= s.0,
    decreases k,
{
    reveal_with_fuel(ancestor, 2);
    if k > 0 {
        lemma_ancestor_prefix(d0, d1, s, e, (k - 1) as nat);
        if let Some(p) = ancestor(d0, s, e, (k - 1) as nat) {
            assert(d1.steps[p.0 as int] == d0.steps[p.0 as int]);
        }
    }
}

/// Steps appended after a prefix change no parent of a step of the prefix.
pub proof fn lemma_parent_prefix(d0: StepGraph, d1: StepGraph, s: StepId, e: EdgeId)
    requires
        d0.steps.len() <= d1.steps.len(),
        forall|i: int| 0 <= i < d0.steps.len() ==> d1.steps[i] == d0.steps[i],
        s.0 < d0.steps.len(),
    ensures
        parent(d1, s, e) == parent(d0, s, e),
{
    assert(d1.steps[s.0 as int] == d0.steps[s.0 as int]);
}

/// Parents named on a prefix of the step graph are named on the whole.
pub proof fn lemma_parents_known_prefix(
    d0: StepGraph,
    d1: StepGraph,
    g: StepSchema,
    s: StepId,
    ps: Seq<Option<usize>>,
)
    requires
        d0.steps.len() <= d1.steps.len(),
        forall|i: int| 0 <= i < d0.steps.len() ==> d1.steps[i] == d0.steps[i],
        s.0 < d0.steps.len(),
        parents_known(d0, g, s, ps),
    ensures
        parents_known(d1, g, s, ps),
{
    assert forall|k: int| 0 <= k < ps.len() implies #[trigger] num_is(
        ps[k],
        parent(d1, s, edge(g, k)),
    ) by {
        lemma_parent_prefix(d0, d1, s, edge(g, k));
    }
}

/// **A chain of a step that a prefix of the step graph has is its chain there too**: a chain looks
/// back, and what a later link adds comes after.
pub proof fn lemma_chain_before(
    d0: StepGraph,
    d1: StepGraph,
    s: StepId,
    e: EdgeId,
    chain: Seq<StepId>,
)
    requires
        d0.steps.len() <= d1.steps.len(),
        forall|i: int| 0 <= i < d0.steps.len() ==> d1.steps[i] == d0.steps[i],
        s.0 < d0.steps.len(),
        is_chain_to(d1, s, e, chain),
    ensures
        is_chain_to(d0, s, e, chain),
{
    assert forall|back: nat| #[trigger]
        ancestor(d0, s, e, back) == (if back < chain.len() {
            Some(chain[chain.len() - 1 - back])
        } else {
            None
        }) by {
        lemma_ancestor_prefix(d0, d1, s, e, back);
        assert(ancestor(d1, s, e, back) == (if back < chain.len() {
            Some(chain[chain.len() - 1 - back])
        } else {
            None
        }));
    }
}

/// A chain read on a prefix of the step graph holds on the whole.
pub proof fn lemma_chain_prefix(
    d0: StepGraph,
    d1: StepGraph,
    s: StepId,
    e: EdgeId,
    chain: Seq<StepId>,
)
    requires
        d0.steps.len() <= d1.steps.len(),
        forall|i: int| 0 <= i < d0.steps.len() ==> d1.steps[i] == d0.steps[i],
        s.0 < d0.steps.len(),
        is_chain_to(d0, s, e, chain),
    ensures
        is_chain_to(d1, s, e, chain),
{
    assert forall|back: nat| #[trigger]
        ancestor(d1, s, e, back) == (if back < chain.len() {
            Some(chain[chain.len() - 1 - back])
        } else {
            None
        }) by {
        lemma_ancestor_prefix(d0, d1, s, e, back);
        assert(ancestor(d0, s, e, back) == (if back < chain.len() {
            Some(chain[chain.len() - 1 - back])
        } else {
            None
        }));
    }
}

/// Step `k` of a chain that lists the steps before `s` has step `k - 1` as parent, and the first
/// step has none.
pub proof fn lemma_chain_parent_at(d: StepGraph, s: StepId, e: EdgeId, c: Seq<StepId>, k: int)
    requires
        is_chain_to(d, s, e, c),
        0 <= k < c.len(),
    ensures
        parent(d, c[k], e) == if k == 0 {
            None
        } else {
            Some(c[k - 1])
        },
{
    let back = (c.len() - 1 - k) as nat;
    assert(ancestor(d, s, e, back) == Some(c[k]));
    assert(ancestor(d, s, e, back + 1) == (if back + 1 < c.len() {
        Some(c[c.len() - 1 - (back + 1)])
    } else {
        None
    }));
    reveal_with_fuel(ancestor, 1);
}

/// The steps a window on the chain `c` of a step reaches, oldest first: from distance `lo` to the
/// window's top (its `hi`, or the chain's start).
// verus-lint: allow(no-new-open-spec): the names of a record compare a port's members with it
pub open spec fn chain_window(c: Seq<StepId>, w: DepWindow) -> Seq<StepId> {
    let top: int = match w.hi {
        Some(h) => if h < c.len() {
            h as int
        } else {
            c.len() as int
        },
        None => c.len() as int,
    };
    if w.lo >= top {
        Seq::empty()
    } else {
        c.subrange(c.len() - top, c.len() - w.lo)
    }
}

/// A step's depth on an edge is its chain's length less one.
pub proof fn lemma_depth_chain(d: StepGraph, s: StepId, e: EdgeId, c: Seq<StepId>)
    requires
        is_chain_to(d, s, e, c),
    ensures
        c.len() >= 1,
        depth(d, s, e) + 1 == c.len(),
    decreases s.0,
{
    reveal_with_fuel(ancestor, 2);
    assert(ancestor(d, s, e, 0) == Some(s));
    lemma_ancestor_step(d, s, e, 0);
    match parent(d, s, e) {
        Some(p) => {
            let cp = c.drop_last();
            assert forall|back: nat| #[trigger]
                ancestor(d, p, e, back) == (if back < cp.len() {
                    Some(cp[cp.len() - 1 - back])
                } else {
                    None
                }) by {
                lemma_ancestor_step(d, s, e, back);
                assert(ancestor(d, s, e, back + 1) == (if back + 1 < c.len() {
                    Some(c[c.len() - 1 - (back + 1)])
                } else {
                    None
                }));
            }
            assert(is_chain_to(d, p, e, cp));
            lemma_depth_chain(d, p, e, cp);
        },
        None => {
            assert(ancestor(d, s, e, 1) is None);
        },
    }
}

/// **A window on a step's chain edge reaches the steps of its chain**: `window_steps` along `e`
/// from `s` is `chain_window` of its chain.
pub proof fn lemma_window_chain(d: StepGraph, s: StepId, w: DepWindow, c: Seq<StepId>)
    requires
        is_chain_to(d, s, w.edge, c),
        w.pick is Each,
    ensures
        window_steps(d, s, w) == chain_window(c, w),
{
    lemma_depth_chain(d, s, w.edge, c);
    let ws = window_steps(d, s, w);
    let cw = chain_window(c, w);
    assert(ws.len() == cw.len());
    assert forall|k: int| 0 <= k < ws.len() implies ws[k] == cw[k] by {
        let top: int = match w.hi {
            Some(h) => if h < c.len() {
                h as int
            } else {
                c.len() as int
            },
            None => c.len() as int,
        };
        let back = (top - 1 - k) as nat;
        assert(ancestor(d, s, w.edge, back) == Some(c[c.len() - 1 - back]));
    }
    assert(ws =~= cw);
}

/// No step of a chain is later than its last one.
pub proof fn lemma_chain_low(d: StepGraph, s: StepId, e: EdgeId, c: Seq<StepId>, j: int)
    requires
        is_chain_to(d, s, e, c),
        0 <= j < c.len() && s.0 < d.steps.len(),
    ensures
        c[j].0 <= s.0,
{
    let back = (c.len() - 1 - j) as nat;
    lemma_ancestor_prefix(d, d, s, e, back);
    assert(ancestor(d, s, e, back) == Some(c[j]));
}

/// The chain of the step at position `j` of a chain is the chain's first `j + 1` steps.
pub proof fn lemma_chain_take(d: StepGraph, s: StepId, e: EdgeId, c: Seq<StepId>, j: int)
    requires
        is_chain_to(d, s, e, c),
        0 <= j < c.len(),
    ensures
        is_chain_to(d, c[j], e, c.take(j + 1)),
{
    let m = (c.len() - 1 - j) as nat;
    assert(ancestor(d, s, e, m) == Some(c[j]));
    assert forall|back: nat| #[trigger]
        ancestor(d, c[j], e, back) == (if back < c.take(j + 1).len() {
            Some(c.take(j + 1)[c.take(j + 1).len() - 1 - back])
        } else {
            None
        }) by {
        lemma_ancestor_add(d, s, e, m, back);
        assert(ancestor(d, s, e, m + back) == (if m + back < c.len() {
            Some(c[c.len() - 1 - (m + back)])
        } else {
            None
        }));
    }
}

/// `k + n` steps back from `s` is `n` steps back from the step `k` steps back.
proof fn lemma_ancestor_add(d: StepGraph, s: StepId, e: EdgeId, k: nat, n: nat)
    ensures
        ancestor(d, s, e, k + n) == (match ancestor(d, s, e, k) {
            Some(p) => ancestor(d, p, e, n),
            None => None,
        }),
    decreases n,
{
    if n == 0 {
        if let Some(p) = ancestor(d, s, e, k) {
            assert(ancestor(d, p, e, 0) == Some(p));
        }
    } else {
        lemma_ancestor_add(d, s, e, k, (n - 1) as nat);
        assert(ancestor(d, s, e, k + n) == match ancestor(d, s, e, (k + n - 1) as nat) {
            Some(p) => parent(d, p, e),
            None => None,
        });
        if let Some(p) = ancestor(d, s, e, k) {
            assert(ancestor(d, p, e, n) == match ancestor(d, p, e, (n - 1) as nat) {
                Some(x) => parent(d, x, e),
                None => None,
            });
        }
    }
}

/// One step has one chain on an edge.
pub proof fn lemma_chain_unique(
    d: StepGraph,
    s: StepId,
    e: EdgeId,
    c1: Seq<StepId>,
    c2: Seq<StepId>,
)
    requires
        is_chain_to(d, s, e, c1),
        is_chain_to(d, s, e, c2),
    ensures
        c1 == c2,
{
    let w = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
    lemma_window_chain(d, s, w, c1);
    lemma_window_chain(d, s, w, c2);
    lemma_depth_chain(d, s, e, c1);
    lemma_depth_chain(d, s, e, c2);
    assert(chain_window(c1, w) =~= c1);
    assert(chain_window(c2, w) =~= c2);
}

/// **Two chains that hold one step at one position agree up to it**: chains on one edge in two step
/// graphs, the first a prefix of the second.
pub proof fn lemma_chains_agree(
    d1: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    c1: Seq<StepId>,
    c2: Seq<StepId>,
    j: int,
)
    requires
        d1.steps.len() <= d2.steps.len(),
        forall|i: int| 0 <= i < d1.steps.len() ==> d2.steps[i] == d1.steps[i],
        c1.len() >= 1 && c1.last().0 < d1.steps.len(),
        is_chain_to(d1, c1.last(), e, c1),
        c2.len() >= 1 && is_chain_to(d2, c2.last(), e, c2),
        0 <= j < c1.len(),
        j < c2.len(),
        c1[j] == c2[j],
    ensures
        c1.take(j + 1) == c2.take(j + 1),
{
    lemma_chain_prefix(d1, d2, c1.last(), e, c1);
    lemma_chain_take(d2, c1.last(), e, c1, j);
    lemma_chain_take(d2, c2.last(), e, c2, j);
    lemma_chain_unique(d2, c1[j], e, c1.take(j + 1), c2.take(j + 1));
}

/// **A step has one position**: chains on one edge that hold one step hold it at one position.
pub proof fn lemma_one_position(
    d: StepGraph,
    e: EdgeId,
    c1: Seq<StepId>,
    c2: Seq<StepId>,
    i: int,
    j: int,
)
    requires
        c1.len() >= 1 && is_chain_to(d, c1.last(), e, c1),
        c2.len() >= 1 && is_chain_to(d, c2.last(), e, c2),
        0 <= i < c1.len(),
        0 <= j < c2.len(),
        c1[i] == c2[j],
    ensures
        i == j,
{
    lemma_chain_take(d, c1.last(), e, c1, i);
    lemma_chain_take(d, c2.last(), e, c2, j);
    lemma_chain_unique(d, c1[i], e, c1.take(i + 1), c2.take(j + 1));
    assert(c1.take(i + 1).len() == i + 1 && c2.take(j + 1).len() == j + 1);
}

impl Lineage {
    /// **A window on the input edge from a live step reaches the steps of the step's chain**
    /// (`chain_window`).
    pub proof fn lemma_window_of(&self, t: StepHandle, w: DepWindow)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
            input_edge(self.schema()) == Some(w.edge),
            w.pick is Each,
        ensures
            window_steps(self.step_graph(), self.fact(t)->0.step->Some_0, w) == chain_window(
                self.fact(t)->0.chain,
                w,
            ),
    {
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        lemma_window_chain(
            self.step_graph(),
            self.fact(t)->0.step->Some_0,
            w,
            self.fact(t)->0.chain,
        );
    }

    /// **The load step is on no live step's chain** when the step knows what its chain took in:
    /// every step of the chain holds an input token, and the load step holds none.
    pub proof fn lemma_chain_no_load(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some && f.token_ids is Some,
        ensures
            forall|i: int|
                0 <= i < self.fact(t)->0.chain.len() ==> (#[trigger] self.fact(t)->0.chain[i]).0
                    > 0,
    {
        let g = self.schema();
        let f = self.fact(t)->0;
        let s = f.step->Some_0;
        let r = self.slots@[t.slot as int].step->0;
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(r));
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        let w = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
        lemma_window_chain(self.step_graph(), s, w, f.chain);
        assert(chain_window(f.chain, w) =~= f.chain);
        reveal(edge_chain);
        assert(edge_chain(self.step_graph(), e, s) == f.chain);
        lemma_record_at(self.slots@, self.known_requests@, self.step_graph@, g, t.slot as int);
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, g);
        lemma_took_input_tokens(self.known_requests@, self.step_graph@, e, s);
        self.lemma_kept();
        assert forall|i: int| 0 <= i < f.chain.len() implies (#[trigger] f.chain[i]).0 > 0 by {
            assert(line(
                self.known_requests@.steps,
                edge_chain(self.step_graph(), e, s)[i],
            ).token is Some);
            if f.chain[i].0 == 0 {
                assert(f.chain[i] == StepId(0));
            }
        }
    }

    /// **A live step's chain lists the steps before it on the input edge** (`is_chain_to`).
    pub proof fn lemma_fact_chain(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            input_edge(self.schema()) is Some,
            (self.fact(t)->0.step->Some_0).0 < self.step_graph().steps.len(),
            is_chain_to(
                self.step_graph(),
                self.fact(t)->0.step->Some_0,
                input_edge(self.schema())->Some_0,
                self.fact(t)->0.chain,
            ),
    {
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        lemma_input_edge(self.schema());
    }

    /// The facts of a live step and what the record says of its chain: the edge chain is the step's
    /// chain, and its line says that the chain took in the step's tokens.
    pub(super) proof fn lemma_chain_line(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some && f.token_ids is Some,
        ensures
            ({
                let f = self.fact(t)->0;
                let s = f.step->Some_0;
                let e = input_edge(self.schema())->Some_0;
                &&& s.0 < self.known_requests().steps.len()
                &&& edge_chain(self.step_graph(), e, s) == f.chain
                &&& f.chain.len() > 0 && f.chain.last() == s
                &&& line(self.known_requests().steps, s).took == Some(
                    input_tokens_of(self.schema(), f.token_ids->Some_0),
                )
                &&& forall|i: int|
                    0 <= i < f.chain.len() ==> (#[trigger] line(
                        self.known_requests().steps,
                        f.chain[i],
                    )).token is Some
                &&& f.chain.len() == input_tokens_of(self.schema(), f.token_ids->Some_0).len()
            }),
    {
        let g = self.schema();
        let f = self.fact(t)->0;
        let s = f.step->Some_0;
        let r = self.slots@[t.slot as int].step->0;
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(r));
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        let w = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
        lemma_window_chain(self.step_graph(), s, w, f.chain);
        assert(chain_window(f.chain, w) =~= f.chain);
        reveal(edge_chain);
        assert(edge_chain(self.step_graph(), e, s) == f.chain);
        lemma_record_at(self.slots@, self.known_requests@, self.step_graph@, g, t.slot as int);
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, g);
        lemma_took_input_tokens(self.known_requests@, self.step_graph@, e, s);
        crate::lineage::requests::step_graph::lemma_took_len(
            self.known_requests@,
            self.step_graph@,
            e,
            s,
        );
        self.lemma_chain_parents(t);
    }

    /// **What a live step took in, read off its tokens**: as many whole input tokens as its chain
    /// has steps, and the last of them is the one that the record's line of the step holds, whether
    /// the client or the engine gave it. `lemma_line_of` says this only of a token that the engine
    /// fed.
    pub proof fn lemma_last_row(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some && f.token_ids is Some,
        ensures
            ({
                let f = self.fact(t)->0;
                let tokens = input_tokens_of(self.schema(), f.token_ids->Some_0);
                &&& f.chain.len() > 0 && tokens.len() == f.chain.len()
                &&& f.step->Some_0.0 < self.known_requests().steps.len()
                &&& line(self.known_requests().steps, f.step->Some_0).token == Some(
                    tokens.last(),
                )
                // It is what the step was given, too, unless the step took its token on the GPU.
                &&& f.step->Some_0.0 < self.requests().steps.len()
                &&& !self.learned().contains(f.step->Some_0) ==> line(
                    self.requests().steps,
                    f.step->Some_0,
                ).token == Some(tokens.last())
            }),
    {
        self.lemma_given();
        let f = self.fact(t)->0;
        let r = self.slots@[t.slot as int].step->0;
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(r));
        self.lemma_chain_line(t);
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
        lemma_took_input_token_at(
            self.known_requests@,
            self.step_graph@,
            input_edge(self.schema)->Some_0,
            f.step->Some_0,
            f.chain.len() - 1,
        );
    }

    /// **A chain that is the beginning of another took in the beginning of its tokens.** So a
    /// caller that knows the tokens of one step knows where they lie in those of a step that goes
    /// on from it, without reading them. Every step of a chain is one input token of `width` bytes.
    pub proof fn lemma_token_ids_prefix(&self, u: StepHandle, t: StepHandle)
        requires
            self.inv(),
            self.fact(u) matches Some(f) && f.step is Some && f.token_ids is Some,
            self.fact(t) matches Some(f) && f.step is Some && f.token_ids is Some,
            self.fact(u)->0.chain.len() <= self.fact(t)->0.chain.len(),
            self.fact(u)->0.chain == self.fact(t)->0.chain.subrange(
                0,
                self.fact(u)->0.chain.len() as int,
            ),
        ensures
            ({
                let (a, b) = (self.fact(u)->0.token_ids->0, self.fact(t)->0.token_ids->0);
                &&& a.len() == self.fact(u)->0.chain.len() * self.width() && b.len() == self.fact(
                    t,
                )->0.chain.len() * self.width()
                &&& a.len() <= b.len() && a == b.subrange(0, a.len() as int)
            }),
    {
        let g = self.schema();
        let (x, y) = (self.fact(u)->0, self.fact(t)->0);
        let (a, b) = (x.token_ids->0, y.token_ids->0);
        self.lemma_chain_line(u);
        self.lemma_chain_line(t);
        assert(self.slots@[u.slot as int].step is Some && self.slots@[t.slot as int].step is Some);
        lemma_record_at(self.slots@, self.known_requests@, self.step_graph@, g, u.slot as int);
        lemma_record_at(self.slots@, self.known_requests@, self.step_graph@, g, t.slot as int);
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, g);
        assert forall|i: int| 0 <= i < x.chain.len() implies input_token_at(g, a, i)
            == #[trigger] input_token_at(g, b, i) by {
            let e = input_edge(g)->Some_0;
            assert(x.chain[i] == y.chain[i]);
            lemma_took_input_token_at(self.known_requests@, self.step_graph@, e, x.step->Some_0, i);
            lemma_took_input_token_at(self.known_requests@, self.step_graph@, e, y.step->Some_0, i);
            assert(input_tokens_of(g, a)[i] == input_token_at(g, a, i) && input_tokens_of(g, b)[i]
                == input_token_at(g, b, i));
        }
        lemma_front_input_tokens(g, a, b);
    }

    /// **A live step whose chain took in a client's input tokens, all of its request's input, is
    /// the request's last input step**: its chain holds input tokens, so the step itself holds one,
    /// and the engine fed it none.
    pub proof fn lemma_input_last(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some && f.token_ids is Some && f.fed is None
                && f.input_done,
        ensures
            self.requests().reqs.contains_key(self.fact(t)->0.req),
            self.requests().reqs[self.fact(t)->0.req].last == self.fact(t)->0.step,
    {
        let f = self.fact(t)->0;
        let s = f.step->Some_0;
        self.lemma_chain_line(t);
        assert(line(self.known_requests().steps, f.chain[f.chain.len() - 1]).token is Some);
        assert(self.slots@[t.slot as int].step is Some);
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
    }

    /// **A live step whose chain took in no tokens is a root**, so its chain is empty.
    pub proof fn lemma_root_has_no_tokens(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.token_ids == Some(Seq::<u8>::empty()),
        ensures
            self.fact(t)->0.chain == Seq::<StepId>::empty(),
    {
        if self.fact(t)->0.step is Some {
            self.lemma_chain_line(t);
            assert(input_tokens_of(self.schema(), Seq::<u8>::empty()).len() == 0);
        } else {
            self.lemma_root_chain(t);
        }
    }
}

} // verus!
