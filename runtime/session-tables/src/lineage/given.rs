//! **What a step was given, and what the host knows of it.** The lineage keeps two records of its
//! steps:
//!
//! - [`Lineage::requests`]: what each step was given when it was linked. A step that took its token
//!   on the GPU was given a filler there. A run holds these input tokens, so this record only grows
//!   and no line of it changes.
//! - [`Lineage::known_requests`]: what the host knows. It has the token in place of the filler once
//!   the host has read it, over the step graph in which that step follows no step on the feed edge
//!   ([`Lineage::seen`]). A request may go on from such a step, and then its input is right for
//!   this record alone.
//!
//! They have the same requests, and their lines agree in all but the tokens of the learned steps
//! and what is known of the tokens that a chain took in ([`given_like`]). So what reads only whose
//! a step is, who fed it, and where a request's own steps begin, can read either
//! ([`step_owners_ok`]).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::requests::learned::*;
use super::requests::record_below::*;
use super::requests::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::lemma_chain_rises;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::feed_edge_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{edge_chain, input_value, takes_input_token, Served};
use vstd::prelude::*;

mod values;

verus! {

// ---------------------------------------------------------------- The two records
/// Line `a` is what a step was given, `b` what the host knows of it: one request, one giver, one
/// base, and one token unless the step `learned` its token.
// verus-lint: allow(no-new-open-spec): a flat conjunction over two lines
pub(super) open spec fn line_like(a: StepLine, b: StepLine, learned: bool) -> bool {
    lines_same_shape(a, b) && a.base == b.base && (!learned ==> a.token == b.token)
}

/// Every line of `a` is like the line of `b` at its place (`line_like`).
#[verifier::opaque]
pub(super) open spec fn given_like(
    a: Seq<StepLine>,
    b: Seq<StepLine>,
    learned: Set<StepId>,
) -> bool {
    a.len() == b.len() && forall|i: int|
        0 <= i < a.len() ==> line_like(#[trigger] a[i], b[i], learned.contains(StepId(i as nat)))
}

/// In a new record, what the steps were given is what the host knows.
pub(super) proof fn lemma_like_same(a: Seq<StepLine>, learned: Set<StepId>)
    ensures
        given_like(a, a, learned),
{
    reveal(given_like);
}

/// What `given_like` says, for each step that there is.
pub(super) proof fn lemma_like_at(a: Seq<StepLine>, b: Seq<StepLine>, learned: Set<StepId>)
    requires
        given_like(a, b, learned),
    ensures
        a.len() == b.len(),
        forall|s: StepId|
            s.0 < a.len() ==> line_like(#[trigger] line(a, s), line(b, s), learned.contains(s)),
{
    reveal(given_like);
    assert forall|s: StepId| s.0 < a.len() implies line_like(
        #[trigger] line(a, s),
        line(b, s),
        learned.contains(s),
    ) by {
        assert(line_like(
            a[s.0 as int],
            b[s.0 as int],
            learned.contains(StepId(s.0 as int as nat)),
        ));
    }
}

/// Steps that are linked are given what the host knows of them then.
pub(super) proof fn lemma_like_grown(
    a: Seq<StepLine>,
    b: Seq<StepLine>,
    more: Seq<StepLine>,
    learned: Set<StepId>,
)
    requires
        given_like(a, b, learned),
    ensures
        given_like(a + more, b + more, learned),
{
    reveal(given_like);
    assert forall|i: int| 0 <= i < (a + more).len() implies line_like(
        #[trigger] (a + more)[i],
        (b + more)[i],
        learned.contains(StepId(i as nat)),
    ) by {
        if i < a.len() {
            assert(line_like(a[i], b[i], learned.contains(StepId(i as nat))));
        }
    }
}

/// The host learns the token of step `s`, or the tokens of its chain: what the steps were given is
/// as before.
pub(super) proof fn lemma_like_learned(
    a: Seq<StepLine>,
    b: Seq<StepLine>,
    b2: Seq<StepLine>,
    learned: Set<StepId>,
    learned2: Set<StepId>,
    s: StepId,
)
    requires
        given_like(a, b, learned),
        b2.len() == b.len() && s.0 < b.len(),
        learned2 == learned || learned2 == learned.insert(s),
        line_like(line(b, s), line(b2, s), learned2.contains(s)),
        forall|x: StepId| x != s && x.0 < b.len() ==> #[trigger] line(b2, x) == line(b, x),
    ensures
        given_like(a, b2, learned2),
{
    reveal(given_like);
    assert forall|i: int| 0 <= i < a.len() implies line_like(
        #[trigger] a[i],
        b2[i],
        learned2.contains(StepId(i as nat)),
    ) by {
        let x = StepId(i as nat);
        assert(line_like(a[i], b[i], learned.contains(x)));
        assert(b[i] == line(b, x) && b2[i] == line(b2, x));
        if x != s {
            assert(line(b2, x) == line(b, x));
        }
    }
}

// ---------------------------------------------------------------- What reads either record
/// The steps of a client step's chain from its `base` on are client steps of its request, and its
/// `base` is on the chain.
#[verifier::opaque]
pub open spec fn own_part_ok(t: Seq<StepLine>, d: StepGraph, e: EdgeId, s: StepId) -> bool {
    let (l, c) = (line(t, s), edge_chain(d, e, s));
    l.is_client() ==> c.contains(l.base) && forall|i: int|
        0 <= i < c.len() && c[i].0 >= l.base.0 ==> (#[trigger] line(t, c[i])).client_of(l.req->0)
}

/// Request `q`'s last input step, if it has one, is a client step of `q`.
// verus-lint: allow(no-new-open-spec): a named piece of step_owners_ok
pub open spec fn last_ok(t: LineageLog, q: ReqId) -> bool {
    t.reqs[q].last matches Some(l) ==> l.0 < t.steps.len() && line(t.steps, l).client_of(q)
}

/// **The record marks the steps right** for the step graph `d` with input edge `e`: whose step each
/// one is, and which steps are a request's input. It is [`requests_ok`] without the input tokens:
/// nothing here says what a chain took in.
#[verifier::opaque]
pub open spec fn step_owners_ok(t: LineageLog, d: StepGraph, e: EdgeId) -> bool {
    &&& t.steps.len() == d.steps.len()
    &&& forall|s: StepId| s.0 < d.steps.len() ==> #[trigger] own_part_ok(t.steps, d, e, s)
    &&& forall|q: ReqId| #[trigger] t.reqs.contains_key(q) ==> last_ok(t, q)
}

/// A right record says rightly which steps are each request's own (`step_owners_ok`).
pub(super) proof fn lemma_marks(t: LineageLog, d: StepGraph, e: EdgeId)
    requires
        requests_ok(t, d, e),
    ensures
        step_owners_ok(t, d, e),
{
    reveal(requests_ok);
    reveal(step_owners_ok);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] own_part_ok(
        t.steps,
        d,
        e,
        s,
    ) by {
        assert(line_ok(t.steps, d, e, s));
        lemma_line_own(t.steps, d, e, s);
    }
    assert forall|q: ReqId| #[trigger] t.reqs.contains_key(q) implies last_ok(t, q) by {
        assert(req_ok(t, q));
    }
}

/// A record that is like one that marks the steps right does so too.
proof fn lemma_marks_like(
    a: LineageLog,
    b: LineageLog,
    learned: Set<StepId>,
    d: StepGraph,
    e: EdgeId,
)
    requires
        step_owners_ok(b, d, e),
        given_like(a.steps, b.steps, learned) && a.reqs == b.reqs,
    ensures
        step_owners_ok(a, d, e),
{
    reveal(step_owners_ok);
    reveal(own_part_ok);
    lemma_like_at(a.steps, b.steps, learned);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] own_part_ok(
        a.steps,
        d,
        e,
        s,
    ) by {
        assert(own_part_ok(b.steps, d, e, s));
        let c = edge_chain(d, e, s);
        lemma_chain_rises(d, e, s);
        if line(a.steps, s).is_client() {
            assert(line_like(line(a.steps, s), line(b.steps, s), learned.contains(s)));
            assert forall|i: int| 0 <= i < c.len() && c[i].0 >= line(a.steps, s).base.0 implies (
            #[trigger] line(a.steps, c[i])).client_of(line(a.steps, s).req->0) by {
                assert(c[i].0 <= s.0) by {
                    if i < c.len() - 1 {
                        assert(c[i].0 < c[c.len() - 1].0);
                    }
                }
                assert(line(b.steps, c[i]).client_of(line(b.steps, s).req->0));
            }
        }
    }
    assert forall|q: ReqId| #[trigger] a.reqs.contains_key(q) implies last_ok(a, q) by {
        assert(last_ok(b, q));
    }
}

/// If a record says rightly which steps are each request's own, so does the record cut to its first
/// `n` steps.
proof fn lemma_marks_below(t: LineageLog, d: StepGraph, e: EdgeId, n: nat)
    requires
        step_owners_ok(t, d, e),
        n <= d.steps.len(),
    ensures
        step_owners_ok(record_below(t, n), step_graph_upto(d, n), e),
{
    reveal(step_owners_ok);
    reveal(own_part_ok);
    let (tn, dn) = (record_below(t, n), step_graph_upto(d, n));
    assert forall|s: StepId| s.0 < dn.steps.len() implies #[trigger] own_part_ok(
        tn.steps,
        dn,
        e,
        s,
    ) by {
        assert(own_part_ok(t.steps, d, e, s));
        lemma_step_chain_below(t, d, e, n, s);
    }
    assert forall|q: ReqId| #[trigger] tn.reqs.contains_key(q) implies last_ok(tn, q) by {
        lemma_request_below(t, n, q);
        assert(last_ok(t, q));
    }
}

/// A client step's own steps begin somewhere on its chain.
pub proof fn lemma_client_base_on_chain(t: LineageLog, d: StepGraph, e: EdgeId, l: StepId)
    requires
        step_owners_ok(t, d, e),
        l.0 < t.steps.len(),
        line(t.steps, l).is_client(),
    ensures
        exists|i: int|
            0 <= i < edge_chain(d, e, l).len() && #[trigger] edge_chain(d, e, l)[i] == line(
                t.steps,
                l,
            ).base,
{
    reveal(step_owners_ok);
    reveal(own_part_ok);
    assert(own_part_ok(t.steps, d, e, l));
    let c = edge_chain(d, e, l);
    let i = choose|i: int| 0 <= i < c.len() && c[i] == line(t.steps, l).base;
    assert(c[i] == line(t.steps, l).base);
}

/// A request owns the same steps in two records that are alike.
proof fn lemma_own_like(
    a: LineageLog,
    b: LineageLog,
    learned: Set<StepId>,
    d: StepGraph,
    e: EdgeId,
    q: ReqId,
    l: StepId,
)
    requires
        given_like(a.steps, b.steps, learned) && a.reqs == b.reqs,
        l.0 < a.steps.len(),
    ensures
        own_steps_of(a, d, e, q, l) == own_steps_of(b, d, e, q, l),
{
    lemma_like_at(a.steps, b.steps, learned);
    let (x, y) = (own_steps_of(a, d, e, q, l), own_steps_of(b, d, e, q, l));
    assert(line_like(line(a.steps, l), line(b.steps, l), learned.contains(l)));
    assert forall|s: StepId| #[trigger] x.contains(s) == y.contains(s) by {
        if s.0 < a.steps.len() {
            assert(line_like(line(a.steps, s), line(b.steps, s), learned.contains(s)));
        }
    }
    assert(x =~= y);
}

/// In two records that are alike the same step may be a request's first output step. `at`: the
/// request, its last input step, and the step in question.
proof fn lemma_first_like(
    a: LineageLog,
    b: LineageLog,
    learned: Set<StepId>,
    d: StepGraph,
    lk: LinksV,
    at: (ReqId, StepId, StepId),
)
    requires
        given_like(a.steps, b.steps, learned),
    ensures
        first_out_ok(a, d, lk, at.0, at.1, at.2) == first_out_ok(b, d, lk, at.0, at.1, at.2),
{
    let f = at.2;
    lemma_like_at(a.steps, b.steps, learned);
    if f.0 < a.steps.len() {
        assert(line_like(line(a.steps, f), line(b.steps, f), learned.contains(f)));
    }
}

/// **A link gives its new steps what the host knows of them**, and changes no line.
pub(super) proof fn lemma_linked_given(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
)
    requires
        old.inv(),
        new.linked(old, l, o),
    ensures
        old.requests().steps.is_prefix_of(new.requests().steps),
        new.requests().steps.len() == new.known_requests().steps.len() && new.requests().reqs
            == new.known_requests().reqs,
        forall|s: StepId|
            old.requests().steps.len() <= s.0 < new.known_requests().steps.len()
                ==> #[trigger] line(new.requests().steps, s) == line(new.known_requests().steps, s),
{
    old.lemma_given_after(l);
}

impl Lineage {
    /// The lines of what the steps were given, after `l`: its new steps get the same lines as in
    /// the record.
    pub(super) open spec fn given_after(&self, l: StepsToLink) -> Seq<StepLine> {
        let (n, t) = (self.known_requests@.steps.len(), self.record_after(l).steps);
        self.given@ + t.subrange(n as int, t.len() as int)
    }

    /// The lines of what the steps were given agree with the record after `l`.
    pub(super) proof fn lemma_given_after(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            given_like(self.given_after(l), self.record_after(l).steps, self.learned()),
            lines_in_form(self.given_after(l), self.schema()),
            self.given@.is_prefix_of(self.given_after(l)) && self.given@.len()
                == self.known_requests@.steps.len(),
            self.given_after(l).len() == self.record_after(l).steps.len(),
            forall|i: int|
                self.given@.len() <= i < self.given_after(l).len() ==> #[trigger] self.given_after(
                    l,
                )[i] == self.record_after(l).steps[i],
    {
        self.lemma_lines_after(l);
        lemma_like_at(self.given@, self.known_requests@.steps, self.learned@);
        let (a, b, t, n) = (
            self.given@,
            self.known_requests@.steps,
            self.record_after(l).steps,
            self.known_requests@.steps.len() as int,
        );
        let more = t.subrange(n, t.len() as int);
        assert(t =~= b + more) by {
            assert(b =~= t.subrange(0, n));
            assert forall|i: int| 0 <= i < t.len() implies t[i] == (b + more)[i] by {
                if i < n {
                    assert(b[i] == t.subrange(0, n)[i]);
                }
            }
        }
        lemma_like_grown(a, b, more, self.learned@);
        assert(a =~= (a + more).subrange(0, a.len() as int));
        reveal(lines_in_form);
        assert forall|i: int| 0 <= i < (a + more).len() implies in_form(
            #[trigger] (a + more)[i],
            self.schema(),
        ) by {
            if i >= n {
                assert((a + more)[i] == t[i]);
            } else {
                assert(in_form(a[i], self.schema()));
            }
        }
    }

    /// **The two records agree** in all but the tokens of the learned steps.
    pub(super) proof fn lemma_given(&self)
        requires
            self.inv(),
        ensures
            given_like(self.requests().steps, self.known_requests().steps, self.learned()),
            self.requests().reqs == self.known_requests().reqs && self.requests().steps.len()
                == self.known_requests().steps.len(),
            forall|s: StepId|
                s.0 < self.known_requests().steps.len() ==> line_like(
                    #[trigger] line(self.requests().steps, s),
                    line(self.known_requests().steps, s),
                    self.learned().contains(s),
                ),
            lines_in_form(self.requests().steps, self.schema()),
    {
        lemma_like_at(self.given@, self.known_requests@.steps, self.learned@);
    }

    /// The record of what the steps were given marks them right.
    pub(super) proof fn lemma_given_marks(&self)
        requires
            self.inv(),
        ensures
            step_owners_ok(self.requests(), self.step_graph(), input_edge(self.schema())->0),
    {
        reveal(record_ok);
        self.lemma_given();
        lemma_marks(self.known_requests(), self.step_graph(), input_edge(self.schema())->0);
        lemma_marks_like(
            self.requests(),
            self.known_requests(),
            self.learned(),
            self.step_graph(),
            input_edge(self.schema())->0,
        );
    }

    /// The record of what the steps were given also marks them right when it is cut to its first
    /// `n` steps, over the graph cut there: for a run that has the session's first steps.
    pub proof fn lemma_marked_below(&self, n: nat)
        requires
            self.inv(),
            n <= self.step_graph().steps.len(),
        ensures
            step_owners_ok(
                record_below(self.requests(), n),
                step_graph_upto(self.step_graph(), n),
                schema_links(self.schema()).input_edge,
            ),
    {
        self.lemma_given_marks();
        self.lemma_input_edge_at();
        lemma_marks_below(
            self.requests(),
            self.step_graph(),
            schema_links(self.schema()).input_edge,
            n,
        );
    }

    /// The first output step of a request, and the steps that it owns, are the same in both
    /// records.
    pub(super) proof fn lemma_given_owns(&self, lk: LinksV, q: ReqId, l: StepId, f: StepId)
        requires
            self.inv(),
            l.0 < self.known_requests().steps.len(),
        ensures
            first_out_ok(self.requests(), self.step_graph(), lk, q, l, f) == first_out_ok(
                self.known_requests(),
                self.step_graph(),
                lk,
                q,
                l,
                f,
            ),
            own_steps_of(self.requests(), self.step_graph(), lk.input_edge, q, l) == own_steps_of(
                self.known_requests(),
                self.step_graph(),
                lk.input_edge,
                q,
                l,
            ),
    {
        self.lemma_given();
        lemma_own_like(
            self.requests(),
            self.known_requests(),
            self.learned(),
            self.step_graph(),
            lk.input_edge,
            q,
            l,
        );
        lemma_first_like(
            self.requests(),
            self.known_requests(),
            self.learned(),
            self.step_graph(),
            lk,
            (q, l, f),
        );
    }

    /// What step `s` holds in run `z` is what the host knows of it: a step that learned its token
    /// holds the token that the record says (`held_step_input`), and any other one what it holds in
    /// `r`.
    // verus-lint: allow(no-new-open-spec): the clause of knows_run, which its quantifier is matched by
    pub open spec fn knows_step_input(
        &self,
        r: Run,
        z: Run,
        lk: LinksV,
        cx: CodecEnv,
        s: StepId,
    ) -> bool {
        let id = input_value(lk, s);
        &&& takes_input_token(z, lk, s) == takes_input_token(r, lk, s)
        &&& if self.learned().contains(s) {
            line(self.known_requests().steps, s).token is Some ==> held_step_input(
                keys::value_links(lk),
                line(self.known_requests().steps, s),
            ).meaning(cx) == Some(z.ingress[id])
        } else {
            takes_input_token(r, lk, s) ==> z.ingress[id] == r.ingress[id]
        }
    }

    /// **`z` is the run `r` as the host knows it**: its steps are those of the seen graph, and each
    /// holds what the host knows of it.
    #[verifier::opaque]
    pub open spec fn knows_run(&self, r: Run, z: Run, lk: LinksV, cx: CodecEnv) -> bool {
        &&& z.step_graph.steps.is_prefix_of(self.seen().steps) && z.step_graph.steps.len()
            == r.step_graph.steps.len() && z.engine_fed == r.engine_fed
        &&& forall|s: StepId|
            s.0 < r.step_graph.steps.len() ==> #[trigger] self.knows_step_input(r, z, lk, cx, s)
    }

    /// While no step of the run learned its token, the run as the host knows it is the run itself.
    pub proof fn lemma_nothing_learned(&self, r: Run, lk: LinksV, cx: CodecEnv)
        requires
            self.inv(),
            forall|x: StepId|
                x.0 < r.step_graph.steps.len() ==> !#[trigger] self.learned().contains(x),
            r.step_graph.steps.is_prefix_of(self.step_graph().steps),
        ensures
            self.knows_run(r, r, lk, cx),
    {
        reveal(Lineage::knows_run);
        reveal(seen_step_graph);
        let (d, n) = (self.step_graph(), r.step_graph.steps.len());
        lemma_seen(d, schema_links(self.schema()), self.learned());
        assert(r.step_graph.steps =~= self.seen().steps.subrange(0, n as int)) by {
            assert forall|i: int| 0 <= i < n implies r.step_graph.steps[i]
                == #[trigger] self.seen().steps[i] by {
                assert(!self.learned().contains(StepId(i as nat)));
                assert(r.step_graph.steps[i] == d.steps.subrange(0, n as int)[i]);
            }
        }
    }

    /// The two runs have the same parents on the three edges that a rule's steps are read along.
    proof fn lemma_known_parents(&self, r: Run, z: Run, lk: LinksV, cx: CodecEnv)
        requires
            schema_links(self.schema()) == step_graph_links(lk),
            lk.feed matches Some(f) ==> feed_edge_apart(lk, f.edge),
            r.step_graph.steps.is_prefix_of(self.step_graph().steps),
            self.knows_run(r, z, lk, cx),
        ensures
            z.step_graph.steps.len() == r.step_graph.steps.len(),
            forall|i: int|
                0 <= i < r.step_graph.steps.len() ==> (#[trigger] z.step_graph.steps[i]).stage
                    == r.step_graph.steps[i].stage,
            forall|s: StepId, e: EdgeId|
                e == lk.input_edge || e == lk.across || e == lk.within ==> #[trigger] parent(
                    z.step_graph,
                    s,
                    e,
                ) == parent(r.step_graph, s, e),
    {
        reveal(Lineage::knows_run);
        let (d, d2, l) = (self.step_graph(), self.seen(), schema_links(self.schema()));
        lemma_step_graph_links(lk);
        lemma_seen(d, l, self.learned());
        assert forall|i: int| 0 <= i < r.step_graph.steps.len() implies r.step_graph.steps[i]
            == d.steps[i] && z.step_graph.steps[i] == d2.steps[i] by {
            assert(r.step_graph.steps[i] == d.steps.subrange(
                0,
                r.step_graph.steps.len() as int,
            )[i]);
            assert(z.step_graph.steps[i] == d2.steps.subrange(
                0,
                z.step_graph.steps.len() as int,
            )[i]);
        }
        assert forall|i: int| 0 <= i < r.step_graph.steps.len() implies (
        #[trigger] z.step_graph.steps[i]).stage == r.step_graph.steps[i].stage by {
            assert(d2.steps[i].stage == d.steps[i].stage);
        }
        assert forall|s: StepId, e: EdgeId|
            e == lk.input_edge || e == lk.across || e == lk.within implies #[trigger] parent(
            z.step_graph,
            s,
            e,
        ) == parent(r.step_graph, s, e) by {
            if s.0 < r.step_graph.steps.len() {
                assert(parent(r.step_graph, s, e) == parent(d, s, e));
                assert(parent(z.step_graph, s, e) == parent(d2, s, e));
            }
        }
    }

    /// **The run as the host knows it agrees with what the host knows**, if the run agrees with
    /// what its steps were given: its input tokens, and its request table.
    pub proof fn lemma_known_run(&self, w: Served, z: Served, lk: LinksV)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(lk),
            lk.feed matches Some(f) ==> feed_edge_apart(lk, f.edge),
            w.r.step_graph.steps.is_prefix_of(self.step_graph().steps),
            run_matches_log_inputs(
                w.r,
                lk,
                w.sem.codecs,
                LineageLog {
                    steps: self.requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.requests().reqs,
                },
            ),
            map_agrees(
                w,
                lk,
                LineageLog {
                    steps: self.requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.requests().reqs,
                },
            ),
            forall|q: ReqId| #[trigger]
                w.m.contains_key(q) ==> self.requests().reqs[q].last is Some && (
                self.requests().reqs[q].last->0).0 < w.r.step_graph.steps.len(),
            z == (Served { r: z.r, ..w }),
            self.knows_run(w.r, z.r, lk, w.sem.codecs),
        ensures
            z.r.step_graph.steps.is_prefix_of(self.seen().steps) && z.r.step_graph.steps.len()
                == w.r.step_graph.steps.len(),
            run_matches_log_inputs(
                z.r,
                lk,
                w.sem.codecs,
                LineageLog {
                    steps: self.known_requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.known_requests().reqs,
                },
            ),
            map_agrees(
                z,
                lk,
                LineageLog {
                    steps: self.known_requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.known_requests().reqs,
                },
            ),
            // Both records agree on whose each step is and on what each request asked for.
            map_agrees(
                z,
                lk,
                LineageLog {
                    steps: self.requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.requests().reqs,
                },
            ),
    {
        let (n, l, cx) = (w.r.step_graph.steps.len(), self.learned(), w.sem.codecs);
        let a = LineageLog {
            steps: self.requests().steps.take(n as int),
            reqs: self.requests().reqs,
        };
        let b = LineageLog {
            steps: self.known_requests().steps.take(n as int),
            reqs: self.known_requests().reqs,
        };
        self.lemma_given();
        self.lemma_known_lines();
        self.lemma_known_parents(w.r, z.r, lk, cx);
        assert(z.r.step_graph.steps.is_prefix_of(self.seen().steps)) by {
            reveal(Lineage::knows_run);
        }
        assert(given_like(a.steps, b.steps, l)) by {
            reveal(given_like);
            assert forall|i: int| 0 <= i < a.steps.len() implies line_like(
                #[trigger] a.steps[i],
                b.steps[i],
                l.contains(StepId(i as nat)),
            ) by {
                assert(line_like(
                    self.requests().steps[i],
                    self.known_requests().steps[i],
                    l.contains(StepId(i as nat)),
                ));
            }
        }
        lemma_like_at(a.steps, b.steps, l);
        assert(run_matches_log_inputs(z.r, lk, cx, b)) by {
            reveal(run_matches_log_inputs);
            reveal(Lineage::knows_run);
            assert forall|s: StepId| s.0 < b.steps.len() implies {
                &&& #[trigger] takes_input_token(z.r, lk, s) == (line(b.steps, s).token is Some)
                &&& line(b.steps, s).token is Some ==> held_step_input(
                    keys::value_links(lk),
                    line(b.steps, s),
                ).meaning(cx) == Some(z.r.ingress[input_value(lk, s)])
                &&& z.r.engine_fed.contains(input_value(lk, s)) == line(b.steps, s).fed
            } by {
                lemma_agrees_at(w.r, lk, cx, a, s);
                assert(line_like(line(a.steps, s), line(b.steps, s), l.contains(s)));
                assert(self.knows_step_input(w.r, z.r, lk, cx, s));
                assert(line(b.steps, s) == line(self.known_requests().steps, s));
            }
        }
        // The table: over the graph as read first, then over the lines as known.
        assert forall|q: ReqId| #[trigger] z.m.contains_key(q) implies entry_agrees(
            z,
            lk,
            a,
            q,
            z.m[q],
        ) && entry_agrees(z, lk, b, q, z.m[q]) by {
            assert(entry_agrees(w, lk, a, q, w.m[q])) by {
                reveal(map_agrees);
            }
            reveal(entry_agrees);
            let (x, f) = (a.reqs[q].last->0, StepId(w.m[q].first_out));
            lemma_chain_same(w.r.step_graph, z.r.step_graph, lk.input_edge, x);
            assert(own_steps_of(a, z.r.step_graph, lk.input_edge, q, x) =~= own_steps_of(
                a,
                w.r.step_graph,
                lk.input_edge,
                q,
                x,
            ));
            assert(first_out_ok(a, z.r.step_graph, lk, q, x, f)) by {
                assert(z.r.step_graph.steps[f.0 as int].stage
                    == w.r.step_graph.steps[f.0 as int].stage);
                assert(parent(z.r.step_graph, f, lk.input_edge) == parent(
                    w.r.step_graph,
                    f,
                    lk.input_edge,
                ));
            }
            assert(line_like(line(a.steps, x), line(b.steps, x), l.contains(x)));
            lemma_own_like(a, b, l, z.r.step_graph, lk.input_edge, q, x);
            lemma_first_like(a, b, l, z.r.step_graph, lk, (q, x, f));
        }
        reveal(map_agrees);
    }
}

} // verus!
