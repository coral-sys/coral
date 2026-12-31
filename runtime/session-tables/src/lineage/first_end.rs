//! **Which link ends in its request's first output step** ([`Lineage::may_end_at_first_output`]),
//! said of the session before the link: the caller decides it before it links anything, and other
//! links of the same record do not change it ([`lemma_first_ends`]).
//!
//! `first_out_ok` says the same of the session after the link, where the step is there. Two batched
//! requests of one record may both go on from the last input step of one request. Then both end so,
//! and the older one is the first (`request_table::is_first_out`).
#[cfg(verus_keep_ghost)]
use super::linked_steps::{lemma_linked_feed, lemma_linked_step, step_input_taken};
#[cfg(verus_keep_ghost)]
use super::record::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
#[cfg(verus_keep_ghost)]
use super::*;
use super::{Lineage, StepsToLink, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::feed_parent;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The step that link `l` ends in, when it is made on `d`.
// verus-lint: allow(no-new-open-spec): one number, read where a record's rows are numbered
pub open spec fn end_step(d: Lineage, l: StepsToLink) -> StepId {
    StepId((d.step_graph().steps.len() + new_steps(d.schema(), l) - 1) as nat)
}

/// Lineage may make link `l`: the four conditions of a link.
// verus-lint: allow(no-new-open-spec): the four conditions that every link is asked, by one name
pub open spec fn may_link(d: Lineage, l: StepsToLink) -> bool {
    shape_ok(d.schema(), l) && d.live_ok(l) && d.inputs_continue_request(l) && d.parents_ok(l)
}

/// Every link of `links` from `from` on may be made on `d`, and no two of them take in the last
/// input token of one request.
#[verifier::opaque]
pub open spec fn links_compatible(d: Lineage, links: Seq<StepsToLink>, from: int) -> bool {
    &&& forall|i: int| from <= i < links.len() ==> may_link(d, #[trigger] links[i])
    &&& forall|i: int, j: int|
        from <= i < j < links.len() && d.completed_input_request(#[trigger] links[i]) is Some
            ==> d.completed_input_request(links[i]) != d.completed_input_request(
            #[trigger] links[j],
        )
}

/// The line, in session `b`, of step `s`, the last one that link `l` made on `a`: its request, and
/// the token that it took in.
// verus-lint: allow(no-new-open-spec): what a record's note of one output is read from
pub open spec fn last_step_line_ok(a: Lineage, b: Lineage, l: StepsToLink, s: StepId) -> bool {
    let (t, q) = (b.requests(), a.taker(l));
    &&& s.0 < t.steps.len() && s.0 < b.step_graph().steps.len()
    &&& line(t.steps, s).req == Some(q) && t.reqs.contains_key(q)
    &&& line(t.steps, s).token == step_input_taken(a, l, new_steps(a.schema(), l) - 1) && line(
        t.steps,
        s,
    ).fed == feeds_input_tokens(l)
}

/// What session `b` says of step `s`, the last one that link `l` made on `a`: its line, and whether
/// it may be its request's first output step.
// verus-lint: allow(no-new-open-spec): what a record's note of one output is read from
pub open spec fn last_step_as_foretold(
    a: Lineage,
    b: Lineage,
    l: StepsToLink,
    s: StepId,
    lk: LinksV,
) -> bool {
    let (t, q) = (b.requests(), a.taker(l));
    &&& last_step_line_ok(a, b, l, s)
    &&& a.may_end_at_first_output(l) == (t.reqs[q].last matches Some(x) && first_out_ok(
        t,
        b.step_graph(),
        lk,
        q,
        x,
        s,
    ))
}

/// Step `s` may be the first output step of request `q` in the session `b`.
spec fn begins_at(b: Lineage, q: ReqId, s: StepId, lk: LinksV) -> bool {
    b.requests().reqs[q].last matches Some(x) && first_out_ok(
        b.requests(),
        b.step_graph(),
        lk,
        q,
        x,
        s,
    )
}

/// The last step `s` that link `l` made on `a`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct EndAt<'t> {
    a: Lineage,
    l: StepsToLink<'t>,
    s: StepId,
    lk: LinksV,
}

/// What the links of a rule say of its schema, as far as a first output step is concerned.
proof fn lemma_links_read(g: StepSchema, lk: LinksV)
    requires
        links_of(g, lk),
    ensures
        lk.input_first == g.rule.input_first && lk.first_stage == StageId(
            g.rule.first_stage as nat,
        ),
        lk.input_edge == edge(g, g.input as int) && lk.across == edge(g, g.rule.across as int)
            && lk.within == edge(g, g.rule.within as int),
{
    reveal(links_of);
    reveal(schema_links);
    lemma_step_graph_links(lk);
}

impl Lineage {
    /// **The step that `l` ends in may be its request's first output step**: it takes in the last
    /// input token, where the first output step does that; or it follows the request's last input
    /// step, and no step between or inside records.
    // verus-lint: allow(no-new-open-spec): what a submission decides of a row before it links it
    pub open spec fn may_end_at_first_output(&self, l: StepsToLink) -> bool {
        match l.take {
            LinkInputs::Input { .. } => self.schema().rule.input_first
                && self.completed_input_request(l) is Some,
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => false,
            LinkInputs::Parent => !self.schema().rule.input_first && self.follows_input(l),
        }
    }

    /// `l` goes on from its request's last input step, and from no step between or inside records.
    // verus-lint: allow(no-new-open-spec): the last arm of `may_end_at_first_output`
    pub open spec fn follows_input(&self, l: StepsToLink) -> bool {
        let (g, f) = (self.schema(), self.fact_of(l.parent(self.schema().input as int)));
        &&& f.step is Some && self.requests().reqs[f.req].last == f.step
        &&& self.fact_of(l.parent(g.rule.across as int)).step is None
        &&& self.fact_of(l.parent(g.rule.within as int)).step is None
    }

    /// `may_end_at_first_output`, decided before the link is made: at most four array accesses.
    pub fn check_ends_at_first_output(&self, l: &StepsToLink) -> (r: bool)
        requires
            self.inv(),
            may_link(*self, *l),
        ensures
            r == self.may_end_at_first_output(*l),
    {
        proof {
            self.lemma_fits(*l);
        }
        let g = &self.schema.rule;
        match &l.take {
            LinkInputs::Input { .. } => self.check_ends_in_output(l),
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => false,
            LinkInputs::Parent => {
                let (input, across, within) = (
                    l.parents[self.schema.input].1[0],
                    l.parents[g.across].1[0],
                    l.parents[g.within].1[0],
                );
                proof {
                    self.lemma_after_last(*l);
                    self.lemma_parent_live(*l, self.schema().input as int);
                    self.lemma_parent_live(*l, self.schema().rule.across as int);
                    self.lemma_parent_live(*l, self.schema().rule.within as int);
                }
                assert(*input == l.parent(self.schema().input as int) && *across == l.parent(
                    self.schema().rule.across as int,
                ) && *within == l.parent(self.schema().rule.within as int));
                let begins = self.input_token_ids(across).is_some() && self.input_token_ids(
                    within,
                ).is_some();
                !g.input_first && self.is_last_input(input) && begins
            },
        }
    }

    /// A link that goes on without a token follows, on the input edge, its request's last input
    /// step exactly when that step's chain took in input tokens that a client sent. And its request
    /// has its last input step.
    proof fn lemma_after_last(&self, l: StepsToLink)
        requires
            self.inv(),
            may_link(*self, l),
            l.take is Parent,
        ensures
            ({
                let f = self.fact_of(l.parent(self.schema().input as int));
                let t = self.requests();
                &&& f.req == self.taker(l) && t.reqs.contains_key(f.req)
                &&& t.reqs[f.req].last is Some
                &&& (f.step is Some && t.reqs[f.req].last == f.step) == (f.step is Some
                    && f.token_ids is Some && f.fed is None && f.input_done)
            }),
    {
        self.lemma_fits(l);
        self.lemma_after_ends(l);
        let u = l.parent(self.schema().input as int);
        let f = self.fact_of(u);
        self.lemma_parent_live(l, self.schema().input as int);
        if f.step is Some {
            assert(f.input_done);
            if f.token_ids is Some && f.fed is None {
                self.lemma_input_last(u);
            }
            assert(self.slots@[u.slot as int].step is Some);
            lemma_record_at(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                u.slot as int,
            );
            self.lemma_last_line(f.req);
        }
    }

    /// The last input step of a request is a step of the run whose line is a client's, and the
    /// input tokens that its chain took in are known.
    proof fn lemma_last_line(&self, q: ReqId)
        requires
            self.inv(),
            self.requests().reqs.contains_key(q),
            self.requests().reqs[q].last is Some,
        ensures
            ({
                let x = self.requests().reqs[q].last->0;
                &&& x.0 < self.requests().steps.len() && self.requests().steps.len()
                    == self.step_graph().steps.len()
                &&& line(self.requests().steps, x).client_of(q) && line(
                    self.known_requests().steps,
                    x,
                ).client_of(q) && line(self.known_requests().steps, x).took is Some
            }),
    {
        self.lemma_known_lines();
        self.lemma_given();
        reveal(requests_ok);
        assert(req_ok(self.known_requests(), q));
    }

    /// Where the first output step takes in the last input token: an input link ends in its
    /// request's last input step, of the first output stage, exactly when it takes that token in.
    proof fn lemma_input_end_made(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            old.inv(),
            new.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            l.take is Input,
            old.schema().rule.input_first,
        ensures
            ({
                let (t, s) = (new.requests(), end_step(old, l));
                old.may_end_at_first_output(l) == (t.reqs[old.taker(l)].last == Some(s)
                    && new.step_graph().steps[s.0 as int].stage == StageId(
                    old.schema().rule.first_stage as nat,
                ))
            }),
    {
        let q = old.taker(l);
        Lineage::lemma_shape(old.schema(), l);
        if old.completed_input_request(l) is Some {
            Lineage::lemma_linked_grows(old, new, l, o);
            Lineage::lemma_linked_input_last(old, new, l, o);
            new.lemma_last_first(q);
        } else {
            old.lemma_input_known(l);
            Lineage::lemma_last_kept(old, new, l, o, q);
            if old.requests().reqs[q].last is Some {
                old.lemma_last_line(q);
            }
        }
    }

    /// Where the first output step takes in the last input token: a link that takes in no input
    /// token leaves its request's last input step before its own.
    proof fn lemma_later_end_made(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            old.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            !(l.take is Input),
        ensures
            ({
                let last = old.requests().reqs[old.taker(l)].last;
                last matches Some(x) && x.0 < old.step_graph().steps.len()
                    && new.requests().reqs[old.taker(l)].last == last
            }),
    {
        old.lemma_after_ends(l);
        Lineage::lemma_last_kept(old, new, l, o, old.taker(l));
        old.lemma_last_line(old.taker(l));
    }

    /// Where the first output step takes in no token: what a link without a token leaves of its one
    /// step, and whether that may be the first output step.
    proof fn lemma_round_end_made(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            old.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            links_of(old.schema(), lk),
            l.take is Parent,
            !old.schema().rule.input_first,
        ensures
            ({
                let (t, q, s) = (
                    new.requests(),
                    old.taker(l),
                    StepId(old.step_graph().steps.len()),
                );
                let ln = line(t.steps, s);
                s.0 < t.steps.len() && ln.req == Some(q) && ln.token is None
                    ==> old.may_end_at_first_output(l) == first_out_ok(
                    t,
                    new.step_graph(),
                    lk,
                    q,
                    t.reqs[q].last->0,
                    s,
                )
            }),
    {
        old.lemma_after_last(l);
        Lineage::lemma_later_end_made(old, new, l, o);
        old.lemma_round_made(l);
        lemma_links_read(old.schema(), lk);
        assert(new.step_graph() == old.step_graph_after(l));
    }

    /// The line of a link's last step.
    proof fn lemma_end_line(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            old.inv(),
            may_link(old, l),
            new.linked(old, l, o),
        ensures
            ({
                let (t, q, s) = (new.requests(), old.taker(l), end_step(old, l));
                &&& s.0 < t.steps.len() && s.0 < new.step_graph().steps.len()
                    && old.step_graph().steps.len() <= s.0
                &&& line(t.steps, s).req == Some(q) && t.reqs.contains_key(q)
                &&& line(t.steps, s).token == step_input_taken(
                    old,
                    l,
                    new_steps(old.schema(), l) - 1,
                ) && line(t.steps, s).fed == feeds_input_tokens(l)
            }),
    {
        Lineage::lemma_shape(old.schema(), l);
        lemma_linked_step(old, new, l, o, new_steps(old.schema(), l) - 1);
    }

    /// Whether a link's last step may be its request's first output step, right after a link that
    /// takes in input tokens.
    proof fn lemma_end_of_input(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            old.inv(),
            new.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            links_of(old.schema(), lk),
            l.take is Input,
        ensures
            begins_at(new, old.taker(l), end_step(old, l), lk) == old.may_end_at_first_output(l),
    {
        lemma_links_read(old.schema(), lk);
        Lineage::lemma_end_line(old, new, l, o);
        if lk.input_first {
            Lineage::lemma_input_end_made(old, new, l, o);
        }
    }

    /// Whether a link's last step may be its request's first output step, right after a link that
    /// takes in no input token.
    proof fn lemma_end_of_later(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            old.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            links_of(old.schema(), lk),
            !(l.take is Input),
        ensures
            begins_at(new, old.taker(l), end_step(old, l), lk) == old.may_end_at_first_output(l),
    {
        lemma_links_read(old.schema(), lk);
        Lineage::lemma_end_line(old, new, l, o);
        Lineage::lemma_later_end_made(old, new, l, o);
        if l.take is Parent && !lk.input_first {
            Lineage::lemma_round_end_made(old, new, l, o, lk);
        }
    }

    /// **What a link leaves of its last step** (`last_step_as_foretold`), right after it.
    proof fn lemma_end_made(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            old.inv(),
            new.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            links_of(old.schema(), lk),
        ensures
            last_step_as_foretold(old, new, l, end_step(old, l), lk),
    {
        Lineage::lemma_end_line(old, new, l, o);
        if l.take is Input {
            Lineage::lemma_end_of_input(old, new, l, o, lk);
        } else {
            Lineage::lemma_end_of_later(old, new, l, o, lk);
        }
    }

    /// The request that a link works for is registered.
    pub proof fn lemma_linked_request_known(&self, l: StepsToLink)
        requires
            self.inv(),
            may_link(*self, l),
        ensures
            self.requests().reqs.contains_key(self.taker(l)),
    {
        if l.take is Input {
            self.lemma_input_known(l);
        } else {
            self.lemma_after_ends(l);
        }
    }

    /// The request of an input link is registered.
    proof fn lemma_input_known(&self, l: StepsToLink)
        requires
            self.inv(),
            may_link(*self, l),
            l.take is Input,
        ensures
            self.requests().reqs.contains_key(self.taker(l)),
    {
        let root = *l.take->Input_root;
        self.lemma_input_in(l);
        assert(self.slots@[root.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[root.slot as int].step->0));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            root.slot as int,
        );
    }

    /// The step of a link without a token, where the first output step takes in none: its parents
    /// on the rule's three edges, and its stage when it follows an input step.
    proof fn lemma_round_made(&self, l: StepsToLink)
        requires
            self.inv(),
            may_link(*self, l),
            l.take is Parent,
            !self.schema().rule.input_first,
        ensures
            ({
                let (g, d, s) = (
                    self.schema(),
                    self.step_graph_after(l),
                    StepId(self.step_graph().steps.len()),
                );
                &&& parent(d, s, edge(g, g.input as int)) == self.fact_of(
                    l.parent(g.input as int),
                ).step
                &&& parent(d, s, edge(g, g.rule.across as int)) == self.fact_of(
                    l.parent(g.rule.across as int),
                ).step
                &&& parent(d, s, edge(g, g.rule.within as int)) == self.fact_of(
                    l.parent(g.rule.within as int),
                ).step
                &&& self.fact_of(l.parent(g.input as int)).step is Some
                    ==> d.steps[s.0 as int].stage == StageId(g.rule.first_stage as nat)
            }),
    {
        let g = self.schema();
        self.lemma_fits(l);
        self.lemma_new_parent_at(l, 0, g.input as int);
        self.lemma_new_parent_at(l, 0, g.rule.across as int);
        self.lemma_new_parent_at(l, 0, g.rule.within as int);
        self.lemma_step_graph_after_at(l, 0);
        assert(self.goes_on_ok(l));
        let u = l.parent(g.input as int);
        self.lemma_parent_live(l, g.input as int);
        if self.fact_of(u).step is Some {
            assert(self.slots@[u.slot as int].step is Some);
            assert(self.live_step_ok(self.slots@[u.slot as int].step->0));
            assert(self.after_last_input(l));
        }
    }

    /// `may_end_at_first_output` of a link that may be made stays when another one is made, and so
    /// does what it takes in.
    proof fn lemma_first_end_kept(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        l2: StepsToLink,
    )
        requires
            old.inv(),
            may_link(old, l),
            may_link(old, l2),
            new.linked(old, l, o),
        ensures
            new.schema() == old.schema(),
            new.may_end_at_first_output(l2) == old.may_end_at_first_output(l2),
            new.taker(l2) == old.taker(l2),
            new.completed_input_request(l2) == old.completed_input_request(l2),
            forall|j: int| #[trigger] step_input_taken(new, l2, j) == step_input_taken(old, l2, j),
    {
        let g = old.schema();
        old.lemma_fits(l2);
        Lineage::lemma_linked_grows(old, new, l, o);
        Lineage::lemma_takes_last_kept(old, new, l, o, l2);
        assert forall|k: int| 0 <= k < l2.parents@.len() implies new.fact_of(
            #[trigger] l2.parent(k),
        ) == old.fact_of(l2.parent(k)) by {
            old.lemma_parent_live(l2, k);
            Lineage::lemma_fact_kept(old, new, l, o, l2.parent(k));
        }
        match l2.take {
            LinkInputs::Input { root, .. } => {
                old.lemma_input_in(l2);
                Lineage::lemma_fact_kept(old, new, l, o, *root);
            },
            LinkInputs::Delivered { root, .. } => Lineage::lemma_fact_kept(old, new, l, o, *root),
            LinkInputs::Fed { .. } => {},
            LinkInputs::Parent => {
                old.lemma_after_last(l2);
                old.lemma_last_open(l);
                Lineage::lemma_last_kept(old, new, l, o, old.taker(l2));
            },
        }
    }

    /// Another link leaves the last step of an earlier one as it was.
    proof fn lemma_end_stays(
        e: EndAt,
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
    )
        requires
            old.inv(),
            new.inv(),
            may_link(old, l),
            new.linked(old, l, o),
            links_of(old.schema(), e.lk),
            last_step_as_foretold(e.a, old, e.l, e.s, e.lk),
        ensures
            last_step_as_foretold(e.a, new, e.l, e.s, e.lk),
    {
        let (q, s, lk) = (e.a.taker(e.l), e.s, e.lk);
        let (t, t2) = (old.requests(), new.requests());
        old.lemma_fits(l);
        Lineage::lemma_linked_grows(old, new, l, o);
        Lineage::lemma_linked_lines(old, new, l, o);
        assert(t2.steps[s.0 as int] == t.steps[s.0 as int]);
        assert(new.step_graph().steps[s.0 as int] == old.step_graph().steps[s.0 as int]);
        if old.completed_input_request(l) == Some(q) {
            // The request had no last input step yet, and gets one after `s`.
            old.lemma_last_open(l);
            Lineage::lemma_linked_input_last(old, new, l, o);
            Lineage::lemma_shape(old.schema(), l);
            let x = t2.reqs[q].last->0;
            assert(x.0 > s.0);
            if parent(new.step_graph(), s, lk.input_edge) == Some(x) {
                new.lemma_parent_before(s, lk.input_edge, x);
            }
        } else {
            Lineage::lemma_last_kept(old, new, l, o, q);
            lemma_parent_prefix(old.step_graph(), new.step_graph(), s, lk.input_edge);
            lemma_parent_prefix(old.step_graph(), new.step_graph(), s, lk.across);
            lemma_parent_prefix(old.step_graph(), new.step_graph(), s, lk.within);
        }
    }

    /// A parent is an earlier step.
    proof fn lemma_parent_before(&self, s: StepId, e: EdgeId, p: StepId)
        requires
            self.inv(),
            s.0 < self.step_graph().steps.len(),
            parent(self.step_graph(), s, e) == Some(p),
        ensures
            p.0 < s.0,
    {
        reveal(step_graph_wf);
    }
}

// ---------------------------------------------------------------- A whole record
/// The first `k` links of `links` were made one after another from `a` on, `ls[i]` before link `i`;
/// the others may still be made.
#[verifier::opaque]
spec fn made_to(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    k: int,
) -> bool {
    let (a, d) = (ls[0], ls[k]);
    &&& d.inv() && d.schema() == a.schema() && a.step_graph().steps.len()
        <= d.step_graph().steps.len()
    &&& links_compatible(d, links, k)
    &&& forall|i: int| k <= i < links.len() ==> link_means_same(a, d, #[trigger] links[i])
    &&& forall|i: int| 0 <= i < k ==> batched_request_stands(a, d, #[trigger] links[i], o@[i], lk)
}

/// What a finished batched request says at `d`, under one name: a proof that opens `made_to` for
/// another of its facts does not unfold it.
#[verifier::opaque]
spec fn batched_request_stands(
    a: Lineage,
    d: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    lk: LinksV,
) -> bool {
    batched_request_made(a, d, l, o, lk) && all_handles_name_steps(a, d, l, o)
}

/// Link `l` says the same on `d` as on `a`.
spec fn link_means_same(a: Lineage, d: Lineage, l: StepsToLink) -> bool {
    &&& d.may_end_at_first_output(l) == a.may_end_at_first_output(l) && d.taker(l) == a.taker(l)
        && d.completed_input_request(l) == a.completed_input_request(l)
    &&& forall|j: int| #[trigger] step_input_taken(d, l, j) == step_input_taken(a, l, j)
}

/// **Batched request `l` of a record whose links were made on `a` one after another**: `o` names
/// its steps in `b`, and its last one is a new step, with the request and the token that the link
/// gives it, and may be its request's first output step exactly when the link said so before
/// (`last_step_as_foretold`).
// verus-lint: allow(no-new-open-spec): what a record's note of one output is read from
pub open spec fn batched_request_made(
    a: Lineage,
    b: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    lk: LinksV,
) -> bool {
    &&& o.len() > 0
    &&& b.fact(o.last()) matches Some(f) && {
        &&& f.req == a.taker(l)
        &&& f.step matches Some(s) && a.step_graph().steps.len() <= s.0 && last_step_as_foretold(
            a,
            b,
            l,
            s,
            lk,
        )
    }
}

/// `s` is a step of `b` with the request that link `l` works for, and with what the link takes in
/// at place `j`.
// verus-lint: allow(no-new-open-spec): a part of `handle_names_marked_step`, unfolded with it
pub open spec fn step_made(a: Lineage, b: Lineage, l: StepsToLink, s: StepId, j: int) -> bool {
    let t = b.requests();
    &&& s.0 < t.steps.len() && s.0 < b.step_graph().steps.len()
    &&& line(t.steps, s).req == Some(a.taker(l)) && line(t.steps, s).token == step_input_taken(
        a,
        l,
        j,
    ) && line(t.steps, s).fed == feeds_input_tokens(l)
}

/// The last token of a batched request names step `z`.
// verus-lint: allow(no-new-open-spec): a part of `handle_names_marked_step`, unfolded with it
pub open spec fn batched_request_ends_at(b: Lineage, o: Seq<StepHandle>, z: int) -> bool {
    b.fact(o.last()) matches Some(e) && {
        &&& e.step matches Some(last) && last.0 == z
    }
}

/// **Name `i` of batched request `l` is of the step that the link marks there**: it is as many
/// steps before the batched request's last one as the mark is before the link's last, with the
/// request and the token that the link gives it. `batched_request_made` says it of the last name.
// verus-lint: allow(no-new-open-spec): what a record's note of one of several outputs is read from
pub open spec fn handle_names_marked_step(
    a: Lineage,
    b: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    i: int,
) -> bool {
    let j = a.marked(l, i);
    &&& b.fact(o[i]) matches Some(f) && {
        &&& f.req == a.taker(l)
        &&& f.step matches Some(s) && step_made(a, b, l, s, j) && batched_request_ends_at(
            b,
            o,
            s.0 + new_steps(a.schema(), l) - 1 - j,
        )
    }
}

/// Each name in `o` is of the step that link `l` marks there (`handle_names_marked_step`): one name
/// for each mark, and one for the last step.
#[verifier::opaque]
pub open spec fn all_handles_name_steps(
    a: Lineage,
    b: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
) -> bool {
    o.len() == l.marks@.len() + 1 && forall|i: int|
        0 <= i < o.len() ==> #[trigger] handle_names_marked_step(a, b, l, o, i)
}

/// A batched request that is still to come says the same after one more link.
proof fn lemma_batched_request_waits(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    k: int,
    i: int,
)
    requires
        ls[k].inv(),
        links_compatible(ls[k], links, k),
        0 <= k < i < links.len(),
        ls[k + 1].linked(ls[k], links[k], o@[k]),
        link_means_same(ls[0], ls[k], links[i]),
    ensures
        link_means_same(ls[0], ls[k + 1], links[i]),
{
    let (a, d, e, l) = (ls[0], ls[k], ls[k + 1], links[i]);
    assert(may_link(d, links[k]) && may_link(d, l)) by {
        reveal(links_compatible);
    }
    Lineage::lemma_first_end_kept(d, e, links[k], o@[k], l);
    assert forall|j: int| #[trigger] step_input_taken(e, l, j) == step_input_taken(a, l, j) by {
        assert(step_input_taken(d, l, j) == step_input_taken(a, l, j));
    }
}

/// A batched request that was made stays so after one more link.
proof fn lemma_batched_request_stays(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    k: int,
    i: int,
)
    requires
        ls[k].inv() && ls[k + 1].inv(),
        may_link(ls[k], links[k]),
        links_of(ls[k].schema(), lk),
        0 <= i < k < links.len(),
        ls[k + 1].linked(ls[k], links[k], o@[k]),
        batched_request_stands(ls[0], ls[k], links[i], o@[i], lk),
    ensures
        batched_request_stands(ls[0], ls[k + 1], links[i], o@[i], lk),
{
    reveal(batched_request_stands);
    let (a, d, e) = (ls[0], ls[k], ls[k + 1]);
    lemma_tokens_stay(a, d, e, (links[k], o@[k]), (links[i], o@[i]));
    Lineage::lemma_fact_kept(d, e, links[k], o@[k], o@[i].last());
    Lineage::lemma_end_stays(
        EndAt { a, l: links[i], s: d.fact(o@[i].last())->0.step->0, lk },
        d,
        e,
        links[k],
        o@[k],
    );
}

/// The step names of a batched request that was made name the same steps after one more link. `x`:
/// that link and its step names. `y`: those of the batched request.
proof fn lemma_tokens_stay(
    a: Lineage,
    d: Lineage,
    e: Lineage,
    x: (StepsToLink, Seq<StepHandle>),
    y: (StepsToLink, Seq<StepHandle>),
)
    requires
        d.inv(),
        may_link(d, x.0),
        e.linked(d, x.0, x.1),
        all_handles_name_steps(a, d, y.0, y.1),
    ensures
        all_handles_name_steps(a, e, y.0, y.1),
{
    reveal(all_handles_name_steps);
    let (l, o) = y;
    Lineage::lemma_linked_grows(d, e, x.0, x.1);
    d.lemma_fits(x.0);
    Lineage::lemma_linked_lines(d, e, x.0, x.1);
    assert(handle_names_marked_step(a, d, l, o, o.len() - 1));
    Lineage::lemma_fact_kept(d, e, x.0, x.1, o.last());
    assert forall|i: int| 0 <= i < o.len() implies #[trigger] handle_names_marked_step(
        a,
        e,
        l,
        o,
        i,
    ) by {
        assert(handle_names_marked_step(a, d, l, o, i));
        Lineage::lemma_fact_kept(d, e, x.0, x.1, o[i]);
        let s = d.fact(o[i])->0.step->0;
        assert(e.requests().steps[s.0 as int] == d.requests().steps[s.0 as int]);
    }
}

/// Step name `i` of the batched request that the next link makes.
proof fn lemma_token_new(
    a: Lineage,
    d: Lineage,
    e: Lineage,
    l: StepsToLink,
    t: Seq<StepHandle>,
    i: int,
)
    requires
        d.inv(),
        may_link(d, l),
        d.schema() == a.schema(),
        link_means_same(a, d, l),
        e.linked(d, l, t),
        0 <= i < t.len(),
    ensures
        handle_names_marked_step(a, e, l, t, i),
{
    let j = d.marked(l, i);
    Lineage::lemma_shape(d.schema(), l);
    lemma_last_token(d, e, l, t);
    assert(e.fact(t[i]) == Some(d.fact_after(l, j)));
    lemma_linked_step(d, e, l, t, j);
    assert(step_input_taken(d, l, j) == step_input_taken(a, l, j));
}

/// The step names of the batched request that the next link makes.
proof fn lemma_tokens_new(a: Lineage, d: Lineage, e: Lineage, l: StepsToLink, t: Seq<StepHandle>)
    requires
        d.inv(),
        may_link(d, l),
        d.schema() == a.schema(),
        link_means_same(a, d, l),
        e.linked(d, l, t),
    ensures
        all_handles_name_steps(a, e, l, t),
{
    reveal(all_handles_name_steps);
    assert forall|i: int| 0 <= i < t.len() implies #[trigger] handle_names_marked_step(
        a,
        e,
        l,
        t,
        i,
    ) by {
        lemma_token_new(a, d, e, l, t, i);
    }
}

/// The batched request that the next link makes.
proof fn lemma_batched_request_new(
    a: Lineage,
    d: Lineage,
    e: Lineage,
    l: StepsToLink,
    t: Seq<StepHandle>,
    lk: LinksV,
)
    requires
        d.inv() && e.inv(),
        may_link(d, l),
        links_of(d.schema(), lk),
        d.schema() == a.schema() && a.step_graph().steps.len() <= d.step_graph().steps.len(),
        link_means_same(a, d, l),
        e.linked(d, l, t),
    ensures
        batched_request_stands(a, e, l, t, lk),
{
    reveal(batched_request_stands);
    lemma_tokens_new(a, d, e, l, t);
    Lineage::lemma_shape(d.schema(), l);
    Lineage::lemma_end_made(d, e, l, t, lk);
    lemma_last_token(d, e, l, t);
    let j = new_steps(a.schema(), l) - 1;
    assert(step_input_taken(d, l, j) == step_input_taken(a, l, j));
}

/// Link `k` may be made on the session before it, which has the same graph, and says there what it
/// said before the record.
proof fn lemma_row_ready(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    k: int,
)
    requires
        made_to(ls, links, o, lk, k),
        0 <= k < links.len(),
    ensures
        may_link(ls[k], links[k]) && ls[k].schema() == ls[0].schema() && link_means_same(
            ls[0],
            ls[k],
            links[k],
        ),
{
    reveal(made_to);
    reveal(links_compatible);
}

/// One more link is made.
proof fn lemma_made_next(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    k: int,
)
    requires
        made_to(ls, links, o, lk, k),
        0 <= k < links.len(),
        links_of(ls[0].schema(), lk),
        ls[k + 1].inv(),
        ls[k + 1].linked(ls[k], links[k], o@[k]),
    ensures
        made_to(ls, links, o, lk, k + 1),
{
    lemma_row_ready(ls, links, o, lk, k);
    reveal(made_to);
    let (d, e, l, t) = (ls[k], ls[k + 1], links[k], o@[k]);
    Lineage::lemma_linked_grows(d, e, l, t);
    lemma_apart_next(d, e, links, t, k);
    assert forall|i: int| k < i < links.len() implies link_means_same(
        ls[0],
        e,
        #[trigger] links[i],
    ) by {
        assert(link_means_same(ls[0], d, links[i]));
        lemma_batched_request_waits(ls, links, o, k, i);
    }
    assert forall|i: int| 0 <= i < k + 1 implies batched_request_stands(
        ls[0],
        e,
        #[trigger] links[i],
        o@[i],
        lk,
    ) by {
        if i < k {
            assert(batched_request_stands(ls[0], d, links[i], o@[i], lk));
            lemma_batched_request_stays(ls, links, o, lk, k, i);
        } else {
            assert(link_means_same(ls[0], d, l));
            lemma_batched_request_new(ls[0], d, e, l, t, lk);
        }
    }
}

/// The last token of a link names its last step.
proof fn lemma_last_token(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
    requires
        new.linked(old, l, o),
    ensures
        o.len() > 0,
        new.fact(o.last()) matches Some(f) && f.req == old.taker(l) && f.step == Some(
            end_step(old, l),
        ),
{
    assert(new.fact(o[o.len() - 1]) == Some(old.fact_after(l, old.marked(l, o.len() - 1))));
}

/// The links after link `k` may still be made after it, and stay apart.
proof fn lemma_apart_next(
    d: Lineage,
    e: Lineage,
    links: Seq<StepsToLink>,
    t: Seq<StepHandle>,
    k: int,
)
    requires
        d.inv(),
        links_compatible(d, links, k),
        0 <= k < links.len(),
        e.linked(d, links[k], t),
    ensures
        links_compatible(e, links, k + 1),
{
    reveal(links_compatible);
    let l = links[k];
    assert forall|i: int| k < i < links.len() implies may_link(e, #[trigger] links[i])
        && e.completed_input_request(links[i]) == d.completed_input_request(links[i]) by {
        let l2 = links[i];
        assert(may_link(d, l) && may_link(d, l2));
        Lineage::lemma_takes_last_kept(d, e, l, t, l2);
        d.lemma_last_open(l2);
        if let Some(q) = d.completed_input_request(l2) {
            assert(d.completed_input_request(links[k]) != d.completed_input_request(links[i]));
            Lineage::lemma_last_kept(d, e, l, t, q);
        }
        Lineage::lemma_link_kept(d, e, l, t, l2);
    }
}

/// `made_to` of all links.
proof fn lemma_made_all(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    k: int,
)
    requires
        0 <= k <= links.len(),
        linked_each(ls, links, o),
        ls[links.len() as int].inv(),
        links_of(ls[0].schema(), lk),
        links_compatible(ls[0], links, 0),
    ensures
        made_to(ls, links, o, lk, k),
    decreases k,
{
    reveal(linked_each);
    if k == 0 {
        reveal(made_to);
        if links.len() > 0 {
            assert(ls[0].inv());
        }
    } else {
        lemma_made_all(ls, links, o, lk, k - 1);
        assert(ls[k - 1].inv() && ls[k - 1 + 1].linked(ls[k - 1], links[k - 1], o@[k - 1]));
        if k < links.len() {
            assert(ls[k].inv());
        }
        lemma_made_next(ls, links, o, lk, k - 1);
    }
}

/// **The batched requests of a record that was linked, each read from the session before the
/// record** (`batched_request_made`), with the steps that their tokens name
/// (`all_handles_name_steps`).
pub proof fn lemma_first_ends(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
)
    requires
        linked_in_turn(a, links, b, o),
        b.inv(),
        links_of(a.schema(), lk),
        links_compatible(a, links, 0),
    ensures
        o@.len() == links.len(),
        forall|i: int|
            0 <= i < links.len() ==> batched_request_made(a, b, #[trigger] links[i], o@[i], lk)
                && all_handles_name_steps(a, b, links[i], o@[i]),
        // A batched request that takes in no token of the input goes on from a request whose input
        // is in.
        forall|i: int|
            0 <= i < links.len() && !((#[trigger] links[i]).take is Input)
                ==> a.requests().reqs.contains_key(a.taker(links[i])) && a.requests().reqs[a.taker(
                links[i],
            )].last is Some,
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    lemma_made_all(ls, links, o, lk, links.len() as int);
    assert forall|i: int|
        0 <= i < links.len() && !((
        #[trigger] links[i]).take is Input) implies a.requests().reqs.contains_key(
        a.taker(links[i]),
    ) && a.requests().reqs[a.taker(links[i])].last is Some by {
        assert(ls[0].inv());
        lemma_batched_request_goes_on(a, links, i);
    }
    assert forall|i: int| 0 <= i < links.len() implies batched_request_made(
        a,
        b,
        #[trigger] links[i],
        o@[i],
        lk,
    ) && all_handles_name_steps(a, b, links[i], o@[i]) by {
        assert(batched_request_stands(a, b, links[i], o@[i], lk)) by {
            reveal(made_to);
        }
        reveal(batched_request_stands);
    }
}

/// A batched request that takes in no token of the input goes on from a request whose input is in.
proof fn lemma_batched_request_goes_on(a: Lineage, links: Seq<StepsToLink>, i: int)
    requires
        a.inv(),
        links_compatible(a, links, 0),
        0 <= i < links.len(),
        !(links[i].take is Input),
    ensures
        a.requests().reqs.contains_key(a.taker(links[i])) && a.requests().reqs[a.taker(
            links[i],
        )].last is Some,
{
    assert(may_link(a, links[i])) by {
        reveal(links_compatible);
    }
    a.lemma_after_ends(links[i]);
}

/// **A step that was there before a record and may be a first output step after it was one
/// before**, if its request had its last input step before the record.
pub proof fn lemma_first_before(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    q: ReqId,
    g: StepId,
)
    requires
        linked_in_turn(a, links, b, o),
        a.inv(),
        a.requests().reqs.contains_key(q) && a.requests().reqs[q].last is Some,
        g.0 < a.step_graph().steps.len(),
        first_out_ok(b.requests(), b.step_graph(), lk, q, b.requests().reqs[q].last->0, g),
    ensures
        first_out_ok(a.requests(), a.step_graph(), lk, q, a.requests().reqs[q].last->0, g),
{
    lemma_linked_in_turn(a, links, b, o);
    reveal(reqs_later);
    a.lemma_lines();
    assert(b.requests().steps[g.0 as int] == a.requests().steps[g.0 as int]);
    assert(b.step_graph().steps[g.0 as int] == a.step_graph().steps[g.0 as int]);
    assert(b.requests().reqs[q].last == a.requests().reqs[q].last);
    lemma_parent_prefix(a.step_graph(), b.step_graph(), g, lk.input_edge);
    lemma_parent_prefix(a.step_graph(), b.step_graph(), g, lk.across);
    lemma_parent_prefix(a.step_graph(), b.step_graph(), g, lk.within);
}

/// **A new step that may be a first output step, where that one takes in no input token, is the
/// last step of a batched request that said so.**
pub proof fn lemma_first_of_batched_request(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    g: StepId,
) -> (i: int)
    requires
        linked_in_turn(a, links, b, o),
        b.inv(),
        links_of(a.schema(), lk),
        links_compatible(a, links, 0),
        a.step_graph().steps.len() <= g.0 < b.step_graph().steps.len(),
        line(b.requests().steps, g).token is None,
    ensures
        0 <= i < links.len(),
        links[i].take is Parent,
        line(b.requests().steps, g).req == Some(a.taker(links[i])),
        a.may_end_at_first_output(links[i]) == (b.requests().reqs[a.taker(
            links[i],
        )].last matches Some(x) && first_out_ok(
            b.requests(),
            b.step_graph(),
            lk,
            a.taker(links[i]),
            x,
            g,
        )),
        b.fact(o@[i].last()) matches Some(f) && f.step == Some(g),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    let i = lemma_step_without_input_of(ls, links, o, lk, g);
    lemma_first_ends(a, links, b, o, lk);
    assert(batched_request_made(a, b, links[i], o@[i], lk));
    i
}

/// **A new step with a parent on the feed edge is one that the engine fed**: its line says so.
pub proof fn lemma_feed_is_fed(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    g: StepId,
)
    requires
        linked_in_turn(a, links, b, o),
        b.inv(),
        links_of(a.schema(), lk),
        links_compatible(a, links, 0),
        a.step_graph().steps.len() <= g.0 < b.step_graph().steps.len(),
        feed_parent(b.step_graph(), lk, g) is Some,
    ensures
        line(b.requests().steps, g).fed,
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    let n = links.len() as int;
    let i = super::ends::lemma_link_of(ls, n, g);
    lemma_link_at(ls, links, o, i);
    lemma_made_all(ls, links, o, lk, i);
    super::ahead::lemma_grows_through(ls, links, o, i + 1, n);
    lemma_feed_link(ls, links, o, lk, i, g);
}

/// If a new step of one link has a parent on the feed edge, the link is a fed one, so the step's
/// line says that the engine fed it.
proof fn lemma_feed_line(
    d: Lineage,
    e: Lineage,
    l: StepsToLink,
    t: Seq<StepHandle>,
    lk: LinksV,
    g: StepId,
)
    requires
        d.inv(),
        may_link(d, l),
        e.linked(d, l, t),
        schema_links(d.schema()) == step_graph_links(lk),
        d.step_graph().steps.len() <= g.0 < e.step_graph().steps.len(),
        feed_parent(e.step_graph(), lk, g) is Some,
    ensures
        line(e.requests().steps, g).fed,
{
    Lineage::lemma_linked_len(d, e, l, t);
    let j = g.0 - d.step_graph().steps.len();
    assert(g == StepId((d.step_graph().steps.len() + j) as nat));
    lemma_linked_step(d, e, l, t, j);
    lemma_linked_feed(d, e, l, t, lk, j);
}

/// The feed edge has the same name in the schema and in the links.
proof fn lemma_links_named(g: StepSchema, lk: LinksV)
    requires
        links_of(g, lk),
    ensures
        schema_links(g) == step_graph_links(lk),
{
    reveal(links_of);
}

/// A step `g` of the shorter history `x` that has a feed parent in the longer one `y` has one in
/// `x` too, and the same line in both. This speaks of the steps and their lines alone, so that the
/// solver sees no session here.
proof fn lemma_read_back(
    x: (StepGraph, Seq<StepLine>),
    y: (StepGraph, Seq<StepLine>),
    lk: LinksV,
    g: StepId,
)
    requires
        x.0.steps.is_prefix_of(y.0.steps) && x.1.is_prefix_of(y.1),
        g.0 < x.0.steps.len() && x.0.steps.len() == x.1.len(),
        feed_parent(y.0, lk, g) is Some,
    ensures
        feed_parent(x.0, lk, g) is Some && line(y.1, g) == line(x.1, g),
{
    lemma_parent_prefix(x.0, y.0, g, lk.feed->0.edge);
    assert(y.1[g.0 as int] == x.1[g.0 as int]);
}

/// The same, read in the session after all links: `g` is a step of link `i`.
proof fn lemma_feed_link(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    i: int,
    g: StepId,
)
    requires
        0 <= i < links.len() && links.len() < ls.len(),
        ls[i].inv() && ls[i + 1].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]),
        made_to(ls, links, o, lk, i),
        links_of(ls[0].schema(), lk),
        ls[i].step_graph().steps.len() <= g.0 < ls[i + 1].step_graph().steps.len(),
        ls[i + 1].step_graph().steps.is_prefix_of(ls[links.len() as int].step_graph().steps),
        ls[i + 1].requests().steps.is_prefix_of(ls[links.len() as int].requests().steps),
        feed_parent(ls[links.len() as int].step_graph(), lk, g) is Some,
    ensures
        line(ls[links.len() as int].requests().steps, g).fed,
{
    let (d, e, l, b) = (ls[i], ls[i + 1], links[i], ls[links.len() as int]);
    lemma_row_ready(ls, links, o, lk, i);
    lemma_links_named(d.schema(), lk);
    e.lemma_lines();
    lemma_read_back(
        (e.step_graph(), e.requests().steps),
        (b.step_graph(), b.requests().steps),
        lk,
        g,
    );
    lemma_feed_line(d, e, l, o@[i], lk, g);
}

/// Link `i`, with the session before it and the one after.
proof fn lemma_link_at(ls: Seq<Lineage>, links: Seq<StepsToLink>, o: Ragged<StepHandle>, i: int)
    requires
        linked_each(ls, links, o),
        ls[links.len() as int].inv(),
        0 <= i < links.len(),
    ensures
        ls[i].inv() && ls[i + 1].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]),
{
    super::ends::lemma_link_made(ls, links, o, i);
    if i + 1 < links.len() {
        super::ends::lemma_link_made(ls, links, o, i + 1);
    }
}

/// Which link a new step without a token is of, with the states between the links named.
proof fn lemma_step_without_input_of(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    g: StepId,
) -> (i: int)
    requires
        ls.len() == links.len() + 1,
        linked_each(ls, links, o),
        ls[links.len() as int].inv(),
        links_of(ls[0].schema(), lk),
        links_compatible(ls[0], links, 0),
        ls[0].step_graph().steps.len() <= g.0 < ls[links.len() as int].step_graph().steps.len(),
        line(ls[links.len() as int].requests().steps, g).token is None,
    ensures
        0 <= i < links.len(),
        links[i].take is Parent,
        line(ls[links.len() as int].requests().steps, g).req == Some(ls[0].taker(links[i])),
        ls[links.len() as int].fact(o@[i].last()) matches Some(f) && f.step == Some(g),
{
    let n = links.len() as int;
    let i = super::ends::lemma_link_of(ls, n, g);
    lemma_link_at(ls, links, o, i);
    lemma_made_all(ls, links, o, lk, i);
    super::ahead::lemma_grows_through(ls, links, o, i + 1, n);
    lemma_step_without_input(ls, links, o, lk, i, g);
    lemma_fact_through(ls, links, o, i + 1, n, o@[i].last());
    i
}

/// A new step without a token is the one step of its link, which takes in none.
proof fn lemma_step_without_input_link(
    d: Lineage,
    e: Lineage,
    l: StepsToLink,
    t: Seq<StepHandle>,
    g: StepId,
)
    requires
        d.inv(),
        may_link(d, l),
        e.linked(d, l, t),
        d.step_graph().steps.len() <= g.0 < e.step_graph().steps.len(),
        line(e.requests().steps, g).token is None,
    ensures
        l.take is Parent,
        g.0 < e.requests().steps.len(),
        line(e.requests().steps, g).req == Some(d.taker(l)),
        e.fact(t.last()) matches Some(f) && f.step == Some(g),
{
    Lineage::lemma_linked_len(d, e, l, t);
    let j = g.0 - d.step_graph().steps.len();
    assert(g == StepId((d.step_graph().steps.len() + j) as nat));
    lemma_linked_step(d, e, l, t, j);
    lemma_last_token(d, e, l, t);
}

/// A step without a token, of the lines after link `i` and not of those before, is the one step of
/// that link.
proof fn lemma_step_without_input(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    i: int,
    g: StepId,
)
    requires
        0 <= i < links.len() && links.len() < ls.len(),
        ls[i].inv() && ls[i + 1].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]),
        made_to(ls, links, o, lk, i),
        ls[i].step_graph().steps.len() <= g.0 < ls[i + 1].step_graph().steps.len(),
        ls[i + 1].requests().steps.is_prefix_of(ls[links.len() as int].requests().steps),
        line(ls[links.len() as int].requests().steps, g).token is None,
    ensures
        links[i].take is Parent,
        line(ls[links.len() as int].requests().steps, g).req == Some(ls[0].taker(links[i])),
        ls[i + 1].fact(o@[i].last()) matches Some(f) && f.step == Some(g),
{
    let (d, e, l) = (ls[i], ls[i + 1], links[i]);
    lemma_row_ready(ls, links, o, lk, i);
    e.lemma_lines();
    assert(e.requests().steps[g.0 as int] == ls[links.len() as int].requests().steps[g.0 as int]);
    lemma_step_without_input_link(d, e, l, o@[i], g);
}

} // verus!
