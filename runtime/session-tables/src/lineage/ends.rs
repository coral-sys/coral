//! The stages of the steps that a link adds, as a record's names need them: whether its last step
//! gives an output ([`Lineage::check_ends_in_output`]), and what an input link's steps are.
#[cfg(verus_keep_ghost)]
use super::linked_steps::{lemma_linked_feed, step_input_taken};
#[cfg(verus_keep_ghost)]
use super::requests::step_graph::*;
#[cfg(verus_keep_ghost)]
use super::*;
use super::{Lineage, StepsToLink, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{output_stage, token_stage, rule_stage};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::feed_parent;
use vstd::prelude::*;

pub(super) mod only_input_parent;

verus! {

impl Lineage {
    /// **The last step of link `l` gives an output**: it goes on from the whole input, or it takes
    /// in the last input token and the rule's first output step does that itself.
    // verus-lint: allow(no-new-open-spec): the record builder and the names proof read it off the link
    pub open spec fn ends_in_output(&self, l: StepsToLink) -> bool {
        l.take is Input ==> self.schema().rule.input_first && self.completed_input_request(
            l,
        ) is Some
    }

    /// `ends_in_output`, decided before the link is made.
    pub fn check_ends_in_output(&self, l: &StepsToLink) -> (r: bool)
        requires
            self.inv(),
        ensures
            r ==> self.ends_in_output(*l),
            self.live_ok(*l) && self.inputs_continue_request(*l) ==> r == self.ends_in_output(*l),
    {
        match &l.take {
            LinkInputs::Input { root, lo: _, hi } => {
                let Some(token_ids) = self.input_token_ids(root) else {
                    return false;
                };
                // The length is read before the product. A product that does not fit is no length
                // of an input, so the link does not take in all of the input.
                let len = token_ids.len();
                match (*hi as usize).checked_mul(self.schema.input_form.width) {
                    Some(n) => self.schema.rule.input_first && n == len,
                    None => false,
                }
            },
            _ => true,
        }
    }

    /// **Which of the new steps of link `l` give an output**: the first of them, counted from the
    /// link's first step, and how many. In a link that takes in input tokens it is the step that
    /// takes in the end of the input. A link that goes on from an output gives one at each of its
    /// steps. **In a later run of a text no output is read that the client has already**: none at
    /// the end of the input, and none at the delivered tokens, except where the last of them goes
    /// in.
    // verus-lint: allow(no-new-open-spec): the record builder and the names proof read it off the link, as `ends_in_output`
    pub open spec fn output_steps_of(&self, l: StepsToLink) -> (nat, nat) {
        let n = new_steps(self.schema(), l);
        if !self.ends_in_output(l) || self.owes_delivered_tokens_after(l, n - 1) {
            (0, 0)
        } else if l.take is Input || l.take is Delivered {
            ((n - 1) as nat, 1)
        } else {
            (0, n)
        }
    }

    /// `output_steps_of`, decided before the link is made.
    pub fn outputs(&self, l: &StepsToLink) -> (r: (usize, usize))
        requires
            self.inv(),
            shape_ok(self.schema(), *l),
        ensures
            self.live_ok(*l) && self.inputs_continue_request(*l) ==> r.0 == self.output_steps_of(
                *l,
            ).0 && r.1 == self.output_steps_of(*l).1,
    {
        if !self.check_ends_in_output(l) {
            return (0, 0);
        }
        let n = self.count(l);
        match &l.take {
            LinkInputs::Input { root, .. } => if self.owes(root) {
                (0, 0)
            } else {
                (n - 1, 1)
            },
            LinkInputs::Delivered { root, hi, .. } => if self.delivered_ends_at(root, *hi) {
                (n - 1, 1)
            } else {
                (0, 0)
            },
            _ => (0, n),
        }
    }

    /// In a link with one new step, or one that takes in input or delivered tokens, the only step
    /// that can give an output is the last.
    pub proof fn lemma_one_output(&self, l: StepsToLink)
        requires
            shape_ok(self.schema(), l),
            l.take is Input || l.take is Delivered || new_steps(self.schema(), l) == 1,
        ensures
            self.output_steps_of(l) == if self.ends_in_output(l)
                && !self.owes_delivered_tokens_after(l, new_steps(self.schema(), l) - 1) {
                ((new_steps(self.schema(), l) - 1) as nat, 1nat)
            } else {
                (0nat, 0nat)
            },
            // Only a link that takes in the prompt or delivered tokens may leave delivered tokens
            // owed.
            !(l.take is Input) && !(l.take is Delivered) ==> !self.owes_delivered_tokens_after(
                l,
                new_steps(self.schema(), l) - 1,
            ),
    {
    }

    /// A link that goes on from an output gives one at each of its steps: the run owes no delivered
    /// token by then.
    pub proof fn lemma_word_gives(&self, l: StepsToLink)
        requires
            l.take is Fed || l.take is Parent,
        ensures
            self.output_steps_of(l) == (0nat, new_steps(self.schema(), l)),
    {
    }

    /// **Each step that `output_steps_of` names is an output step**, and a new step of the link.
    pub proof fn lemma_output_steps(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            shape_ok(old.schema(), l),
            new.linked(old, l, o),
            links_of(old.schema(), lk),
        ensures
            ({
                let ((i, c), n0) = (old.output_steps_of(l), old.step_graph().steps.len());
                &&& i + c <= new_steps(old.schema(), l) && new.step_graph().steps.len() == n0
                    + new_steps(old.schema(), l)
                &&& forall|j: int|
                    i <= j < i + c ==> output_stage(
                        lk,
                        (#[trigger] new.step_graph().steps[n0 + j]).stage,
                    )
            }),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        let ((i, c), n0) = (old.output_steps_of(l), old.step_graph().steps.len());
        old.lemma_step_graph_after_at(l, 0);
        assert forall|j: int| i <= j < i + c implies output_stage(
            lk,
            (#[trigger] new.step_graph().steps[n0 + j]).stage,
        ) by {
            old.lemma_step_graph_after_at(l, j);
        }
    }

    /// **A link that `ends_in_output` leaves an output step as its last**: the one that its last
    /// token names.
    pub proof fn lemma_output_end(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            shape_ok(old.schema(), l),
            new.linked(old, l, o),
            links_of(old.schema(), lk),
            old.ends_in_output(l),
        ensures
            o.len() > 0,
            new.fact(o.last()) matches Some(f) && f.step matches Some(s) && s.0
                == old.step_graph().steps.len() + new_steps(old.schema(), l) - 1 && s.0
                < new.step_graph().steps.len() && output_stage(
                lk,
                new.step_graph().steps[s.0 as int].stage,
            ),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        let j = new_steps(old.schema(), l) - 1;
        old.lemma_step_graph_after_at(l, j);
        assert(new.fact(o[o.len() - 1]) == Some(old.fact_after(l, old.marked(l, o.len() - 1))));
    }

    /// Every step of an input link takes in a row.
    pub proof fn lemma_input_steps(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        lk: LinksV,
    )
        requires
            new.linked(old, l, o),
            links_of(old.schema(), lk),
            l.take is Input,
        ensures
            new.step_graph().steps.len() == old.step_graph().steps.len() + new_steps(
                old.schema(),
                l,
            ),
            forall|j: int|
                0 <= j < new_steps(old.schema(), l) ==> token_stage(
                    lk,
                    (#[trigger] new.step_graph().steps[old.step_graph().steps.len() + j]).stage,
                ),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        assert forall|j: int| 0 <= j < new_steps(old.schema(), l) implies token_stage(
            lk,
            (#[trigger] new.step_graph().steps[old.step_graph().steps.len() + j]).stage,
        ) by {
            old.lemma_step_graph_after_at(l, j);
        }
    }

    /// If a link without tokens goes on from a step on the edge between records, that step is an
    /// output step, provided that the request's last input step `u` is of the input stage.
    pub proof fn lemma_output_before(&self, l: StepsToLink, lk: LinksV, u: StepHandle)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            links_of(self.schema(), lk),
            l.take is Parent,
            self.fact(u) matches Some(f) && f.token_ids is Some && f.fed is None && f.input_done
                && (f.step matches Some(p) && self.step_graph().steps[p.0 as int].stage
                == lk.input_stage),
        ensures
            self.fact_of(l.parent(self.schema().rule.across as int)).step matches Some(s) ==> s.0
                < self.step_graph().steps.len() && output_stage(
                lk,
                self.step_graph().steps[s.0 as int].stage,
            ),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        let g = self.schema();
        Lineage::lemma_shape(g, l);
        let t = l.parent(g.rule.across as int);
        if self.fact_of(t).step is Some {
            assert(self.fact(t) is Some);
            self.lemma_step_in_run(t);
            if g.rule.input_first {
                // The last input step is the first output step, so the input stage is an output
                // stage, and every step is of one.
                self.lemma_input_last(u);
                self.lemma_last_first(self.fact(u)->0.req);
                self.lemma_step_of_rule(t, lk);
            } else {
                assert(self.goes_on_ok(l));
            }
        }
    }

    /// A live step is of one of the rule's stages: the load step, which is of no request, is never
    /// one.
    pub proof fn lemma_step_of_rule(&self, t: StepHandle, lk: LinksV)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            (self.fact(t)->0.step->Some_0).0 < self.step_graph().steps.len(),
            rule_stage(lk, self.step_graph().steps[(self.fact(t)->0.step->Some_0).0 as int].stage),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        self.lemma_step_in_run(t);
        let s = self.fact(t)->0.step->Some_0;
        // Its line names its request, so it is not of the load stage (`step_ok`).
        self.lemma_line_of(t);
        self.lemma_kept();
        self.lemma_given();
        assert(line_like(
            line(self.requests().steps, s),
            line(self.known_requests().steps, s),
            self.learned().contains(s),
        ));
        assert(self.seen().steps[s.0 as int].stage == self.step_graph().steps[s.0 as int].stage);
        assert(step_ok(self.seen(), schema_links(self.schema), self.known_requests@, s)) by {
            reveal(steps_ok);
        }
        reveal(step_ok);
        self.lemma_asked_stage(lk, s);
        self.lemma_steps_follow(lk);
        reveal(steps_follow);
        assert(self.step_graph().steps[s.0 as int].stage == lk.load_stage || rule_stage(
            lk,
            self.step_graph().steps[s.0 as int].stage,
        ));
    }

    /// **A client's step at an output stage is its request's last input step**, under a rule whose
    /// output stages are not its input stage.
    pub proof fn lemma_client_output(&self, lk: LinksV, s: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
            s.0 < self.step_graph().steps.len(),
            output_stage(lk, self.step_graph().steps[s.0 as int].stage),
            line(self.requests().steps, s).is_client(),
        ensures
            lk.input_first && self.requests().reqs[line(self.requests().steps, s).req->0].last
                == Some(s),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        self.lemma_kept();
        self.lemma_known_lines();
        self.lemma_given();
        assert(line_like(
            line(self.requests().steps, s),
            line(self.known_requests().steps, s),
            self.learned().contains(s),
        ));
        assert(self.seen().steps[s.0 as int].stage == self.step_graph().steps[s.0 as int].stage);
        assert(step_ok(self.seen(), schema_links(self.schema), self.known_requests@, s)) by {
            reveal(steps_ok);
        }
        reveal(step_ok);
    }
}

/// In a chain that lists the steps before `s`, each step but the first has the one before it as
/// parent.
pub proof fn lemma_chained(d: StepGraph, s: StepId, e: EdgeId, c: Seq<StepId>)
    requires
        is_chain_to(d, s, e, c),
    ensures
        forall|k: int| 0 < k < c.len() ==> parent(d, #[trigger] c[k], e) == Some(c[k - 1]),
{
    assert forall|k: int| 0 < k < c.len() implies parent(d, #[trigger] c[k], e) == Some(
        c[k - 1],
    ) by {
        lemma_chain_parent_at(d, s, e, c, k);
    }
}

/// `ls` are the states between the links `links`, made one after another.
// verus-lint: allow(no-new-open-spec): the links of one record, which the lemmas here and their callers give link by link
#[verifier::opaque]
pub open spec fn linked_each(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
) -> bool {
    forall|i: int|
        0 <= i < links.len() ==> (#[trigger] ls[i]).inv() && ls[i + 1].linked(
            ls[i],
            links[i],
            o@[i],
        )
}

/// Link `i` was made: `ls[i]` is the session before it and `ls[i + 1]` the one right after it. Only
/// the lemmas that speak of one link open it.
#[verifier::opaque]
spec fn linked_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
) -> bool {
    ls[i].inv() && ls[i + 1].linked(ls[i], links[i], o@[i])
}

/// One link of [`linked_each`]: a proof that steps from link to link opens no more.
pub(super) proof fn lemma_link_made(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_each(ls, links, o),
        0 <= i < links.len(),
    ensures
        ls[i].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]),
{
    reveal(linked_each);
}

/// [`linked_each`], with each link closed: the proofs over all links read it.
spec fn links_made(ls: Seq<Lineage>, links: Seq<StepsToLink>, o: Ragged<StepHandle>) -> bool {
    forall|i: int| 0 <= i < links.len() ==> #[trigger] linked_at(ls, links, o, i)
}

/// [`linked_each`] gives [`links_made`].
proof fn lemma_links_made(ls: Seq<Lineage>, links: Seq<StepsToLink>, o: Ragged<StepHandle>)
    requires
        linked_each(ls, links, o),
    ensures
        links_made(ls, links, o),
{
    reveal(linked_each);
    reveal(linked_at);
    assert forall|i: int| 0 <= i < links.len() implies #[trigger] linked_at(ls, links, o, i) by {
        assert(ls[i].inv());
    }
}

/// The states between the links that made `b` of `a`.
proof fn lemma_states(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
) -> (ls: Seq<Lineage>)
    requires
        linked_in_turn(a, links, b, o),
    ensures
        ls.len() == links.len() + 1,
        ls[0] == a && ls[links.len() as int] == b,
        links_made(ls, links, o),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    reveal(linked_at);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert forall|i: int| 0 <= i < links.len() implies #[trigger] linked_at(ls, links, o, i) by {
        assert(ls[i].inv());
    }
    ls
}

/// Link `m` keeps the facts of a live step.
proof fn lemma_fact_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    m: int,
    t: StepHandle,
)
    requires
        linked_at(ls, links, o, m),
        ls[m].fact(t) is Some,
    ensures
        ls[m + 1].fact(t) == ls[m].fact(t),
{
    reveal(linked_at);
    Lineage::lemma_fact_kept(ls[m], ls[m + 1], links[m], o@[m], t);
}

/// Link `m` keeps an old step `s` and its line.
proof fn lemma_step_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    m: int,
    s: StepId,
)
    requires
        linked_at(ls, links, o, m),
        s.0 < ls[m].step_graph().steps.len(),
    ensures
        s.0 < ls[m + 1].step_graph().steps.len() && s.0 < ls[m + 1].requests().steps.len(),
        ls[m + 1].step_graph().steps[s.0 as int] == ls[m].step_graph().steps[s.0 as int],
        line(ls[m + 1].requests().steps, s) == line(ls[m].requests().steps, s),
{
    reveal(linked_at);
    let (old, new, l) = (ls[m], ls[m + 1], links[m]);
    lemma_record_len(old.slots@, old.known_requests@, old.step_graph@, old.schema());
    lemma_push_all_lines(
        old.known_requests@,
        old.step_graph_after(l),
        input_edge(old.schema())->Some_0,
        old.news(l),
    );
    old.lemma_given();
    lemma_linked_given(old, new, l, o@[m]);
}

/// Link `m` keeps the graph.
proof fn lemma_schema_at(ls: Seq<Lineage>, links: Seq<StepsToLink>, o: Ragged<StepHandle>, m: int)
    requires
        linked_at(ls, links, o, m),
    ensures
        ls[m + 1].schema() == ls[m].schema(),
{
    reveal(linked_at);
}

/// A step that is live after `i` links keeps its facts to the `k`-th; the schema stays, and the
/// step graph only grows.
pub proof fn lemma_fact_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
    t: StepHandle,
)
    requires
        linked_each(ls, links, o),
        0 <= i <= k <= links.len(),
        ls[i].fact(t) is Some,
    ensures
        ls[k].fact(t) == ls[i].fact(t),
        ls[i].step_graph().steps.is_prefix_of(ls[k].step_graph().steps),
{
    lemma_links_made(ls, links, o);
    lemma_fact_stays(ls, links, o, i, k, t);
    lemma_step_graph_through(ls, links, o, i, k);
}

/// The links after the `i`-th keep the facts of a live step.
proof fn lemma_fact_stays(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
    t: StepHandle,
)
    requires
        links_made(ls, links, o),
        0 <= i <= k <= links.len(),
        ls[i].fact(t) is Some,
    ensures
        ls[k].fact(t) == ls[i].fact(t),
    decreases k - i,
{
    if i < k {
        lemma_fact_stays(ls, links, o, i, k - 1, t);
        assert(linked_at(ls, links, o, k - 1));
        lemma_fact_at(ls, links, o, k - 1, t);
    }
}

/// Link `m` only appends to the step graph.
proof fn lemma_step_graph_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    m: int,
)
    requires
        linked_at(ls, links, o, m),
    ensures
        ls[m].step_graph().steps.is_prefix_of(ls[m + 1].step_graph().steps),
{
    reveal(linked_at);
    Lineage::lemma_linked_grows(ls[m], ls[m + 1], links[m], o@[m]);
}

/// The links after the `i`-th only append to the step graph.
proof fn lemma_step_graph_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
)
    requires
        links_made(ls, links, o),
        0 <= i <= k <= links.len(),
    ensures
        ls[i].step_graph().steps.is_prefix_of(ls[k].step_graph().steps),
    decreases k - i,
{
    if i < k {
        lemma_step_graph_through(ls, links, o, i, k - 1);
        assert(linked_at(ls, links, o, k - 1));
        lemma_step_graph_at(ls, links, o, k - 1);
        lemma_prefix_trans(
            ls[i].step_graph().steps,
            ls[k - 1].step_graph().steps,
            ls[k].step_graph().steps,
        );
    }
}

/// The links after the `i`-th keep step `s` and its line.
proof fn lemma_step_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
    s: StepId,
)
    requires
        links_made(ls, links, o),
        0 <= i <= k <= links.len(),
        s.0 < ls[i].step_graph().steps.len() && s.0 < ls[i].requests().steps.len(),
    ensures
        s.0 < ls[k].step_graph().steps.len() && s.0 < ls[k].requests().steps.len(),
        ls[k].step_graph().steps[s.0 as int] == ls[i].step_graph().steps[s.0 as int],
        line(ls[k].requests().steps, s) == line(ls[i].requests().steps, s),
    decreases k - i,
{
    if i < k {
        lemma_step_through(ls, links, o, i, k - 1, s);
        assert(linked_at(ls, links, o, k - 1));
        lemma_step_at(ls, links, o, k - 1, s);
    }
}

/// The links leave the graph as it is.
proof fn lemma_schema_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        links_made(ls, links, o),
        0 <= i <= links.len(),
    ensures
        ls[i].schema() == ls[0].schema(),
    decreases i,
{
    if i > 0 {
        lemma_schema_through(ls, links, o, i - 1);
        assert(linked_at(ls, links, o, i - 1));
        lemma_schema_at(ls, links, o, i - 1);
    }
}

/// A link's steps are live after the links before it, with the facts that they had.
proof fn lemma_live_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    l: StepsToLink,
)
    requires
        links_made(ls, links, o),
        0 <= i <= links.len(),
        ls[0].live_ok(l),
    ensures
        ls[i].live_ok(l),
        forall|k: int|
            0 <= k < l.parents@.len() ==> ls[i].fact_of(#[trigger] l.parent(k)) == ls[0].fact_of(
                l.parent(k),
            ),
        l.take matches LinkInputs::Input { root, lo, hi } ==> ls[i].fact_of(*root) == ls[0].fact_of(
            *root,
        ),
        l.take matches LinkInputs::Delivered { root, lo, hi } ==> ls[i].fact_of(*root)
            == ls[0].fact_of(*root),
{
    assert forall|k: int| 0 <= k < l.parents@.len() implies ls[i].fact(#[trigger] l.parent(k))
        == ls[0].fact(l.parent(k)) && ls[0].fact(l.parent(k)) is Some by {
        lemma_fact_stays(ls, links, o, 0, i, l.parent(k));
    }
    if let LinkInputs::Input { root, lo, hi } = l.take {
        lemma_fact_stays(ls, links, o, 0, i, *root);
    }
    if let LinkInputs::Delivered { root, lo, hi } = l.take {
        lemma_fact_stays(ls, links, o, 0, i, *root);
    }
}

/// **A link that may be made at first may be made after any of the links before it**, and in the
/// same schema.
pub proof fn lemma_live_later(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    l: StepsToLink,
)
    requires
        linked_each(ls, links, o),
        0 <= i <= links.len(),
        ls[0].live_ok(l),
    ensures
        ls[i].live_ok(l) && ls[i].schema() == ls[0].schema(),
{
    lemma_links_made(ls, links, o);
    lemma_live_through(ls, links, o, i, l);
    lemma_schema_through(ls, links, o, i);
}

/// **Each step of a link that `output_steps_of` names before the record's links are made is an
/// output step** in the session with all the links made. The link's last step is `o@[i].last()`,
/// and the others are numbered back from it.
pub proof fn lemma_row_outputs(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    i: int,
)
    requires
        linked_in_turn(a, links, b, o),
        links_of(a.schema(), lk),
        0 <= i < links.len(),
        shape_ok(a.schema(), links[i]),
        a.live_ok(links[i]),
    ensures
        o@[i].len() > 0,
        b.fact(o@[i].last()) matches Some(f) && f.step matches Some(s) && ({
            let ((x, c), n) = (a.output_steps_of(links[i]), new_steps(a.schema(), links[i]));
            &&& x + c <= n && n - 1 <= s.0 < b.step_graph().steps.len()
            &&& forall|j: int|
                x <= j < x + c ==> output_stage(
                    lk,
                    (#[trigger] b.step_graph().steps[s.0 - (n - 1) + j]).stage,
                )
        }),
{
    let ls = lemma_states(a, links, b, o);
    let n = links.len() as int;
    let l = links[i];
    lemma_schema_through(ls, links, o, i);
    lemma_live_through(ls, links, o, i, l);
    assert(linked_at(ls, links, o, i));
    lemma_outputs_at(ls, links, o, lk, i);
    let t = o@[i].last();
    lemma_fact_stays(ls, links, o, i + 1, n, t);
    lemma_step_graph_through(ls, links, o, i + 1, n);
    let ((x, c), k, s) = (
        a.output_steps_of(l),
        new_steps(a.schema(), l),
        ls[i + 1].fact(t)->0.step->0,
    );
    assert(ls[i].output_steps_of(l) == a.output_steps_of(l));
    assert forall|j: int| x <= j < x + c implies output_stage(
        lk,
        (#[trigger] b.step_graph().steps[s.0 - (k - 1) + j]).stage,
    ) by {
        assert(ls[i + 1].step_graph().steps[s.0 - (k - 1) + j] == b.step_graph().steps[s.0 - (k - 1)
            + j]);
    }
}

/// The links before link `i` change no stage that link `l` will give.
proof fn lemma_stages_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    l: StepsToLink,
)
    requires
        links_made(ls, links, o),
        0 <= i <= links.len(),
        shape_ok(ls[0].schema(), l) && ls[0].live_ok(l),
    ensures
        forall|j: int| #[trigger] ls[i].stage_after(l, j) == ls[0].stage_after(l, j),
    decreases i,
{
    if i > 0 {
        lemma_stages_through(ls, links, o, i - 1, l);
        lemma_schema_through(ls, links, o, i - 1);
        lemma_live_through(ls, links, o, i - 1, l);
        assert(linked_at(ls, links, o, i - 1));
        reveal(linked_at);
        Lineage::lemma_stage_kept(ls[i - 1], ls[i], links[i - 1], o@[i - 1], l);
    }
}

/// **Each new step has the stage that its link says before the record's links are made**
/// (`stage_after`), in the session with all the links made. The link's last step is
/// `o@[i].last()`, and the others are numbered back from it.
pub proof fn lemma_row_stages(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_in_turn(a, links, b, o),
        0 <= i < links.len(),
        shape_ok(a.schema(), links[i]),
        a.live_ok(links[i]),
    ensures
        o@[i].len() > 0,
        b.fact(o@[i].last()) matches Some(f) && f.step matches Some(s) && ({
            let n = new_steps(a.schema(), links[i]);
            &&& n - 1 <= s.0 < b.step_graph().steps.len()
            &&& forall|j: int|
                0 <= j < n ==> (#[trigger] b.step_graph().steps[s.0 - (n - 1) + j]).stage
                    == a.stage_after(links[i], j)
        }),
{
    let ls = lemma_states(a, links, b, o);
    let n = links.len() as int;
    let l = links[i];
    lemma_schema_through(ls, links, o, i);
    lemma_live_through(ls, links, o, i, l);
    lemma_stages_through(ls, links, o, i, l);
    assert(linked_at(ls, links, o, i));
    lemma_stages_at(ls, links, o, i);
    let t = o@[i].last();
    lemma_fact_stays(ls, links, o, i + 1, n, t);
    lemma_step_graph_through(ls, links, o, i + 1, n);
    let (k, s) = (new_steps(a.schema(), l), ls[i + 1].fact(t)->0.step->0);
    assert forall|j: int| 0 <= j < k implies (#[trigger] b.step_graph().steps[s.0 - (k - 1)
        + j]).stage == a.stage_after(l, j) by {
        assert(ls[i + 1].step_graph().steps[s.0 - (k - 1) + j] == b.step_graph().steps[s.0 - (k - 1)
            + j]);
    }
}

/// The stages of the steps of link `i`, right after it.
proof fn lemma_stages_at(ls: Seq<Lineage>, links: Seq<StepsToLink>, o: Ragged<StepHandle>, i: int)
    requires
        linked_at(ls, links, o, i),
        shape_ok(ls[i].schema(), links[i]),
    ensures
        o@[i].len() > 0,
        ls[i + 1].fact(o@[i].last()) matches Some(f) && f.step matches Some(s) && ({
            let n = new_steps(ls[i].schema(), links[i]);
            &&& s.0 == ls[i].step_graph().steps.len() + n - 1 && s.0 < ls[i
                + 1].step_graph().steps.len()
            &&& forall|j: int|
                0 <= j < n ==> (#[trigger] ls[i + 1].step_graph().steps[s.0 - (n - 1) + j]).stage
                    == ls[i].stage_after(links[i], j)
        }),
{
    reveal(linked_at);
    let (old, new, l) = (ls[i], ls[i + 1], links[i]);
    Lineage::lemma_shape(old.schema(), l);
    Lineage::lemma_linked_grows(old, new, l, o@[i]);
    assert(new.fact(o@[i][o@[i].len() - 1]) == Some(
        old.fact_after(l, old.marked(l, o@[i].len() - 1)),
    ));
    let (k, n0) = (new_steps(old.schema(), l), old.step_graph().steps.len());
    assert forall|j: int| 0 <= j < k implies (#[trigger] new.step_graph().steps[n0 + j]).stage
        == old.stage_after(l, j) by {}
}

/// The output steps of link `i`, right after it.
proof fn lemma_outputs_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    i: int,
)
    requires
        linked_at(ls, links, o, i),
        links_of(ls[i].schema(), lk),
        shape_ok(ls[i].schema(), links[i]),
    ensures
        o@[i].len() > 0,
        ls[i + 1].fact(o@[i].last()) matches Some(f) && f.step matches Some(s) && ({
            let ((x, c), n) = (
                ls[i].output_steps_of(links[i]),
                new_steps(ls[i].schema(), links[i]),
            );
            &&& x + c <= n && s.0 == ls[i].step_graph().steps.len() + n - 1 && s.0 < ls[i
                + 1].step_graph().steps.len()
            &&& forall|j: int|
                x <= j < x + c ==> output_stage(
                    lk,
                    (#[trigger] ls[i + 1].step_graph().steps[s.0 - (n - 1) + j]).stage,
                )
        }),
{
    reveal(linked_at);
    let (old, new, l) = (ls[i], ls[i + 1], links[i]);
    Lineage::lemma_shape(old.schema(), l);
    Lineage::lemma_output_steps(old, new, l, o@[i], lk);
    assert(new.fact(o@[i][o@[i].len() - 1]) == Some(
        old.fact_after(l, old.marked(l, o@[i].len() - 1)),
    ));
    let ((x, c), n0) = (old.output_steps_of(l), old.step_graph().steps.len());
    assert forall|j: int| x <= j < x + c implies output_stage(
        lk,
        (#[trigger] new.step_graph().steps[n0 + j]).stage,
    ) by {}
}

/// Step `s`, which is in the step graph of `ls[n]` but not in that of `ls[0]`, was added by one
/// link `i`: it is not in the step graph before that link, and is after it.
pub(super) proof fn lemma_link_of(ls: Seq<Lineage>, n: int, s: StepId) -> (i: int)
    requires
        0 <= n < ls.len(),
        ls[0].step_graph().steps.len() <= s.0 < ls[n].step_graph().steps.len(),
    ensures
        0 <= i < n,
        ls[i].step_graph().steps.len() <= s.0 < ls[i + 1].step_graph().steps.len(),
    decreases n,
{
    if s.0 < ls[n - 1].step_graph().steps.len() {
        lemma_link_of(ls, n - 1, s)
    } else {
        n - 1
    }
}

/// A step `s` that link `i` added, right after that link: its line says that the engine fed it only
/// when the link feeds input tokens, and then it names the link's request and holds the input token
/// that the link feeds there. It asks nothing of the link's tokens.
proof fn lemma_fed_line(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    s: StepId,
)
    requires
        linked_at(ls, links, o, i),
        ls[i].step_graph().steps.len() <= s.0 < ls[i + 1].step_graph().steps.len(),
    ensures
        s.0 < ls[i + 1].requests().steps.len(),
        s.0 - ls[i].step_graph().steps.len() < new_steps(ls[i].schema(), links[i]),
        ({
            let ln = line(ls[i + 1].requests().steps, s);
            ln.fed ==> feeds_input_tokens(links[i]) && ln.req == Some(ls[i].taker(links[i]))
                && ln.token == step_input_taken(
                ls[i],
                links[i],
                s.0 - ls[i].step_graph().steps.len(),
            )
        }),
{
    reveal(linked_at);
    let (old, l) = (ls[i], links[i]);
    let j = s.0 - old.step_graph().steps.len();
    Lineage::lemma_linked_len(old, ls[i + 1], l, o@[i]);
    lemma_record_len(old.slots@, old.known_requests@, old.step_graph@, old.schema());
    lemma_push_all_lines(
        old.known_requests@,
        old.step_graph_after(l),
        input_edge(old.schema())->Some_0,
        old.news(l),
    );
    assert(old.news(l)[j] == old.new_line(l, j));
    assert(ls[i + 1].known_requests().steps[old.known_requests@.steps.len() + j] == line(
        ls[i + 1].known_requests().steps,
        s,
    ));
    lemma_linked_given(old, ls[i + 1], l, o@[i]);
}

/// **The first new step of link `l` has, on edge `k` of the graph, the parent that the link names
/// there.** The input edge and the edge between records are edges of the graph.
pub proof fn lemma_first_parent(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    k: int,
)
    requires
        old.inv(),
        old.live_ok(l),
        shape_ok(old.schema(), l),
        new.linked(old, l, o),
    ensures
        old.schema().input < old.schema().edges@.len() && old.schema().rule.across
            < old.schema().edges@.len(),
        0 <= k < old.schema().edges@.len() ==> parent(
            new.step_graph(),
            StepId(old.step_graph().steps.len()),
            edge(old.schema(), k),
        ) == old.fact_of(l.parent(k)).step,
{
    Lineage::lemma_shape(old.schema(), l);
    if 0 <= k < old.schema().edges@.len() {
        old.lemma_new_parent_at(l, 0, k);
    }
}

/// New step `j` of a link has the link's parent on an edge along which the new steps do not follow
/// one another.
pub proof fn lemma_new_step_parent(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    j: int,
    k: int,
)
    requires
        old.inv(),
        old.live_ok(l),
        shape_ok(old.schema(), l),
        new.linked(old, l, o),
        0 <= j < new_steps(old.schema(), l) && 0 <= k < old.schema().edges@.len(),
        j > 0 ==> !old.schema().edges@[k].chains,
    ensures
        parent(
            new.step_graph(),
            StepId((old.step_graph().steps.len() + j) as nat),
            edge(old.schema(), k),
        ) == old.fact_of(l.parent(k)).step,
{
    Lineage::lemma_shape(old.schema(), l);
    old.lemma_new_parent_at(l, j, k);
}

/// The first step that link `i` added has, on the input edge, the parent that the link names there.
proof fn lemma_input_parent_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_at(ls, links, o, i),
        ls[i].live_ok(links[i]),
        shape_ok(ls[i].schema(), links[i]),
    ensures
        ({
            let g = ls[i].schema();
            parent(
                ls[i + 1].step_graph(),
                StepId(ls[i].step_graph().steps.len()),
                edge(g, g.input as int),
            ) == ls[i].fact_of(links[i].parent(g.input as int)).step
        }),
{
    reveal(linked_at);
    lemma_first_parent(ls[i], ls[i + 1], links[i], o@[i], ls[i].schema().input as int);
}

/// A fed link names a step on the chain edge only when that edge is the input edge: on every other
/// edge but the feed edge, which is not the chain edge, it has the root.
proof fn lemma_chain_on_input(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    l: StepsToLink,
)
    requires
        linked_at(ls, links, o, 0),
        shape_ok(ls[0].schema(), l),
        ls[0].parents_ok(l),
        l.take is Fed,
    ensures
        ls[0].schema().input < l.parents@.len(),
        ls[0].fact_of(l.parent(ls[0].schema().chain as int)).step is Some ==> ls[0].schema().chain
            == ls[0].schema().input,
{
    reveal(linked_at);
    let a = ls[0];
    let k = a.schema().chain as int;
    a.lemma_schema();
    Lineage::lemma_shape(a.schema(), l);
    if k != a.schema().input {
        assert(!a.schema().feeds_on(k));
        assert(a.other_parent_ok(l, l.parent(k), k));
    }
}

/// A fed link that session `a` accepts, session `b` accepts too, when both have one graph and one
/// set of facts of the steps that the link names.
proof fn lemma_fed_kept(a: Lineage, b: Lineage, l: StepsToLink)
    requires
        l.take is Fed,
        a.inputs_continue_request(l),
        a.parents_ok(l),
        a.schema() == b.schema(),
        forall|k: int|
            0 <= k < l.parents@.len() ==> b.fact_of(#[trigger] l.parent(k)) == a.fact_of(
                l.parent(k),
            ),
        a.schema().input < l.parents@.len(),
    ensures
        b.inputs_continue_request(l),
        b.parents_ok(l),
        b.taker(l) == a.taker(l),
{
    let ip = a.input_parent_index(l);
    assert(b.fact_of(l.parent(ip)) == a.fact_of(l.parent(ip)));
    assert(b.after_input(l)) by {
        assert(b.fact_of(l.parent(0)) == a.fact_of(l.parent(0)));
        let k = choose|k: int|
            0 <= k < l.parents@.len() && a.fact_of(#[trigger] l.parent(k)).input_done;
        assert(b.fact_of(l.parent(k)).input_done);
    }
    assert forall|k: int| 0 <= k < l.parents@.len() && k != ip implies b.other_parent_ok(
        l,
        #[trigger] l.parent(k),
        k,
    ) by {
        assert(a.other_parent_ok(l, l.parent(k), k));
    }
}

/// The one step of a fed link `i` has, right after it, a parent on the feed edge only when the
/// link's token is on the GPU: the step that the token names.
proof fn lemma_feed_parent_at(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    lk: LinksV,
    i: int,
)
    requires
        linked_at(ls, links, o, i),
        ls[i].live_ok(links[i]),
        shape_ok(ls[i].schema(), links[i]),
        ls[i].inputs_continue_request(links[i]),
        ls[i].parents_ok(links[i]),
        links[i].take is Fed,
        schema_links(ls[i].schema()) == step_graph_links(lk),
    ensures
        feed_parent(ls[i + 1].step_graph(), lk, StepId(ls[i].step_graph().steps.len()))
            == match links[i].take {
            LinkInputs::Fed { token_id: FedToken::FromStep(p), .. } => Some(StepId(p as nat)),
            _ => None,
        },
{
    reveal(linked_at);
    Lineage::lemma_shape(ls[i].schema(), links[i]);
    lemma_linked_feed(ls[i], ls[i + 1], links[i], o@[i], lk, 0);
}

/// **Which link a fed step is of**: step `s`, which the links `links` added to `a` and whose line
/// says that the engine fed it, is of a link `links[i]` that feeds input tokens. If that link feeds
/// no tokens that a client was given before, `s` is its one step: its line names that link's
/// request and holds the token that the link gives. When the link names a step on the chain edge,
/// that step is of the same request and is the parent of `s` on the input edge. Where only the GPU
/// has the token, `s` has the token's step as its parent on the feed edge. The link is read against
/// `a`, the session before all the links, where its caller checked it.
pub proof fn lemma_fed_step(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    s: StepId,
) -> (i: int)
    requires
        linked_in_turn(a, links, b, o),
        forall|k: int|
            0 <= k < links.len() ==> shape_ok(a.schema(), #[trigger] links[k]) && a.live_ok(
                links[k],
            ) && a.parents_ok(links[k]),
        forall|k: int|
            0 <= k < links.len() ==> ((#[trigger] links[k]).take matches LinkInputs::Fed {
                token_count: n,
                ..
            } ==> n == 1),
        forall|k: int| 0 <= k < links.len() ==> a.inputs_continue_request(#[trigger] links[k]),
        schema_links(a.schema()) == step_graph_links(lk),
        a.step_graph().steps.len() <= s.0 < b.step_graph().steps.len(),
        line(b.requests().steps, s).fed,
    ensures
        0 <= i < links.len(),
        feeds_input_tokens(links[i]),
        s.0 < b.requests().steps.len(),
        links[i].take is Fed ==> ({
            let l = links[i];
            let ln = line(b.requests().steps, s);
            let f = a.fact_of(l.parent(a.schema().chain as int));
            &&& ln.req == Some(a.taker(l)) && ln.token == step_input_taken(a, l, 0)
            &&& f.step matches Some(p) ==> f.req == a.taker(l) && parent(
                b.step_graph(),
                s,
                edge(a.schema(), a.schema().input as int),
            ) == Some(
                p,
            )
            // On the GPU it reads the output of the step that the link's token names. A step that
            // the host fed reads none.
            &&& feed_parent(b.step_graph(), lk, s) == match l.take {
                LinkInputs::Fed { token_id: FedToken::FromStep(p), .. } => Some(StepId(p as nat)),
                _ => None,
            }
        }),
{
    let ls = lemma_states(a, links, b, o);
    let n = links.len() as int;
    let i = lemma_link_of(ls, n, s);
    let l = links[i];
    assert(linked_at(ls, links, o, i) && linked_at(ls, links, o, 0));
    lemma_schema_through(ls, links, o, i);
    lemma_live_through(ls, links, o, i, l);
    lemma_fed_line(ls, links, o, i, s);
    lemma_step_through(ls, links, o, i + 1, n, s);
    if l.take is Delivered {
        return i;
    }
    // The link has one new step, so `s` is its first.

    assert(s == StepId(ls[i].step_graph().steps.len()));
    lemma_input_parent_at(ls, links, o, i);
    lemma_chain_on_input(ls, links, o, l);
    lemma_fed_kept(a, ls[i], l);
    lemma_feed_parent_at(ls, links, o, lk, i);
    let k = a.schema().chain as int;
    if a.fact_of(l.parent(k)).step is Some {
        assert(ls[i].fact_of(l.parent(k)) == a.fact_of(l.parent(k)));
    }
    i
}

} // verus!
