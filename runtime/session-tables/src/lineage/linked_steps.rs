//! **What the steps of a link are** (`lemma_linked_step`): each new step's line names the link's
//! request and holds the token that the link gives it, and the step is of the stage that the link
//! says. The list of a record's leaf values is made from exactly this.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::requests::step_graph::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::feed_parent;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The input token that new step `j` of link `l` takes in, over the session `old` before the link.
// verus-lint: allow(no-new-open-spec): one case for each way a link takes rows in
pub open spec fn step_input_taken(old: Lineage, l: StepsToLink, j: int) -> Option<TensorDataV> {
    match l.take {
        LinkInputs::Input { root, lo, hi } => Some(
            record::input_token_at(old.schema(), old.fact_of(*root).input, lo + j),
        ),
        LinkInputs::Fed { token_id, .. } => Some(
            record::input_token_at(old.schema(), fed_bytes(old.schema().filler(), token_id), j),
        ),
        LinkInputs::Delivered { root, lo, hi } => Some(
            record::input_token_at(old.schema(), old.fact_of(*root).delivered, lo + j),
        ),
        LinkInputs::Parent => None,
    }
}

/// New step `j` of link `l`, in the session `new` right after it.
pub proof fn lemma_linked_step(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    j: int,
)
    requires
        old.inv(),
        old.live_ok(l),
        shape_ok(old.schema(), l),
        old.inputs_continue_request(l),
        new.linked(old, l, o),
        0 <= j < new_steps(old.schema(), l),
    ensures
        new.schema() == old.schema(),
        ({
            let s = StepId((old.step_graph().steps.len() + j) as nat);
            let ln = line(new.requests().steps, s);
            &&& s.0 < new.step_graph().steps.len() && s.0 < new.requests().steps.len()
            &&& ln.req == Some(old.taker(l)) && new.requests().reqs.contains_key(old.taker(l))
            &&& ln.token == step_input_taken(old, l, j) && ln.fed == feeds_input_tokens(l)
            &&& new.step_graph().steps[s.0 as int].stage == old.stage_after(l, j)
        }),
{
    old.lemma_new_line_at(l, j);
    lemma_linked_given(old, new, l, o);
}

/// **A token that only the GPU has is the output of the step that its link follows on the input
/// edge**, where the session accepts the link's tokens.
pub proof fn lemma_unread_step(s: Lineage, l: StepsToLink, n: usize)
    requires
        s.inputs_continue_request(l),
        l.take matches LinkInputs::Fed { token_id, .. } && token_id == FedToken::FromStep(n),
    ensures
        s.fact_of(l.parent(s.input_parent_index(l))).step == Some(StepId(n as nat)),
{
}

/// **New step `j` of link `l` has a feed parent only when it reads its token on the GPU, and then
/// that is the step it follows on the input edge**: a step that takes in a token the host has, and
/// one that takes in none, have none.
pub proof fn lemma_linked_feed(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    lk: LinksV,
    j: int,
)
    requires
        old.inv(),
        old.live_ok(l),
        shape_ok(old.schema(), l),
        old.inputs_continue_request(l),
        old.parents_ok(l),
        new.linked(old, l, o),
        schema_links(old.schema()) == step_graph_links(lk),
        0 <= j < new_steps(old.schema(), l),
    ensures
        feed_parent(new.step_graph(), lk, StepId((old.step_graph().steps.len() + j) as nat)) == (
        if from_step(l) {
            old.fact_of(l.parent(old.input_parent_index(l))).step
        } else {
            None
        }),
{
    reveal(schema_links);
    reveal(Lineage::feed_at_root);
    lemma_step_graph_links(lk);
    let g = old.schema();
    if let Some(f) = g.rule.feed {
        let k = f.at as int;
        Lineage::lemma_shape(g, l);
        old.lemma_new_parent_at(l, j, k);
        if !(l.take is Parent) {
            assert(old.other_parent_ok(l, l.parent(k), k));
        }
    }
}

/// A step whose line has an input token is of a stage that takes one in.
pub proof fn lemma_row_stage(s: Lineage, x: StepId)
    requires
        s.inv(),
        x.0 < s.step_graph().steps.len(),
        line(s.requests().steps, x).token is Some,
    ensures
        chain_stage_ok(s.step_graph(), schema_links(s.schema()), x),
{
    s.lemma_kept();
    s.lemma_given();
    s.lemma_known_lines();
    reveal(steps_ok);
    assert(step_ok(s.seen(), schema_links(s.schema()), s.known_requests(), x));
    reveal(step_ok);
}

impl Lineage {
    /// The request of a live step is a registered one.
    pub proof fn lemma_live_known(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) is Some,
        ensures
            self.requests().reqs.contains_key(self.fact(t)->0.req),
    {
        let (d, q, f) = (self.step_graph@, self.known_requests@, self.fact(t)->0);
        record::lemma_record_at(self.slots@, q, d, self.schema, t.slot as int);
        if let Some(s) = f.step {
            // The line of a live step names its request, and every line's request is registered.
            assert(line(q.steps, s).req == Some(f.req) && s.0 < q.steps.len());
            self.lemma_kept();
            record::lemma_record_len(self.slots@, q, d, self.schema);
            reveal(steps_ok);
            assert(step_ok(self.seen(), schema_links(self.schema), q, s));
            reveal(step_ok);
        }
    }

    /// **A fed link goes on from no input step but its request's last one**: a step that it names,
    /// on any edge, and that holds an input token of the client is that one. And a link whose token
    /// only the GPU has is on a graph with a feed edge.
    pub proof fn lemma_fed_follows(&self, l: StepsToLink, k: int)
        requires
            self.inv(),
            self.live_ok(l),
            self.inputs_continue_request(l),
            feeds_input_tokens(l),
            0 <= k < l.parents@.len(),
            self.fact_of(l.parent(k)).step is Some,
        ensures
            from_step(l) ==> self.schema().rule.feed is Some,
            ({
                let (t, f) = (self.requests(), self.fact_of(l.parent(k)));
                line(t.steps, f.step->0).is_client() ==> t.reqs[f.req].last == f.step
            }),
    {
        let u = l.parent(k);
        assert(self.fact(u) is Some && self.fact_of(u).input_done);
        assert(self.slots@[u.slot as int].step is Some);
        self.lemma_given();
        record::lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            u.slot as int,
        );
    }

    /// **What a link of delivered tokens takes in, by its request's line**: new step `j` takes in
    /// delivered token `lo + j`, and the run owes more after it unless that is the last one.
    pub proof fn lemma_delivered_line(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            l.take matches LinkInputs::Delivered { root, lo, hi } ==> ({
                let (reqs, q) = (self.requests().reqs, self.taker(l));
                &&& reqs.contains_key(q) && self.fact_of(*root).req == q && hi
                    <= reqs[q].delivered.len()
                &&& step_input_taken(*self, l, j) == Some(reqs[q].delivered[lo + j])
                &&& self.owes_delivered_tokens_after(l, j) == (lo + j + 1
                    != reqs[q].delivered.len())
            }),
    {
        if let LinkInputs::Delivered { root, lo, hi } = l.take {
            let (delivered, w, at) = (
                self.fact_of(*root).delivered,
                self.schema().input_form.width as int,
                lo + j + 1,
            );
            Lineage::lemma_schema_parts(self.schema());
            assert(self.fact(*root) is Some);
            record::lemma_record_at(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                root.slot as int,
            );
            let n = delivered.len() as int / w;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(delivered.len() as int, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(n, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(hi as int, w);
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(hi as int, w);
            vstd::arithmetic::div_mod::lemma_div_is_ordered(hi * w, delivered.len() as int, w);
            if at < n {
                vstd::arithmetic::mul::lemma_mul_strict_inequality(at, n, w);
            }
        }
    }

    /// **After a link that takes in its request's input to the end, the request's last input step
    /// is the link's last step.** `new` is the session right after it.
    pub proof fn lemma_linked_input_last(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
    )
        requires
            new.inv(),
            shape_ok(old.schema(), l),
            new.linked(old, l, o),
            l.take matches LinkInputs::Input { root, hi, .. } && hi * old.width() == old.fact_of(
                *root,
            ).input.len(),
        ensures
            ({
                let (q, s) = (
                    old.fact_of(*l.take->Input_root).req,
                    StepId((old.step_graph().steps.len() + new_steps(old.schema(), l) - 1) as nat),
                );
                &&& new.fact(o.last()) matches Some(f) && f.req == q && f.step == Some(s)
                &&& new.requests().reqs.contains_key(q) && new.requests().reqs[q].last == Some(s)
            }),
    {
        let i = l.marks@.len() as int;
        assert(o.last() == o[i] && old.marked(l, i) == new_steps(old.schema(), l) - 1);
        assert(new.fact(o[i]) == Some(old.fact_after(l, old.marked(l, i))));
        new.lemma_input_last(o.last());
    }
}

} // verus!
