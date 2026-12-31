//! **Where the delivered tokens of a later run stand**: each step of the run at the place of a
//! delivered token took in that token, whichever link made the step and whether or not it still has
//! a name.
//!
//! It rests on what a run owes. A live step owes delivered tokens exactly while its chain is
//! shorter than the request's input and the delivered tokens together ([`owes_as_request_says`]),
//! and while it does, a link after it takes in the next of them and nothing else. The clause on
//! every step ([`delivered_places`]) speaks of what the steps were given, and no later reading of a
//! token changes that.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "only proofs")
)]
#[cfg(verus_keep_ghost)]
use super::linked_steps::step_input_taken;
#[cfg(verus_keep_ghost)]
use super::record::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::lemma_chain_extends;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::DepWindow;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{edge_chain, feed_parent, input_tokens};
use vstd::prelude::*;

verus! {

/// `owes` says whether a step of a request with line `q`, whose chain has `c` steps, owes delivered
/// tokens: the request has some, and the chain has not yet taken in the whole input and all of
/// them.
pub(super) open spec fn owes_at(q: ReqLine, c: nat, owes: bool) -> bool {
    owes == (q.delivered.len() > 0 && c < q.tokens.len() + q.delivered.len())
}

/// A live step or root of request `q`, whose chain has `c` steps, owes delivered tokens as its
/// request's line says. It reads the requests alone, so it stays true while they stay the same.
#[verifier::opaque]
pub(super) open spec fn owes_as_request_says(
    q: ReqId,
    c: nat,
    owes: bool,
    reqs: Map<ReqId, ReqLine>,
) -> bool {
    reqs.contains_key(q) && owes_at(reqs[q], c, owes)
}

/// What a step owes stays the same when its request keeps its input and its delivered tokens.
pub(super) proof fn lemma_owes_as_request_says_kept(
    q: ReqId,
    c: nat,
    owes: bool,
    a: Map<ReqId, ReqLine>,
    b: Map<ReqId, ReqLine>,
)
    requires
        owes_as_request_says(q, c, owes, a),
        a.contains_key(q) ==> b.contains_key(q) && b[q].tokens == a[q].tokens && b[q].delivered
            == a[q].delivered,
    ensures
        owes_as_request_says(q, c, owes, b),
{
    reveal(owes_as_request_says);
}

/// A new root owes all that was delivered to its client.
pub(super) proof fn lemma_root_owes_delivered_tokens(
    q: ReqId,
    reqs: Map<ReqId, ReqLine>,
    g: StepSchema,
    delivered: Seq<u8>,
)
    requires
        g.input_form.width > 0 && (delivered.len() as int) % (g.input_form.width as int) == 0,
        reqs.contains_key(q) && reqs[q].delivered == input_tokens_of(g, delivered),
    ensures
        owes_as_request_says(q, 0, delivered.len() > 0, reqs),
{
    reveal(owes_as_request_says);
    let (n, w) = (delivered.len() as int, g.input_form.width as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, w);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(n, w);
    if n / w == 0 {
        vstd::arithmetic::mul::lemma_mul_by_zero_is_zero(w);
    }
    if n == 0 {
        vstd::arithmetic::div_mod::lemma_div_basics(w);
    }
}

/// If step `x` stands at the place of a delivered token of its request, it took in that token from
/// the host, at the stage of steps that go on. And after the input no step holds an input token
/// that a client sent.
#[verifier::opaque]
pub(super) open spec fn delivered_token_at_position(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    x: StepId,
) -> bool {
    line(t.steps, x).req matches Some(q) ==> t.reqs.contains_key(q) && ({
        let (ln, at, c) = (
            line(t.steps, x),
            t.reqs[q].tokens.len() as int,
            edge_chain(d, schema_links(g).input_edge, x).len() as int,
        );
        &&& at < c ==> !ln.is_client()
        &&& at < c <= at + t.reqs[q].delivered.len() ==> {
            &&& ln.fed && ln.token == Some(t.reqs[q].delivered[c - 1 - at])
            &&& d.steps[x.0 as int].stage == schema_links(g).stage
            &&& step_graph_feed_parent(d, schema_links(g), x) is None
        }
    })
}

/// **`delivered_token_at_position` holds of every step of the run.**
#[verifier::opaque]
pub(super) open spec fn delivered_places(d: StepGraph, g: StepSchema, t: LineageLog) -> bool {
    forall|x: StepId| x.0 < t.steps.len() ==> #[trigger] delivered_token_at_position(d, g, t, x)
}

/// A new session has the load step alone, which is of no request.
pub(super) proof fn lemma_places_open(g: StepSchema)
    ensures
        delivered_places(load_step_graph(g), g, first_record()),
{
    reveal(delivered_places);
    reveal(delivered_token_at_position);
}

/// An old step stands where it stood when steps and lines are added after it and each request keeps
/// its input and its delivered tokens.
proof fn lemma_place_grown(
    d: StepGraph,
    d2: StepGraph,
    g: StepSchema,
    a: LineageLog,
    b: LineageLog,
    x: StepId,
)
    requires
        delivered_places(d, g, a),
        a.steps.len() == d.steps.len() && x.0 < a.steps.len(),
        d.steps.is_prefix_of(d2.steps) && a.steps.is_prefix_of(b.steps),
        forall|q: ReqId| #[trigger]
            a.reqs.contains_key(q) ==> b.reqs.contains_key(q) && b.reqs[q].tokens
                == a.reqs[q].tokens && b.reqs[q].delivered == a.reqs[q].delivered,
    ensures
        delivered_token_at_position(d2, g, b, x),
{
    reveal(delivered_places);
    assert(delivered_token_at_position(d, g, a, x));
    reveal(delivered_token_at_position);
    assert(b.steps[x.0 as int] == a.steps[x.0 as int]);
    assert(d2.steps[x.0 as int] == d.steps[x.0 as int]);
    lemma_chain_extends(d, d2, schema_links(g).input_edge, x);
    if let Some(e) = schema_links(g).feed {
        assert(parent(d2, x, e) == parent(d, x, e));
    }
}

/// A request that registers has no step yet.
pub(super) proof fn lemma_places_register(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    q: ReqId,
    rl: ReqLine,
)
    requires
        delivered_places(d, g, t),
        !t.reqs.contains_key(q),
    ensures
        delivered_places(
            d,
            g,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
        ),
{
    reveal(delivered_places);
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    assert forall|x: StepId| x.0 < t2.steps.len() implies #[trigger] delivered_token_at_position(
        d,
        g,
        t2,
        x,
    ) by {
        assert(delivered_token_at_position(d, g, t, x));
        reveal(delivered_token_at_position);
    }
}

/// A step that holds a value is of no request.
pub(super) proof fn lemma_places_value(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    st: Step,
    ln: StepLine,
)
    requires
        delivered_places(d, g, t),
        t.steps.len() == d.steps.len(),
        ln.req is None,
    ensures
        delivered_places(step_graph_push(d, st), g, LineageLog { steps: t.steps.push(ln), ..t }),
{
    let (d2, t2) = (step_graph_push(d, st), LineageLog { steps: t.steps.push(ln), ..t });
    assert(d.steps =~= d2.steps.subrange(0, d.steps.len() as int));
    assert(t.steps =~= t2.steps.subrange(0, t.steps.len() as int));
    assert forall|x: StepId| x.0 < t2.steps.len() implies #[trigger] delivered_token_at_position(
        d2,
        g,
        t2,
        x,
    ) by {
        if x.0 < t.steps.len() {
            lemma_place_grown(d, d2, g, t, t2, x);
        } else {
            reveal(delivered_token_at_position);
        }
    }
    reveal(delivered_places);
}

/// A chain that lists the steps before `s`, and `s`, is the chain of `s` in the graph.
proof fn lemma_edge_chain_is(d: StepGraph, s: StepId, e: EdgeId, c: Seq<StepId>)
    requires
        is_chain_to(d, s, e, c),
    ensures
        edge_chain(d, e, s) == c,
{
    let all = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
    lemma_window_chain(d, s, all, c);
    assert(chain_window(c, all) =~= c);
    reveal(edge_chain);
}

impl Lineage {
    /// The live step or root `t` owes delivered tokens as the record says.
    proof fn lemma_owing(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) is Some,
        ensures
            ({
                let (f, reqs) = (self.fact(t)->0, self.known_requests().reqs);
                reqs.contains_key(f.req) && owes_at(reqs[f.req], f.chain.len(), f.owes)
            }),
    {
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
        reveal(owes_as_request_says);
    }

    /// The chain that a piece of the input goes on from has as many steps as there are input tokens
    /// before the piece.
    proof fn lemma_chain_before_input(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
        ensures
            self.fact_of(l.parent(self.input_parent_index(l))).chain.len() == l.take->Input_lo,
    {
        let (g, p, lo, hi) = (
            self.schema(),
            l.parent(self.input_parent_index(l)),
            l.take->Input_lo as int,
            l.take->Input_hi as int,
        );
        let (w, input) = (g.input_form.width as int, self.fact_of(*l.take->Input_root).input);
        Lineage::lemma_shape(g, l);
        Lineage::lemma_schema_parts(g);
        assert(self.fact(p) is Some);
        vstd::arithmetic::mul::lemma_mul_inequality(lo, hi, w);
        vstd::arithmetic::mul::lemma_mul_inequality(0, lo, w);
        assert(self.fact_of(p).token_ids == Some(input.subrange(0, lo * w)));
        if self.fact_of(p).step is Some {
            self.lemma_last_row(p);
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(lo, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(lo, w);
        } else {
            self.lemma_root_chain(p);
            assert(input.subrange(0, lo * w).len() == 0);
            if lo > 0 {
                vstd::arithmetic::mul::lemma_mul_strictly_positive(lo, w);
            }
        }
    }

    /// A piece of the input ends inside the input tokens that the request's line has.
    proof fn lemma_input_inside(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
        ensures
            self.known_requests().reqs.contains_key(self.from_req(l)) && l.take->Input_hi
                <= self.known_requests().reqs[self.from_req(l)].tokens.len(),
    {
        let (root, hi, w) = (
            *l.take->Input_root,
            l.take->Input_hi as int,
            self.schema().input_form.width as int,
        );
        Lineage::lemma_schema_parts(self.schema());
        assert(self.fact(root) is Some);
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            root.slot as int,
        );
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(hi, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(hi, w);
        vstd::arithmetic::div_mod::lemma_div_is_ordered(
            hi * w,
            self.fact_of(root).input.len() as int,
            w,
        );
    }

    /// The chain that a piece of delivered tokens goes on from has the whole input and the
    /// delivered tokens before the piece.
    proof fn lemma_chain_before_delivered(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Delivered,
        ensures
            self.known_requests().reqs.contains_key(self.from_req(l)),
            self.fact_of(l.parent(self.input_parent_index(l))).chain.len()
                == self.known_requests().reqs[self.from_req(l)].tokens.len() + l.take->Delivered_lo,
    {
        let (root, lo, w) = (
            *l.take->Delivered_root,
            l.take->Delivered_lo as int,
            self.schema().input_form.width as int,
        );
        Lineage::lemma_schema_parts(self.schema());
        assert(self.fact(root) is Some);
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            root.slot as int,
        );
        let (c, size) = (
            self.fact_of(l.parent(self.input_parent_index(l))).chain.len() as int,
            self.fact_of(root).input.len() as int,
        );
        let n = size / w;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(size, w);
        assert(c * w == size + lo * w);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(w, n, lo);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, lo);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, c);
        vstd::arithmetic::mul::lemma_mul_equality_converse(w, c, n + lo);
    }

    /// The chain of new step `j` is `j + 1` steps longer than the one that the link goes on from.
    proof fn lemma_chain_grows(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            self.chain_after(l, j).len() == self.fact_of(
                l.parent(self.input_parent_index(l)),
            ).chain.len() + j + 1,
    {
        Lineage::lemma_shape(self.schema(), l);
        if feeds_input_tokens(l) {
            self.lemma_fed_tokens_parts(l);
        }
    }

    /// **What new step `j` owes** is as its request's line and its chain say; and only a link of
    /// delivered tokens makes a step at the place of one: at the place of the one that it takes in.
    pub(super) proof fn lemma_new_owes(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let (reqs, c) = (self.known_requests().reqs, self.chain_after(l, j).len());
                let q = reqs[self.from_req(l)];
                &&& reqs.contains_key(self.from_req(l)) && owes_at(
                    q,
                    c,
                    self.owes_delivered_tokens_after(l, j),
                )
                &&& l.take is Input ==> c <= q.tokens.len()
                &&& q.tokens.len() < c <= q.tokens.len() + q.delivered.len() ==> l.take is Delivered
                    && c == q.tokens.len() + l.take->Delivered_lo + j + 1
            }),
    {
        self.lemma_chain_grows(l, j);
        let p = l.parent(self.input_parent_index(l));
        Lineage::lemma_shape(self.schema(), l);
        assert(self.fact(p) is Some);
        match l.take {
            LinkInputs::Input { root, .. } => {
                self.lemma_chain_before_input(l);
                self.lemma_input_inside(l);
                assert(self.fact(*root) is Some);
                self.lemma_owing(*root);
                self.lemma_root_chain(*root);
            },
            LinkInputs::Delivered { .. } => {
                self.lemma_chain_before_delivered(l);
                self.lemma_delivered_line(l, j);
            },
            _ => self.lemma_owing(p),
        }
    }

    /// **Which outputs a later run gives**, read off the link before it is made. With `c` steps
    /// before it, and `all` input and delivered tokens: a piece of the input gives none; a piece of
    /// the delivered tokens gives at most one, at the last of them; and a link that goes on from an
    /// output has all of them before it.
    pub proof fn lemma_delivered_outputs(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
            self.live_ok(l),
            self.inputs_continue_request(l),
            self.requests().reqs[self.taker(l)].delivered.len() > 0,
        ensures
            ({
                let (q, c) = (
                    self.requests().reqs[self.taker(l)],
                    self.fact_of(l.parent(self.input_parent_index(l))).chain.len(),
                );
                let ((first, n), all) = (
                    self.output_steps_of(l),
                    q.tokens.len() + q.delivered.len(),
                );
                &&& l.take is Input ==> n == 0
                &&& l.take is Delivered ==> n <= 1 && (n == 1 ==> c + first + 1 == all)
                &&& l.take is Fed || l.take is Parent ==> c >= all
            }),
    {
        let p = l.parent(self.input_parent_index(l));
        Lineage::lemma_shape(self.schema(), l);
        assert(self.fact(p) is Some);
        match l.take {
            LinkInputs::Input { root, .. } => {
                self.lemma_owing(*root);
                self.lemma_root_chain(*root);
            },
            LinkInputs::Delivered { lo, hi, .. } => {
                self.lemma_chain_before_delivered(l);
                self.lemma_delivered_line(l, hi - lo - 1);
            },
            _ => self.lemma_owing(p),
        }
    }

    /// **A link that ends in its request's first output step gives that output**, if nothing was
    /// delivered to the client before: the run owes no token at the input's end.
    pub proof fn lemma_first_end_gives(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
            self.live_ok(l),
            self.inputs_continue_request(l),
            self.may_end_at_first_output(l),
            self.requests().reqs.contains_key(self.taker(l)) ==> self.requests().reqs[self.taker(
                l,
            )].delivered.len() == 0,
        ensures
            self.output_steps_of(l).1 > 0,
    {
        Lineage::lemma_shape(self.schema(), l);
        if let LinkInputs::Input { root, .. } = l.take {
            self.lemma_owing(*root);
            self.lemma_root_chain(*root);
        }
    }

    /// A new step owes delivered tokens as the record after the link says.
    pub(super) proof fn lemma_new_owes_as_request_says(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            owes_as_request_says(
                self.from_req(l),
                self.chain_after(l, j).len(),
                self.owes_delivered_tokens_after(l, j),
                self.record_after(l).reqs,
            ),
    {
        self.lemma_new_owes(l, j);
        lemma_push_all_lines(
            self.known_requests@,
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
        );
        reveal(owes_as_request_says);
    }

    /// The line of new step `j` among what the steps were given, and its request's line after the
    /// link.
    proof fn lemma_given_line(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let (s, q) = (StepId((self.step_graph().steps.len() + j) as nat), self.from_req(l));
                let (ln, n, a, b) = (
                    line(self.given_after(l), s),
                    self.new_line(l, j),
                    self.known_requests().reqs,
                    self.record_after(l).reqs,
                );
                &&& ln.req == Some(q) && ln.token == n.token && ln.fed == n.fed
                &&& self.step_graph_after(l).steps[s.0 as int].stage == self.stage_after(l, j)
                &&& b.contains_key(q) && b[q].tokens == a[q].tokens && b[q].delivered
                    == a[q].delivered
            }),
    {
        self.lemma_given_after(l);
        self.lemma_new_line_at(l, j);
        let s = self.step_graph().steps.len() + j;
        assert(self.given_after(l)[s] == self.record_after(l).steps[s]);
        lemma_push_all_lines(
            self.known_requests@,
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
        );
    }

    /// The chain of new step `j` in the run after the link.
    proof fn lemma_given_chain(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            edge_chain(
                self.step_graph_after(l),
                schema_links(self.schema()).input_edge,
                StepId((self.step_graph().steps.len() + j) as nat),
            ) == self.chain_after(l, j),
    {
        self.lemma_input_edge_at();
        Lineage::lemma_schema_parts(self.schema());
        self.lemma_input_parent_ok(l);
        self.lemma_new_chain(l, j);
        lemma_edge_chain_is(
            self.step_graph_after(l),
            StepId((self.step_graph().steps.len() + j) as nat),
            schema_links(self.schema()).input_edge,
            self.chain_after(l, j),
        );
    }

    /// New step `j` of a link of delivered tokens holds delivered token `lo + j`, at the stage of
    /// steps that go on, and reads no output.
    proof fn lemma_given_delivered(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            l.take is Delivered,
            0 <= j < new_steps(self.schema(), l),
        ensures
            self.new_line(l, j).fed && self.new_line(l, j).token == Some(
                self.known_requests().reqs[self.from_req(l)].delivered[l.take->Delivered_lo + j],
            ),
            self.stage_after(l, j) == schema_links(self.schema()).stage,
            step_graph_feed_parent(
                self.step_graph_after(l),
                schema_links(self.schema()),
                StepId((self.step_graph().steps.len() + j) as nat),
            ) is None,
    {
        self.lemma_delivered_line(l, j);
        self.lemma_new_unfed(l, j);
        reveal(schema_links);
    }

    /// New step `j`, in the run and the lines after the link.
    proof fn lemma_place_new(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            delivered_token_at_position(
                self.step_graph_after(l),
                self.schema(),
                LineageLog { steps: self.given_after(l), reqs: self.record_after(l).reqs },
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        hide(Lineage::inv);
        self.lemma_given_line(l, j);
        self.lemma_given_chain(l, j);
        self.lemma_new_owes(l, j);
        if l.take is Delivered {
            self.lemma_given_delivered(l, j);
        }
        reveal(delivered_token_at_position);
    }

    /// Old step `x`, in the run and the lines after the link.
    proof fn lemma_place_old(&self, l: StepsToLink, x: StepId)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
            x.0 < self.step_graph().steps.len(),
        ensures
            delivered_token_at_position(
                self.step_graph_after(l),
                self.schema(),
                LineageLog { steps: self.given_after(l), reqs: self.record_after(l).reqs },
                x,
            ),
    {
        let (d, d2) = (self.step_graph(), self.step_graph_after(l));
        self.lemma_given_after(l);
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        lemma_push_all_lines(
            self.known_requests@,
            d2,
            input_edge(self.schema())->Some_0,
            self.news(l),
        );
        assert(d.steps =~= d2.steps.subrange(0, d.steps.len() as int));
        lemma_place_grown(
            d,
            d2,
            self.schema(),
            self.requests(),
            LineageLog { steps: self.given_after(l), reqs: self.record_after(l).reqs },
            x,
        );
    }

    /// How many lines the steps after the link have.
    proof fn lemma_given_count(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            self.given_after(l).len() == self.step_graph().steps.len() + new_steps(
                self.schema(),
                l,
            ),
    {
        self.lemma_given_after(l);
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        lemma_push_all_lines(
            self.known_requests@,
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
        );
    }

    /// A link keeps [`delivered_places`].
    pub(super) proof fn lemma_places_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            delivered_places(
                self.step_graph_after(l),
                self.schema(),
                LineageLog { steps: self.given_after(l), reqs: self.record_after(l).reqs },
            ),
    {
        hide(Lineage::inv);
        let (d2, base) = (self.step_graph_after(l), self.step_graph().steps.len());
        let b = LineageLog { steps: self.given_after(l), reqs: self.record_after(l).reqs };
        self.lemma_given_count(l);
        assert forall|x: StepId| x.0 < b.steps.len() implies #[trigger] delivered_token_at_position(
            d2,
            self.schema(),
            b,
            x,
        ) by {
            if x.0 < base {
                self.lemma_place_old(l, x);
            } else {
                let j = x.0 - base;
                assert(x == StepId((base + j) as nat));
                self.lemma_place_new(l, j);
            }
        }
        reveal(delivered_places);
    }

    /// A registered request's line has as many input tokens as the input that it asked for.
    pub proof fn lemma_rows_counted(&self, q: ReqId)
        requires
            self.inv(),
            self.requests().reqs.contains_key(q),
        ensures
            self.requests().reqs[q].tokens.len() == input_tokens(
                self.requests().reqs[q].input,
            ).len(),
    {
        let vs = schema_links(self.schema()).values;
        assert(values::reqs_keyed(vs, self.known_requests())) by {
            reveal(values::values_right);
        }
        reveal(values::reqs_keyed);
        assert(self.known_requests().reqs.contains_key(q));
        reveal(input_tokens_mean_same);
    }

    /// **Every step of a later run that stands at the place of a delivered token took in that
    /// token**: after the `n` input tokens, the step at chain length `c` holds delivered token
    /// `c - 1 - n`. The engine fed it from the host, at the stage of steps that go on, and it reads
    /// no output. For a first run it says that after the input no step is a client's: no token was
    /// delivered before it.
    pub proof fn lemma_place_in_list(s: Lineage, l: LinksV, x: StepId)
        requires
            s.inv(),
            schema_links(s.schema()) == step_graph_links(l),
            x.0 < s.step_graph().steps.len(),
        ensures
            line(s.requests().steps, x).req matches Some(q) ==> s.requests().reqs.contains_key(q)
                && ({
                let (ln, rl, c) = (
                    line(s.requests().steps, x),
                    s.requests().reqs[q],
                    edge_chain(s.step_graph(), l.input_edge, x).len() as int,
                );
                &&& rl.tokens.len() < c ==> !ln.is_client()
                &&& rl.tokens.len() < c <= rl.tokens.len() + rl.delivered.len() ==> {
                    &&& ln.fed && ln.token == Some(rl.delivered[c - 1 - rl.tokens.len()])
                    &&& s.step_graph().steps[x.0 as int].stage == l.stage
                    &&& feed_parent(s.step_graph(), l, x) is None
                }
            }),
    {
        lemma_step_graph_links(l);
        s.lemma_given();
        lemma_record_len(s.slots@, s.known_requests@, s.step_graph@, s.schema);
        assert(delivered_token_at_position(s.step_graph(), s.schema(), s.requests(), x)) by {
            reveal(delivered_places);
        }
        reveal(delivered_token_at_position);
    }
}

} // verus!
