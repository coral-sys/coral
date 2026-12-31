//! **The groups of the step graph**: the steps of one value that are computed together stay one
//! whole group when steps are linked after them (`lemma_link_groups`) and when the graph is cut
//! where no group goes on (`lemma_prefix_groups`), and all of a group is of one stage
//! (`lemma_link_group_stage`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::keys::next_key::*;
use super::keys::*;
use super::record::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::group_whole;
use vstd::prelude::*;

mod controls;

verus! {

/// A group that lies in the steps that two graphs share is whole in both.
pub(super) proof fn lemma_group_same(d: StepGraph, d2: StepGraph, n: nat, s: StepId)
    requires
        n <= d.steps.len() && n <= d2.steps.len() && d.group == d2.group,
        forall|i: int| 0 <= i < n ==> #[trigger] d2.steps[i] == d.steps[i],
        s.0 < n && group_whole(d, s) && d.steps[s.0 as int].last.0 < n,
    ensures
        group_whole(d2, s),
{
    reveal(group_whole);
    let z = d.steps[s.0 as int].last;
    assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
    assert forall|t: int| s.0 < t <= z.0 implies (#[trigger] d2.steps[t]).last == z && parent(
        d2,
        StepId(t as nat),
        d2.group,
    ) == Some(StepId((t - 1) as nat)) by {
        assert(d2.steps[t] == d.steps[t] && d.steps[t].last == z);
        assert(parent(d, StepId(t as nat), d.group) == Some(StepId((t - 1) as nat)));
    }
    assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != d2.group implies ((
    #[trigger] parent(d2, t, e)) matches Some(p) ==> d2.steps[p.0 as int].last != z) by {
        assert(d2.steps[t.0 as int] == d.steps[t.0 as int]);
        assert(parent(d2, t, e) == parent(d, t, e));
        if let Some(p) = parent(d, t, e) {
            assert(d2.steps[p.0 as int] == d.steps[p.0 as int]);
        }
    }
}

/// A step graph's group ends in the graph.
pub(super) proof fn lemma_last_in(d: StepGraph, s: StepId)
    requires
        step_graph_wf(d) && s.0 < d.steps.len(),
    ensures
        s.0 <= d.steps[s.0 as int].last.0 < d.steps.len(),
{
    assert(group_whole(d, s));
    reveal(group_whole);
}

/// The kinds of a well-formed schema have no token in common, and only its input edge chains inside
/// a link.
pub(super) proof fn lemma_kinds_apart(g: StepSchema)
    requires
        schema_ok(g) && g.values@.len() > 0,
    ensures
        token_ranges_apart(g.links()),
        forall|x: int| 0 <= x < g.edges@.len() && x != g.input ==> !(#[trigger] g.edges@[x]).chains,
{
    reveal(value_edges_ok);
    let vs = g.links();
    assert forall|a: int, b: int| 0 <= a < b < vs.len() implies (#[trigger] vs[a]).first
        + vs[a].tokens <= (#[trigger] vs[b]).first || vs[b].first + vs[b].tokens <= vs[a].first by {
        assert(two_apart(g.values@[a], g.values@[b]));
        assert(vs[a] == g.values@[a].link() && vs[b] == g.values@[b].link());
    }
}

impl Lineage {
    /// A step of a request is of no value's stage: a step of such a stage holds a value, and is of
    /// no request.
    pub(super) proof fn lemma_asked_stage(&self, lk: LinksV, s: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            s.0 < self.step_graph().steps.len(),
            line(self.known_requests().steps, s).req is Some,
        ensures
            !value_stage(lk, self.step_graph().steps[s.0 as int].stage),
    {
        let (d, l) = (self.step_graph(), schema_links(self.schema()));
        reveal(links_of);
        lemma_step_graph_links(lk);
        self.lemma_values();
        lemma_record_len(self.slots@, self.known_requests(), d, self.schema());
        lemma_values_at(d, l, self.known_requests(), s);
        reveal(values_right);
        reveal(values_linked);
        reveal(holds_alone);
        if value_stage(lk, d.steps[s.0 as int].stage) {
            let k = choose|k: int|
                0 <= k < lk.aux_input_kinds.len() && (#[trigger] lk.aux_input_kinds[k]).stage
                    == d.steps[s.0 as int].stage;
            assert(l.values[k] == value_links(lk)[k] && l.values[k].stage
                == d.steps[s.0 as int].stage);
            assert(line(self.known_requests().steps, s).value is Some);
        }
    }

    /// `lemma_prefix_wf` with a kind of value.
    pub(super) proof fn lemma_prefix_groups(&self, d: StepGraph)
        requires
            self.inv(),
            d.steps.is_prefix_of(self.step_graph().steps) && d.group == self.step_graph().group,
            self.no_group_crosses(d.steps.len()),
            self.schema().values@.len() > 0,
        ensures
            step_graph_wf(d),
    {
        let (d1, n) = (self.step_graph(), d.steps.len());
        reveal(Lineage::no_group_crosses);
        assert forall|i: int| 0 <= i < n implies #[trigger] d.steps[i] == d1.steps[i] by {
            assert(d.steps[i] == d1.steps.subrange(0, n as int)[i]);
        }
        assert forall|i: int, e: EdgeId|
            0 <= i < n && #[trigger] d.steps[i].parents.contains_key(
                e,
            ) implies d.steps[i].parents[e].0 < i by {
            assert(d1.steps[i].parents.contains_key(e));
        }
        assert forall|s: StepId| s.0 < n implies #[trigger] group_whole(d, s) by {
            assert(group_whole(d1, s));
            assert(d1.steps[s.0 as int].last.0 < n);
            lemma_group_same(d1, d, n, s);
        }
    }

    /// The input tokens of an input link's request, as the record has them.
    pub(super) open spec fn link_input_tokens(&self, l: StepsToLink) -> Seq<TensorDataV> {
        self.known_requests().reqs[self.fact_of(*l.take->Input_root).req].tokens
    }

    /// The input tokens of an input link's request are whole values and text, and new step `j`
    /// takes in the key of input token `lo + j`.
    pub(super) proof fn lemma_link_input_tokens(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
            0 <= j < new_steps(self.schema(), l),
        ensures
            input_tokens_whole(self.schema().links(), self.link_input_tokens(l)),
            l.take->Input_lo + j < self.link_input_tokens(l).len(),
            self.link_input_tokens(l).len() * self.width() == self.fact_of(
                *l.take->Input_root,
            ).input.len(),
            self.key_new(l, j) == Some(
                token_id_in(self.link_input_tokens(l)[l.take->Input_lo + j]),
            ),
    {
        let (g, t, root) = (self.schema(), self.known_requests(), l.take->Input_root);
        let (input, tokens) = (self.fact_of(*root).input, self.link_input_tokens(l));
        let (i, hi, w) = (l.take->Input_lo + j, l.take->Input_hi as int, g.input_form.width as int);
        assert(self.fact(*root) is Some);
        assert(self.live_step_ok(self.slots@[root.slot as int].step->0));
        lemma_record_at(self.slots@, t, self.step_graph(), g, root.slot as int);
        lemma_link_kinds(g);
        Lineage::lemma_shape(g, l);
        assert(input_tokens_whole(g.links(), tokens)) by {
            self.lemma_values();
            reveal(values_right);
            reveal(reqs_keyed);
        }
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(input.len() as int, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, input.len() as int / w);
        vstd::arithmetic::mul::lemma_mul_inequality(i + 1, hi, w);
        vstd::arithmetic::mul::lemma_mul_inequality_converse(i + 1, input.len() as int / w, w);
        assert(tokens[i] == input_token_at(g, input, i));
    }

    /// A new step that has others of its group after it is not the last one of its link, and the
    /// next one goes on with the group. The input tokens are then linked one after the other.
    proof fn lemma_group_has_next_step(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
            self.group_steps_after_new(l, j) > 0,
        ensures
            l.take is Input,
            self.schema().values@.len() > 0,
            j + 1 < new_steps(self.schema(), l),
            self.schema().edges@[self.schema().input as int].chains,
            self.group_steps_after_new(l, j + 1) == self.group_steps_after_new(l, j) - 1,
            !starts_whole(self.schema().links(), self.key_new(l, j + 1)->0),
    {
        let vs = self.schema().links();
        let x = self.key_new(l, j)->0;
        if self.schema().values@.len() == 0 {
            lemma_no_kind(vs, x);
        }
        reveal(Lineage::values_ready);
        self.lemma_link_input_tokens(l, j);
        let (tokens, i) = (self.link_input_tokens(l), l.take->Input_lo + j);
        assert(input_tokens_computed_after(vs, token_id_in(tokens[i])) > 0);
        reveal(input_tokens_whole);
        assert(token_id_in(tokens[i + 1]) == x + 1);
        self.lemma_link_input_tokens(l, j + 1);
        lemma_kinds_apart(self.schema());
        lemma_next_key(vs, x);
    }

    /// All of a new step's group is in its link: the step `m` after it, up to as many as its key
    /// says, has `m` fewer after it.
    pub(super) proof fn lemma_group_step_at(&self, l: StepsToLink, j: int, m: nat)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
            m <= self.group_steps_after_new(l, j),
        ensures
            j + m < new_steps(self.schema(), l),
            self.group_steps_after_new(l, j + m) == self.group_steps_after_new(l, j) - m,
            m > 0 ==> self.schema().edges@[self.schema().input as int].chains && !starts_whole(
                self.schema().links(),
                self.key_new(l, j + m)->0,
            ),
        decreases m,
    {
        if m > 0 {
            self.lemma_group_step_at(l, j, (m - 1) as nat);
            self.lemma_group_has_next_step(l, j + m - 1);
        }
    }

    /// Over every edge but the input edge a new step follows a step that was there before the link.
    proof fn lemma_beside_old(&self, l: StepsToLink, j: int, e: EdgeId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
            0 <= j < new_steps(self.schema(), l),
            e != edge(self.schema(), self.schema().input as int),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) matches Some(p) ==> p.0 < self.step_graph().steps.len(),
    {
        let g = self.schema();
        if parent(
            self.step_graph_after(l),
            StepId((self.step_graph().steps.len() + j) as nat),
            e,
        ) is Some {
            self.lemma_step_graph_after_at(l, j);
            self.lemma_load(StepId(0));
            self.lemma_new_parent_edge(l, j, e);
            if is_value_kind_edge(g, e) {
                self.lemma_linked_parent(l, j, e);
                lemma_record_len(self.slots@, self.known_requests(), self.step_graph(), g);
            } else if e != EdgeId(g.load_edge as nat) {
                let kk = choose|kk: int| 0 <= kk < l.parents@.len() && e == edge(g, kk);
                lemma_kinds_apart(g);
                self.lemma_new_parent_at(l, j, kk);
                let t = l.parent(kk);
                assert(self.fact(t) is Some);
                assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
            }
        }
    }

    /// The group of new step `j` is whole.
    proof fn lemma_new_group(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.schema().values@.len() > 0,
            0 <= j < new_steps(self.schema(), l),
        ensures
            group_whole(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        let (g, d, d2) = (self.schema(), self.step_graph(), self.step_graph_after(l));
        let (base, b) = (d.steps.len(), self.group_steps_after_new(l, j));
        let s = StepId((base + j) as nat);
        let z = StepId((base + j + b) as nat);
        assert(d2.group == edge(g, g.input as int)) by {
            self.lemma_values();
            self.lemma_load(StepId(0));
            lemma_record_len(self.slots@, self.known_requests(), d, g);
            lemma_values_at(d, schema_links(g), self.known_requests(), StepId(0));
            reveal(schema_links);
        }
        self.lemma_step_graph_after_at(l, j);
        self.lemma_group_step_at(l, j, b);
        Lineage::lemma_shape(g, l);
        reveal(group_whole);
        assert forall|t: int| s.0 < t <= z.0 implies (#[trigger] d2.steps[t]).last == z && parent(
            d2,
            StepId(t as nat),
            d2.group,
        ) == Some(StepId((t - 1) as nat)) by {
            let m = (t - s.0) as nat;
            self.lemma_group_step_at(l, j, m);
            self.lemma_step_graph_after_at(l, j + m);
            assert(d2.steps[base + (j + m)].last == z);
            self.lemma_new_parent_at(l, j + m, g.input as int);
        }
        assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != d2.group implies ((
        #[trigger] parent(d2, t, e)) matches Some(p) ==> d2.steps[p.0 as int].last != z) by {
            self.lemma_beside_old(l, t.0 - base, e);
            if let Some(p) = parent(d2, t, e) {
                lemma_last_in(d, p);
                assert(d2.steps[p.0 as int] == d.steps[p.0 as int]);
            }
        }
    }

    /// **Every group is whole after a link.** Those that were there lie before it, and a link holds
    /// all of a group or none.
    pub(super) proof fn lemma_link_groups(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.schema().values@.len() > 0,
        ensures
            forall|s: StepId|
                s.0 < self.step_graph_after(l).steps.len() ==> #[trigger] group_whole(
                    self.step_graph_after(l),
                    s,
                ),
    {
        let (d, d2) = (self.step_graph(), self.step_graph_after(l));
        let base = d.steps.len();
        Lineage::lemma_shape(self.schema(), l);
        self.lemma_step_graph_after_at(l, 0);
        assert forall|s: StepId| s.0 < d2.steps.len() implies #[trigger] group_whole(d2, s) by {
            if s.0 < base {
                assert(group_whole(d, s));
                lemma_last_in(d, s);
                lemma_group_same(d, d2, base, s);
            } else {
                self.lemma_new_group(l, s.0 - base);
            }
        }
    }

    /// A new step at a token of a value, with others of its group beside it, is of the input stage:
    /// the last token of a prompt is a token of text.
    proof fn lemma_place_stage(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
            0 <= j < new_steps(self.schema(), l),
            self.group_steps_after_new(l, j) > 0 || !starts_whole(
                self.schema().links(),
                self.key_new(l, j)->0,
            ),
        ensures
            self.stage_after(l, j) == StageId(self.schema().rule.input_stage as nat),
    {
        let (vs, w) = (self.schema().links(), self.width() as int);
        self.lemma_link_input_tokens(l, j);
        let (tokens, i) = (self.link_input_tokens(l), l.take->Input_lo + j);
        if (i + 1) * w == tokens.len() * w {
            vstd::arithmetic::mul::lemma_mul_is_commutative(i + 1, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(tokens.len() as int, w);
            vstd::arithmetic::mul::lemma_mul_equality_converse(w, i + 1, tokens.len() as int);
            reveal(input_tokens_whole);
            assert(tokens.last() == tokens[i]);
            lemma_plain_alone(vs, token_id_in(tokens[i]));
        }
    }

    /// **All of a group is of one stage**, after a link too.
    pub(super) proof fn lemma_link_group_stage(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            forall|s: int|
                0 <= s < self.step_graph().steps.len() && (
                #[trigger] self.step_graph().steps[s]).last.0 < self.step_graph().steps.len()
                    ==> self.step_graph().steps[self.step_graph().steps[s].last.0 as int].stage
                    == self.step_graph().steps[s].stage,
        ensures
            forall|s: int|
                0 <= s < self.step_graph_after(l).steps.len() && (#[trigger] self.step_graph_after(
                    l,
                ).steps[s]).last.0 < self.step_graph_after(l).steps.len() ==> self.step_graph_after(
                    l,
                ).steps[self.step_graph_after(l).steps[s].last.0 as int].stage
                    == self.step_graph_after(l).steps[s].stage,
    {
        let (d, d2) = (self.step_graph(), self.step_graph_after(l));
        let base = d.steps.len();
        Lineage::lemma_shape(self.schema(), l);
        self.lemma_step_graph_after_at(l, 0);
        assert forall|s: int|
            0 <= s < d2.steps.len() && (#[trigger] d2.steps[s]).last.0
                < d2.steps.len() implies d2.steps[d2.steps[s].last.0 as int].stage
            == d2.steps[s].stage by {
            if s < base {
                assert(d2.steps[s] == d.steps[s]);
                lemma_last_in(d, StepId(s as nat));
                assert(d2.steps[d.steps[s].last.0 as int] == d.steps[d.steps[s].last.0 as int]);
            } else {
                let (j, b) = (s - base, self.group_steps_after_new(l, s - base));
                self.lemma_step_graph_after_at(l, j);
                if b > 0 {
                    self.lemma_group_step_at(l, j, b);
                    self.lemma_group_has_next_step(l, j);
                    self.lemma_step_graph_after_at(l, j + b);
                    self.lemma_place_stage(l, j);
                    self.lemma_place_stage(l, j + b);
                    assert(d2.steps[s].last.0 == base + (j + b));
                }
            }
        }
    }
}

} // verus!
