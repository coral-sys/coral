//! **What the values keep when a link's steps are added**, for a session with a kind of value: each
//! clause of `values_right`, one lemma each. A new prompt token reads the step that holds the value
//! of its key's number, which `values_ready` found. The input tokens of one value stand one after
//! the other in the request (`input_tokens_whole`), so they do in the link. A step that takes in no
//! prompt token reads no value.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::super::Lineage;
#[cfg(verus_keep_ghost)]
use super::super::record::*;
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

impl Lineage {
    /// The root of a link that takes in input tokens of a prompt is that of a registered request,
    /// whose input tokens are the input's.
    proof fn lemma_root_input_tokens(&self, l: StepsToLink)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            l.take is Input,
        ensures
            ({
                let f = self.fact_of(*l.take->Input_root);
                self.known_requests().reqs.contains_key(f.req)
                    && self.known_requests().reqs[f.req].tokens == input_tokens_of(
                    self.schema(),
                    f.input,
                )
            }),
    {
        let t = *l.take->Input_root;
        assert(self.fact(t) is Some);
        let r = self.slots@[t.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
    }

    /// Input token `i` of the link's root is input token `i` of its request.
    proof fn lemma_row_in(&self, l: StepsToLink, i: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            l.take is Input && 0 <= i < l.take->Input_hi,
        ensures
            ({
                let f = self.fact_of(*l.take->Input_root);
                let tokens = self.known_requests().reqs[f.req].tokens;
                self.known_requests().reqs.contains_key(f.req) && i < tokens.len() && tokens[i]
                    == input_token_at(self.schema(), f.input, i)
            }),
    {
        self.lemma_root_input_tokens(l);
        let (n, hi, w) = (
            self.fact_of(*l.take->Input_root).input.len() as int,
            l.take->Input_hi as int,
            self.schema().input_form.width as int,
        );
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(hi, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(hi, w);
        vstd::arithmetic::div_mod::lemma_div_is_ordered(hi * w, n, w);
    }

    /// **A new step whose group goes on has the next one after it in the link**, over the input
    /// edge, with the next key.
    proof fn lemma_next_in(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
            0 <= j < new_steps(self.schema(), l) && self.group_steps_after_new(l, j) > 0,
        ensures
            j + 1 < new_steps(self.schema(), l)
                && self.schema().edges@[self.schema().input as int].chains,
            self.key_new(l, j + 1)->0 == self.key_new(l, j)->0 + 1,
    {
        reveal(Lineage::values_ready);
        let (g, vs) = (self.schema(), self.schema().links());
        lemma_link_kinds(g);
        let (lo, hi) = (l.take->Input_lo as int, l.take->Input_hi as int);
        assert(j != hi - lo - 1);
        let q = self.fact_of(*l.take->Input_root).req;
        let tokens = self.known_requests().reqs[q].tokens;
        self.lemma_row_in(l, lo + j);
        self.lemma_row_in(l, lo + j + 1);
        assert(input_tokens_whole(vs, tokens)) by {
            reveal(values_right);
            reveal(reqs_keyed);
            assert(input_tokens_keyed(
                vs,
                self.known_requests().reqs[q].input,
                tokens,
                self.known_requests().reqs[q].aux_inputs,
            ));
        }
        reveal(input_tokens_whole);
        assert(input_tokens_computed_after(vs, token_id_in(tokens[lo + j])) > 0);
    }

    /// The number of kind `k` that a new step's line names is the one that its input token's key
    /// names: none where the engine feeds the step.
    proof fn lemma_number_line(&self, l: StepsToLink, j: int, k: int, ln: StepLine)
        requires
            ln.token == self.new_line(l, j).token && ln.fed == self.new_line(l, j).fed,
        ensures
            number_at(self.schema().links(), ln, k) == match self.key_new(l, j) {
                Some(x) => number_of(self.schema().links(), x, k),
                None => None,
            },
    {
    }

    /// What a new step reads: on the edge of kind `k` it has the step that holds the value of its
    /// key's number, or none.
    proof fn lemma_reads_new(&self, l: StepsToLink, j: int, k: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            0 <= j < new_steps(self.schema(), l) && 0 <= k < self.schema().values@.len(),
        ensures
            reads_right(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                k,
            ),
    {
        let (g, t) = (self.schema(), self.known_requests());
        let s = StepId((self.step_graph().steps.len() + j) as nat);
        let ln = line(self.record_after(l).steps, s);
        lemma_link_kinds(g);
        self.lemma_new_line_at(l, j);
        self.lemma_number_line(l, j, k, ln);
        assert(g.values@[k].id as nat == g.links()[k].edge.0);
        self.lemma_value_parent(l, j, k);
        if let Some(n) = number_at(g.links(), ln, k) {
            assert(self.value_step_read_by_new(l, j, k) is Some) by {
                reveal(Lineage::values_ready);
            }
            lemma_holder(t.steps, k as nat, n);
            lemma_record_len(self.slots@, t, self.step_graph@, g);
            self.lemma_old_at(l, self.holder(k as nat, n)->0);
        }
    }

    /// A new step holds no value, and is of the stage that the link gives it.
    proof fn lemma_new_valueless(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            0 <= j < new_steps(self.schema(), l),
        ensures
            line(
                self.record_after(l).steps,
                StepId((self.step_graph().steps.len() + j) as nat),
            ).value is None,
            self.step_graph_after(l).steps[self.step_graph().steps.len() + j].stage
                == self.stage_after(l, j),
    {
        let (g, t) = (self.schema(), self.known_requests());
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        assert(self.record_after(l).steps[t.steps.len() + j].value == self.news(l)[j].value);
        self.lemma_step_graph_after_at(l, j);
    }

    /// `reads_right` after the link, of step `s` and kind `k`.
    proof fn lemma_read_at(&self, l: StepsToLink, s: StepId, k: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            s.0 < self.step_graph_after(l).steps.len(),
            0 <= k < schema_links(self.schema()).values.len(),
        ensures
            reads_right(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                s,
                k,
            ),
    {
        let (gl, d) = (schema_links(self.schema()), self.step_graph());
        lemma_link_kinds(self.schema());
        if s.0 < d.steps.len() {
            assert(reads_right(d, gl, self.known_requests(), s, k)) by {
                reveal(values_right);
                reveal(values_linked);
            }
            self.lemma_old_at(l, s);
            if let Some(e) = parent(d, s, gl.values[k].edge) {
                if e.0 < d.steps.len() {
                    self.lemma_old_at(l, e);
                }
            }
            lemma_record_len(self.slots@, self.known_requests(), self.step_graph@, self.schema());
        } else {
            let j = s.0 - d.steps.len();
            assert(s == StepId((d.steps.len() + j) as nat));
            self.lemma_reads_new(l, j, k);
        }
    }

    /// `holds_alone` after the link, of step `s`: a step that holds a value was there before.
    proof fn lemma_value_at(&self, l: StepsToLink, s: StepId)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            s.0 < self.step_graph_after(l).steps.len(),
        ensures
            line(self.record_after(l).steps, s).value matches Some(v) ==> holds_alone(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                s,
                v,
            ),
    {
        let d = self.step_graph();
        if s.0 < d.steps.len() {
            self.lemma_old_at(l, s);
            if let Some(v) = line(self.known_requests().steps, s).value {
                assert(holds_alone(d, schema_links(self.schema()), self.known_requests(), s, v))
                    by {
                    reveal(values_right);
                    reveal(values_linked);
                }
                self.lemma_alone_after(l, s, v);
            }
        } else {
            let j = s.0 - d.steps.len();
            assert(s == StepId((d.steps.len() + j) as nat));
            self.lemma_new_valueless(l, j);
        }
    }

    /// Before the link, a step of a value's stage holds a value.
    proof fn lemma_stage_now(&self, s: StepId, k: int)
        requires
            self.inv(),
            s.0 < self.step_graph().steps.len(),
            0 <= k < schema_links(self.schema()).values.len(),
            self.step_graph().steps[s.0 as int].stage == schema_links(
                self.schema(),
            ).values[k].stage,
        ensures
            line(self.known_requests().steps, s).value is Some,
    {
        let gl = schema_links(self.schema());
        assert(values_linked(self.step_graph(), gl, self.known_requests())) by {
            reveal(values_right);
        }
        reveal(values_linked);
        assert(gl.values[k].stage == self.step_graph().steps[s.0 as int].stage);
    }

    /// A link adds no step of a value's stage.
    proof fn lemma_no_value_stage(&self, l: StepsToLink, j: int, k: int)
        requires
            schema_ok(self.schema()),
            0 <= k < schema_links(self.schema()).values.len(),
        ensures
            self.stage_after(l, j) != schema_links(self.schema()).values[k].stage,
    {
        let g = self.schema();
        lemma_link_kinds(g);
        reveal(value_edges_ok);
        assert(kind_apart(g, g.values@[k]));
    }

    /// After the link, a step of a value's stage holds a value: no new step is of such a stage.
    proof fn lemma_stage_at(&self, l: StepsToLink, s: StepId, k: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            s.0 < self.step_graph_after(l).steps.len(),
            0 <= k < schema_links(self.schema()).values.len(),
            self.step_graph_after(l).steps[s.0 as int].stage == schema_links(
                self.schema(),
            ).values[k].stage,
        ensures
            line(self.record_after(l).steps, s).value is Some,
    {
        let d = self.step_graph();
        if s.0 < d.steps.len() {
            self.lemma_old_at(l, s);
            self.lemma_stage_now(s, k);
        } else {
            let j = s.0 - d.steps.len();
            assert(s == StepId((d.steps.len() + j) as nat));
            self.lemma_new_valueless(l, j);
            self.lemma_no_value_stage(l, j, k);
        }
    }

    /// `values_linked` after the link.
    proof fn lemma_linked_after(&self, l: StepsToLink)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
        ensures
            values_linked(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
            ),
    {
        let (g, gl) = (self.schema(), schema_links(self.schema()));
        let (d2, t2) = (self.step_graph_after(l), self.record_after(l));
        assert forall|s: StepId, k: int|
            s.0 < d2.steps.len() && 0 <= k < gl.values.len() implies #[trigger] reads_right(
            d2,
            gl,
            t2,
            s,
            k,
        ) by {
            self.lemma_read_at(l, s, k);
        }
        assert forall|s: StepId| s.0 < d2.steps.len() implies ((#[trigger] line(
            t2.steps,
            s,
        )).value matches Some(v) ==> holds_alone(d2, gl, t2, s, v)) by {
            self.lemma_value_at(l, s);
        }
        assert forall|s: StepId, k: int|
            s.0 < d2.steps.len() && 0 <= k < gl.values.len() && d2.steps[s.0 as int].stage == (
            #[trigger] gl.values[k]).stage implies (#[trigger] line(t2.steps, s)).value is Some by {
            self.lemma_stage_at(l, s, k);
        }
        reveal(values_linked);
    }

    /// `holds_alone` of an old step that holds a value.
    proof fn lemma_alone_after(&self, l: StepsToLink, s: StepId, v: HeldValue)
        requires
            self.inv(),
            s.0 < self.step_graph().steps.len() && holds_alone(
                self.step_graph(),
                schema_links(self.schema()),
                self.known_requests(),
                s,
                v,
            ),
        ensures
            holds_alone(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                s,
                v,
            ),
    {
        let (d, t, d2, t2) = (
            self.step_graph(),
            self.known_requests(),
            self.step_graph_after(l),
            self.record_after(l),
        );
        let gl = schema_links(self.schema());
        lemma_record_len(self.slots@, t, self.step_graph@, self.schema);
        lemma_push_all_lines(t, d2, input_edge(self.schema())->Some_0, self.news(l));
        reveal(holds_alone);
        assert(d2.steps[s.0 as int] == d.steps[s.0 as int] && t2.steps[s.0 as int]
            == t.steps[s.0 as int]);
        assert forall|e: EdgeId| #[trigger] parent(d2, s, e) == parent(d, s, e) by {}
        if let Some(p) = parent(d, s, gl.load_edge) {
            assert(d2.steps[p.0 as int] == d.steps[p.0 as int] && t2.steps[p.0 as int]
                == t.steps[p.0 as int]);
        }
    }

    /// A step that was there before the link stays as it was, and so does its line.
    proof fn lemma_old_at(&self, l: StepsToLink, s: StepId)
        requires
            self.inv() && s.0 < self.step_graph().steps.len(),
        ensures
            s.0 < self.step_graph_after(l).steps.len() && self.step_graph_after(l).steps[s.0 as int]
                == self.step_graph().steps[s.0 as int],
            s.0 < self.record_after(l).steps.len() && line(self.record_after(l).steps, s) == line(
                self.known_requests().steps,
                s,
            ),
    {
        let (g, t) = (self.schema(), self.known_requests());
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        assert(self.record_after(l).steps[s.0 as int] == t.steps[s.0 as int]);
    }

    /// `groups_right` before the link, and the edge of the groups after it.
    proof fn lemma_groups_now(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            groups_right(self.step_graph(), schema_links(self.schema()), self.known_requests()),
            self.step_graph_after(l).group == schema_links(self.schema()).input_edge,
    {
        reveal(values_right);
        reveal(groups_right);
    }

    /// The last step of an old step's group is where it was.
    proof fn lemma_last_old(&self, l: StepsToLink, s: StepId)
        requires
            self.inv(),
            s.0 < self.step_graph().steps.len(),
        ensures
            self.step_graph_after(l).steps[s.0 as int].last == StepId(
                (s.0 + group_steps_after(
                    schema_links(self.schema()).values,
                    line(self.record_after(l).steps, s),
                )) as nat,
            ),
    {
        self.lemma_old_at(l, s);
        self.lemma_groups_now(l);
        lemma_record_len(self.slots@, self.known_requests(), self.step_graph@, self.schema());
        assert(self.step_graph().steps[s.0 as int].last == StepId(
            (s.0 + group_steps_after(
                schema_links(self.schema()).values,
                self.known_requests().steps[s.0 as int],
            )) as nat,
        )) by {
            reveal(groups_right);
        }
    }

    /// The line of a new step says how many steps of its value come after it: none after a step
    /// that the engine feeds.
    proof fn lemma_behind_line(&self, l: StepsToLink, j: int, ln: StepLine)
        requires
            ln.token == self.new_line(l, j).token && ln.fed == self.new_line(l, j).fed,
        ensures
            group_steps_after(self.schema().links(), ln) == self.group_steps_after_new(l, j),
    {
    }

    /// The last step of a new step's group.
    proof fn lemma_last_new(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let s = StepId((self.step_graph().steps.len() + j) as nat);
                self.step_graph_after(l).steps[s.0 as int].last == StepId(
                    (s.0 + group_steps_after(
                        schema_links(self.schema()).values,
                        line(self.record_after(l).steps, s),
                    )) as nat,
                )
            }),
    {
        lemma_link_kinds(self.schema());
        self.lemma_new_line_at(l, j);
        self.lemma_step_graph_after_at(l, j);
        self.lemma_behind_line(
            l,
            j,
            line(self.record_after(l).steps, StepId((self.step_graph().steps.len() + j) as nat)),
        );
    }

    /// The last step of the group of step `s`.
    proof fn lemma_last_at(&self, l: StepsToLink, s: StepId)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            s.0 < self.step_graph().steps.len() + new_steps(self.schema(), l),
        ensures
            self.step_graph_after(l).steps[s.0 as int].last == StepId(
                (s.0 + group_steps_after(
                    schema_links(self.schema()).values,
                    line(self.record_after(l).steps, s),
                )) as nat,
            ),
    {
        if s.0 < self.step_graph().steps.len() {
            self.lemma_last_old(l, s);
        } else {
            let j = s.0 - self.step_graph().steps.len();
            assert(s == StepId((self.step_graph().steps.len() + j) as nat));
            self.lemma_last_new(l, j);
        }
    }

    /// The step after an old one whose group goes on is an old one too, and goes on with the same
    /// value.
    proof fn lemma_goes_old(&self, l: StepsToLink, s: StepId)
        requires
            self.inv(),
            s.0 < self.step_graph().steps.len(),
            group_steps_after(
                schema_links(self.schema()).values,
                line(self.known_requests().steps, s),
            ) > 0,
        ensures
            goes_with(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                s,
            ),
    {
        self.lemma_old_at(l, s);
        self.lemma_groups_now(l);
        assert(goes_with(self.step_graph(), schema_links(self.schema()), self.known_requests(), s))
            by {
            reveal(groups_right);
        }
        self.lemma_old_at(l, StepId(s.0 + 1));
    }

    /// The groups after the link: step `s`, whose group goes on, is followed by the next step of
    /// the group.
    proof fn lemma_goes_at(&self, l: StepsToLink, s: StepId)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
            s.0 < self.step_graph().steps.len() + new_steps(self.schema(), l),
            group_steps_after(
                schema_links(self.schema()).values,
                line(self.record_after(l).steps, s),
            ) > 0,
        ensures
            goes_with(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                s,
            ),
    {
        if s.0 < self.step_graph().steps.len() {
            self.lemma_old_at(l, s);
            self.lemma_goes_old(l, s);
        } else {
            let j = s.0 - self.step_graph().steps.len();
            assert(s == StepId((self.step_graph().steps.len() + j) as nat));
            lemma_link_kinds(self.schema());
            self.lemma_new_line_at(l, j);
            self.lemma_behind_line(l, j, line(self.record_after(l).steps, s));
            self.lemma_goes_new(l, j);
        }
    }

    /// An old step inside a value (not its first place) still comes directly after its parent.
    proof fn lemma_parent_old(&self, l: StepsToLink, s: StepId)
        requires
            self.inv(),
            s.0 < self.step_graph().steps.len(),
            continues_input_value(
                schema_links(self.schema()).values,
                line(self.known_requests().steps, s),
            ),
        ensures
            follows_previous_step(self.step_graph_after(l), schema_links(self.schema()), s),
    {
        self.lemma_old_at(l, s);
        self.lemma_groups_now(l);
        assert(follows_previous_step(self.step_graph(), schema_links(self.schema()), s)) by {
            reveal(groups_right);
        }
    }

    /// A new step whose line is inside a value (not its first place) takes in a prompt token whose
    /// key is.
    proof fn lemma_on_line(&self, l: StepsToLink, j: int, ln: StepLine)
        requires
            ln.token == self.new_line(l, j).token && ln.fed == self.new_line(l, j).fed,
            continues_input_value(self.schema().links(), ln),
        ensures
            l.take is Input && !starts_whole(self.schema().links(), self.key_new(l, j)->0),
    {
    }

    /// Step `s`, inside a value (not its first place), comes directly after its parent.
    proof fn lemma_parent_at(&self, l: StepsToLink, s: StepId)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
            s.0 < self.step_graph().steps.len() + new_steps(self.schema(), l),
            continues_input_value(
                schema_links(self.schema()).values,
                line(self.record_after(l).steps, s),
            ),
        ensures
            follows_previous_step(self.step_graph_after(l), schema_links(self.schema()), s),
    {
        if s.0 < self.step_graph().steps.len() {
            self.lemma_old_at(l, s);
            self.lemma_parent_old(l, s);
        } else {
            let j = s.0 - self.step_graph().steps.len();
            assert(s == StepId((self.step_graph().steps.len() + j) as nat));
            lemma_link_kinds(self.schema());
            self.lemma_new_line_at(l, j);
            self.lemma_on_line(l, j, line(self.record_after(l).steps, s));
            self.lemma_follows_new(l, j);
        }
    }

    /// `groups_right` after the link.
    proof fn lemma_groups_after(&self, l: StepsToLink)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
        ensures
            groups_right(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
            ),
    {
        let (gl, d2, t2) = (
            schema_links(self.schema()),
            self.step_graph_after(l),
            self.record_after(l),
        );
        self.lemma_groups_now(l);
        assert(d2.steps.len() == self.step_graph().steps.len() + new_steps(self.schema(), l));
        assert forall|i: int| 0 <= i < d2.steps.len() implies (#[trigger] d2.steps[i]).last
            == StepId((i + group_steps_after(gl.values, t2.steps[i])) as nat) by {
            self.lemma_last_at(l, StepId(i as nat));
        }
        assert forall|s: StepId|
            s.0 < d2.steps.len() && group_steps_after(gl.values, #[trigger] line(t2.steps, s))
                > 0 implies goes_with(d2, gl, t2, s) by {
            self.lemma_goes_at(l, s);
        }
        assert forall|s: StepId|
            s.0 < d2.steps.len() && continues_input_value(
                gl.values,
                #[trigger] line(t2.steps, s),
            ) implies follows_previous_step(d2, gl, s) by {
            self.lemma_parent_at(l, s);
        }
        reveal(groups_right);
    }

    /// A new step that is not the link's first one follows the one before it, where the input edge
    /// chains.
    proof fn lemma_parent_in(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.live_ok(l),
            shape_ok(self.schema(), l),
            0 < j < new_steps(self.schema(), l)
                && self.schema().edges@[self.schema().input as int].chains,
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                schema_links(self.schema()).input_edge,
            ) == Some(StepId((self.step_graph().steps.len() + j - 1) as nat)),
    {
        lemma_input_edge(self.schema());
        self.lemma_input_parent_ok(l);
        self.lemma_new_input_parent(l, j);
        reveal(schema_links);
    }

    /// A new step inside a value (not its first place) comes directly after its parent: the link's
    /// first input token is not inside a value, and the others follow each other.
    proof fn lemma_follows_new(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0 && l.take is Input,
            0 <= j < new_steps(self.schema(), l) && !starts_whole(
                self.schema().links(),
                self.key_new(l, j)->0,
            ),
        ensures
            j > 0 && parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                schema_links(self.schema()).input_edge,
            ) == Some(StepId((self.step_graph().steps.len() + j - 1) as nat)),
    {
        assert(j > 0) by {
            reveal(Lineage::values_ready);
        }
        self.lemma_parent_in(l, j);
    }

    /// The step after a new one whose group goes on continues the same value.
    proof fn lemma_goes_new(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
            0 <= j < new_steps(self.schema(), l) && self.group_steps_after_new(l, j) > 0,
        ensures
            goes_with(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        self.lemma_next_in(l, j);
        self.lemma_new_line_at(l, j);
        self.lemma_new_line_at(l, j + 1);
        self.lemma_parent_in(l, j + 1);
        assert(StepId((self.step_graph().steps.len() + (j + 1)) as nat) == StepId(
            (self.step_graph().steps.len() + j) as nat + 1,
        ));
    }

    /// `fed_plain` after the link: that an input token which the engine feeds and the host knows is
    /// a token of text was checked for the link.
    proof fn lemma_fed_after(&self, l: StepsToLink)
        requires
            self.inv() && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
        ensures
            fed_plain(schema_links(self.schema()), self.record_after(l)),
    {
        let (g, vs, t, t2) = (
            self.schema(),
            self.schema().links(),
            self.known_requests(),
            self.record_after(l),
        );
        lemma_link_kinds(g);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        assert(fed_plain(schema_links(g), t)) by {
            reveal(values_right);
        }
        reveal(fed_plain);
        assert forall|s: StepId|
            s.0 < t2.steps.len() && (#[trigger] line(t2.steps, s)).fed && line(
                t2.steps,
                s,
            ).took is Some && line(t2.steps, s).token is Some implies !valued(
            vs,
            token_id_in(line(t2.steps, s).token->0),
        ) by {
            if s.0 < t.steps.len() {
                assert(line(t2.steps, s) == line(t.steps, s));
            } else {
                let j = s.0 - t.steps.len();
                assert(t2.steps[t.steps.len() + j].token == self.news(l)[j].token);
                assert(feeds_input_tokens(l) && !from_step(l));
                let w = g.input_form.width as int;
                // Input token `at` of the plain bytes `b`, whose first `n` input tokens are whole.
                let (b, n, at) = match l.take {
                    LinkInputs::Delivered { root, lo, hi } => (
                        self.fact_of(*root).delivered,
                        hi as int,
                        lo + j,
                    ),
                    _ => (l.take->token_id->Known_0@, l.take->token_count as int, j),
                };
                vstd::arithmetic::div_mod::lemma_div_multiples_vanish(n, w);
                vstd::arithmetic::mul::lemma_mul_is_commutative(n, w);
                vstd::arithmetic::div_mod::lemma_div_is_ordered(n * w, b.len() as int, w);
                reveal(plain_token_ids);
                assert(!valued(vs, token_id_in(input_token_at(g, b, at))));
            }
        }
    }

    /// `reqs_keyed` and `equal_numbers_equal_bytes` after the link: a link changes no request's
    /// input tokens or auxiliary inputs, and no new step holds a value.
    proof fn lemma_named_after(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            reqs_keyed(self.schema().links(), self.record_after(l)) && equal_numbers_equal_bytes(
                self.record_after(l),
            ),
    {
        let (g, vs, t, t2) = (
            self.schema(),
            self.schema().links(),
            self.known_requests(),
            self.record_after(l),
        );
        lemma_link_kinds(g);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        assert(reqs_keyed(vs, t) && equal_numbers_equal_bytes(t)) by {
            reveal(values_right);
        }
        assert(reqs_keyed(vs, t2)) by {
            reveal(reqs_keyed);
            assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies input_tokens_keyed(
                vs,
                t2.reqs[q].input,
                t2.reqs[q].tokens,
                t2.reqs[q].aux_inputs,
            ) by {
                assert(t.reqs.contains_key(q));
                assert(t2.reqs[q].tokens == t.reqs[q].tokens);
            }
        }
        reveal(equal_numbers_equal_bytes);
        assert forall|s: StepId| s.0 < t2.steps.len() implies ((#[trigger] line(
            t2.steps,
            s,
        )).value matches Some(v) ==> named_alike(t2, (v.kind, v.number), v.data)) by {
            if s.0 < t.steps.len() {
                assert(line(t2.steps, s) == line(t.steps, s));
                if let Some(v) = line(t.steps, s).value {
                    assert(named_alike(t, (v.kind, v.number), v.data));
                    reveal(named_alike);
                    assert forall|q: ReqId| #[trigger]
                        t2.reqs.contains_key(q) && t2.reqs[q].aux_inputs.contains_key(
                            (v.kind, v.number),
                        ) implies t2.reqs[q].aux_inputs[(v.kind, v.number)] == v.data by {
                        assert(t.reqs.contains_key(q));
                        assert(t2.reqs[q].aux_inputs == t.reqs[q].aux_inputs);
                    }
                }
            } else {
                let j = s.0 - t.steps.len();
                assert(t2.steps[t.steps.len() + j].value == self.news(l)[j].value);
            }
        }
    }

    /// No new step holds a value.
    proof fn lemma_new_unvalued(&self, l: StepsToLink)
        ensures
            forall|i: int|
                self.known_requests().steps.len() <= i < self.record_after(l).steps.len() ==> (
                #[trigger] self.record_after(l).steps[i]).value is None,
            self.known_requests().steps.is_prefix_of(self.record_after(l).steps),
    {
        let (t, t2) = (self.known_requests(), self.record_after(l));
        lemma_push_all_lines(
            t,
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
        );
        assert forall|i: int| t.steps.len() <= i < t2.steps.len() implies (
        #[trigger] t2.steps[i]).value is None by {
            assert(t2.steps[t.steps.len() + (i - t.steps.len())].value == self.news(l)[i
                - t.steps.len()].value);
        }
        assert(t.steps =~= t2.steps.subrange(0, t.steps.len() as int));
    }

    /// The units hold what they held.
    pub(super) proof fn lemma_units_after(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            valued_right(self.valued@, self.record_after(l)),
    {
        let (t, t2) = (self.known_requests(), self.record_after(l));
        self.lemma_new_unvalued(l);
        reveal(valued_right);
        assert forall|i: int| 0 <= i < self.valued@.len() implies holder_in(
            t2.steps,
            (#[trigger] self.valued@[i]).kind as nat,
            self.valued@[i].number as nat,
        ) == Some(StepId(self.valued@[i].step as nat)) by {
            lemma_holder_later(
                t.steps,
                t2.steps,
                self.valued@[i].kind as nat,
                self.valued@[i].number as nat,
            );
        }
    }

    /// The numbers name what they named.
    pub(super) proof fn lemma_names_after(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            names_right(self.known@@, self.record_after(l)),
    {
        let (t, t2) = (self.known_requests(), self.record_after(l));
        self.lemma_new_unvalued(l);
        lemma_push_all_lines(
            t,
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
        );
        reveal(names_right);
        assert forall|s: StepId| s.0 < t2.steps.len() implies ((#[trigger] line(
            t2.steps,
            s,
        )).value matches Some(v) ==> names_one(self.known@@, v.number, v.data)) by {
            if s.0 < t.steps.len() {
                assert(line(t2.steps, s) == line(t.steps, s));
            }
        }
        assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies names_say(
            self.known@@,
            t2.reqs[q].aux_inputs,
        ) by {
            assert(t.reqs.contains_key(q) && t2.reqs[q].aux_inputs == t.reqs[q].aux_inputs);
        }
    }

    /// `values_right` after a link, of a session without a kind of value.
    pub(super) proof fn lemma_plain_after(&self, l: StepsToLink)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() == 0,
        ensures
            values_right(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
            ),
    {
        let (g, t, t2) = (self.schema(), self.known_requests(), self.record_after(l));
        lemma_link_kinds(g);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_lone_values(self.step_graph(), schema_links(g), t);
        self.lemma_no_value_linked(l);
        self.lemma_new_unvalued(l);
        assert(no_value_held(t2)) by {
            reveal(no_value_held);
            assert forall|s: StepId| s.0 < t2.steps.len() implies (#[trigger] line(
                t2.steps,
                s,
            )).value is None by {
                if s.0 < t.steps.len() {
                    assert(line(t.steps, s).value is None && line(t2.steps, s) == line(t.steps, s));
                }
            }
        }
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        lemma_no_values(self.step_graph_after(l), schema_links(g), t2);
    }

    /// **`values_right` after a link**, of a session with a kind of value.
    pub(super) proof fn lemma_values_after(&self, l: StepsToLink)
        requires
            self.inv() && self.live_ok(l) && self.inputs_continue_request(l),
            shape_ok(self.schema(), l),
            self.schema().values@.len() > 0,
        ensures
            values_right(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
            ),
    {
        lemma_link_kinds(self.schema());
        self.lemma_linked_after(l);
        self.lemma_groups_after(l);
        self.lemma_fed_after(l);
        self.lemma_named_after(l);
        reveal(values_right);
    }
}

} // verus!
