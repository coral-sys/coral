//! **What a link gives its new steps of the values, stated before the link is made**: the parent of
//! each on every kind's edge, the last step of its group, and where the group begins
//! ([`Lineage::lemma_linked_step_edges`]). All of it is read off the input token's key and the
//! lineage's list of holders, so no other link of the record changes it
//! ([`Lineage::lemma_reads_stay`]).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::groups::lemma_kinds_apart;
use super::super::keys::{before::*, next_key::*};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::u32_bytes;
use vstd::prelude::*;

verus! {

impl Lineage {
    /// How many of the link's steps before new step `j` are computed together with it.
    // verus-lint: allow(no-new-open-spec): read off the row's key, as `group_steps_after_new`
    pub open spec fn before_new(&self, l: StepsToLink, j: int) -> nat {
        match self.key_new(l, j) {
            Some(x) => before(self.schema().links(), x),
            None => 0,
        }
    }

    /// **No group begins inside the group of `q`**: step `q + i`, after `q` and up to the end of
    /// its group, is a place that begins no group.
    proof fn lemma_group_goes_on(&self, q: StepId, i: int)
        requires
            self.inv() && self.schema().values@.len() > 0,
            q.0 < self.step_graph().steps.len(),
            0 < i <= group_steps_after(self.schema().links(), line(self.known_requests().steps, q)),
        ensures
            q.0 + i < self.step_graph().steps.len(),
            ({
                let ln = line(self.known_requests().steps, StepId((q.0 + i) as nat));
                &&& ln.token is Some && !ln.fed && !starts_whole(
                    self.schema().links(),
                    token_id_in(ln.token->0),
                )
                &&& group_steps_after(self.schema().links(), ln) == group_steps_after(
                    self.schema().links(),
                    line(self.known_requests().steps, q),
                ) - i
            }),
        decreases i,
    {
        let (d, t, vs) = (self.step_graph(), self.known_requests(), self.schema().links());
        let ds = schema_links(self.schema());
        lemma_link_kinds(self.schema());
        lemma_kinds_apart(self.schema());
        if i > 1 {
            self.lemma_group_goes_on(q, i - 1);
        }
        let p = StepId((q.0 + i - 1) as nat);
        let x = token_id_in(line(t.steps, p).token->0);
        assert(goes_with(d, ds, t, p)) by {
            reveal(values_right);
            reveal(groups_right);
            assert(group_steps_after(ds.values, line(t.steps, p)) > 0);
        }
        assert(StepId(p.0 + 1) == StepId((q.0 + i) as nat));
        lemma_next_key(vs, x);
    }

    /// **A step where a group begins does not end another group**: no earlier step has the same
    /// last step.
    proof fn lemma_group_begins(&self, s: StepId, q: StepId)
        requires
            self.inv() && self.schema().values@.len() > 0,
            q.0 < s.0 < self.step_graph().steps.len(),
            ({
                let ln = line(self.known_requests().steps, s);
                ln.token is Some && !ln.fed ==> starts_whole(
                    self.schema().links(),
                    token_id_in(ln.token->0),
                )
            }),
        ensures
            self.step_graph().steps[q.0 as int].last != self.step_graph().steps[s.0 as int].last,
    {
        let (d, t, vs) = (self.step_graph(), self.known_requests(), self.schema().links());
        let ds = schema_links(self.schema());
        lemma_link_kinds(self.schema());
        record::lemma_record_len(self.slots@, t, d, self.schema);
        assert(forall|i: int|
            0 <= i < d.steps.len() ==> (#[trigger] d.steps[i]).last == StepId(
                (i + group_steps_after(ds.values, t.steps[i])) as nat,
            )) by {
            reveal(values_right);
            reveal(groups_right);
        }
        assert(line(t.steps, q) == t.steps[q.0 as int] && line(t.steps, s) == t.steps[s.0 as int]);
        if d.steps[q.0 as int].last == d.steps[s.0 as int].last {
            self.lemma_group_goes_on(q, s.0 - q.0);
        }
    }

    /// The input token before a place that is not its value's first one is the place before it, in
    /// the same piece.
    proof fn lemma_key_before(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.schema().values@.len() > 0,
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
            self.before_new(l, j) > 0,
        ensures
            j > 0 && self.key_new(l, j)->0 == self.key_new(l, j - 1)->0 + 1,
            self.before_new(l, j - 1) == self.before_new(l, j) - 1,
            self.group_steps_after_new(l, j - 1) == self.group_steps_after_new(l, j) + 1,
    {
        let g = self.schema();
        let vs = g.links();
        lemma_kinds_apart(g);
        if let LinkInputs::Input { root, lo, hi } = l.take {
            let x = self.key_new(l, j)->0;
            lemma_place_before(vs, x);
            assert(j > 0) by {
                reveal(Lineage::values_ready);
                if j == 0 {
                    assert(starts_whole(vs, self.key_new(l, 0)->0));
                }
            }
            // The input tokens of the piece are the request's, which are whole values.
            self.lemma_link_input_tokens(l, j);
            self.lemma_link_input_tokens(l, j - 1);
            assert(token_id_in(self.link_input_tokens(l)[lo + j]) == token_id_in(
                self.link_input_tokens(l)[lo + j - 1],
            ) + 1) by {
                reveal(input_tokens_whole);
                assert(!starts_whole(vs, token_id_in(self.link_input_tokens(l)[lo + j])));
            }
            assert((x - 1) as nat == self.key_new(l, j - 1)->0);
        }
    }

    /// As many input tokens before a new step as its key says are of its group, and the first of
    /// them begins it.
    proof fn lemma_keys_before(&self, l: StepsToLink, j: int, b: nat)
        requires
            self.inv() && self.schema().values@.len() > 0,
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
            b <= self.before_new(l, j),
        ensures
            b <= j,
            self.before_new(l, j - b) == self.before_new(l, j) - b,
            self.group_steps_after_new(l, j - b) == self.group_steps_after_new(l, j) + b,
        decreases b,
    {
        if b > 0 {
            self.lemma_keys_before(l, j, (b - 1) as nat);
            self.lemma_key_before(l, j - (b - 1));
        }
    }

    /// The parent of a new step on the edge of kind `k` is the step that holds the value of that
    /// kind that its input token reads.
    pub(super) proof fn lemma_value_parent(&self, l: StepsToLink, j: int, k: int)
        requires
            self.inv(),
            0 <= j < new_steps(self.schema(), l),
            0 <= k < self.schema().values@.len(),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                EdgeId((#[trigger] self.schema().values@[k]).id as nat),
            ) == self.value_step_read_by_new(l, j, k),
    {
        let g = self.schema();
        let e = EdgeId(g.values@[k].id as nat);
        // So the step that holds the value is an earlier one.
        record::lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, g);
        self.lemma_step_graph_after_at(l, j);
        assert(is_value_kind_edge(g, e));
        assert(g.links()[k].edge == e);
        assert(forall|x: int| #[trigger] self.reads_on(l, j, x, e) ==> x == k) by {
            assert(value_edges_ok(g));
            reveal(value_edges_ok);
            assert forall|x: int| #[trigger] self.reads_on(l, j, x, e) implies x == k by {
                assert(g.links()[x] == g.values@[x].link());
                if x != k {
                    assert(two_apart(g.values@[x], g.values@[k]) || two_apart(
                        g.values@[k],
                        g.values@[x],
                    ));
                }
            }
        }
        if self.value_step_read_by_new(l, j, k) is Some {
            assert(self.reads_on(l, j, k, e));
        }
        self.lemma_linked_parent(l, j, e);
        assert(self.linked_parents(l, j).contains_key(e) == exists|x: int| #[trigger]
            self.reads_on(l, j, x, e));
    }

    /// A new step that has no place of its value before it holds an input token that may begin a
    /// piece, or none that a client sent.
    proof fn lemma_whole_line(&self, l: StepsToLink, j: int, ln: StepLine)
        requires
            schema_ok(self.schema()) && self.schema().values@.len() > 0,
            self.before_new(l, j) == 0,
            ln.token == self.new_line(l, j).token && ln.fed == self.new_line(l, j).fed,
        ensures
            ln.token is Some && !ln.fed ==> starts_whole(
                self.schema().links(),
                token_id_in(ln.token->0),
            ),
    {
        if l.take is Input {
            lemma_kinds_apart(self.schema());
            lemma_first_whole(self.schema().links(), self.key_new(l, j)->0);
        }
    }

    /// A new step where a group begins holds an input token that may begin a piece, or none that a
    /// client sent.
    proof fn lemma_begins_whole(&self, l: StepsToLink, j: int)
        requires
            self.inv() && self.schema().values@.len() > 0,
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
            self.before_new(l, j) == 0,
        ensures
            ({
                let ln = line(
                    self.record_after(l).steps,
                    StepId((self.step_graph().steps.len() + j) as nat),
                );
                ln.token is Some && !ln.fed ==> starts_whole(
                    self.schema().links(),
                    token_id_in(ln.token->0),
                )
            }),
    {
        self.lemma_new_line_at(l, j);
        self.lemma_whole_line(
            l,
            j,
            line(self.record_after(l).steps, StepId((self.step_graph().steps.len() + j) as nat)),
        );
    }

    /// No earlier step ends where the group that begins at `s` ends.
    proof fn lemma_begins_alone(&self, s: StepId)
        requires
            self.inv() && self.schema().values@.len() > 0,
            s.0 < self.step_graph().steps.len(),
            ({
                let ln = line(self.known_requests().steps, s);
                ln.token is Some && !ln.fed ==> starts_whole(
                    self.schema().links(),
                    token_id_in(ln.token->0),
                )
            }),
        ensures
            forall|q: StepId|
                q.0 < s.0 ==> (#[trigger] self.step_graph().steps[q.0 as int]).last
                    != self.step_graph().steps[s.0 as int].last,
    {
        assert forall|q: StepId| q.0 < s.0 implies (
        #[trigger] self.step_graph().steps[q.0 as int]).last
            != self.step_graph().steps[s.0 as int].last by {
            self.lemma_group_begins(s, q);
        }
    }

    /// The parents of a new step on the edges of all kinds.
    proof fn lemma_value_parents(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            0 <= j < new_steps(self.schema(), l),
        ensures
            forall|k: int|
                0 <= k < self.schema().values@.len() ==> parent(
                    self.step_graph_after(l),
                    StepId((self.step_graph().steps.len() + j) as nat),
                    EdgeId((#[trigger] self.schema().values@[k]).id as nat),
                ) == self.value_step_read_by_new(l, j, k),
    {
        assert forall|k: int| 0 <= k < self.schema().values@.len() implies parent(
            self.step_graph_after(l),
            StepId((self.step_graph().steps.len() + j) as nat),
            EdgeId((#[trigger] self.schema().values@[k]).id as nat),
        ) == self.value_step_read_by_new(l, j, k) by {
            self.lemma_value_parent(l, j, k);
        }
    }

    /// New step `j` of link `l`, in the session `new` right after the link: on the edge of each
    /// kind it has the step that holds the value that its input token reads, and its group ends as
    /// many steps after it as its key says, inside the link.
    proof fn lemma_linked_edges_and_end(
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
            new.schema() == old.schema() && old.step_graph().steps.len() + j
                < new.step_graph().steps.len(),
            forall|k: int|
                0 <= k < old.schema().values@.len() ==> parent(
                    new.step_graph(),
                    StepId((old.step_graph().steps.len() + j) as nat),
                    EdgeId((#[trigger] old.schema().values@[k]).id as nat),
                ) == old.value_step_read_by_new(l, j, k),
            new.step_graph().steps[old.step_graph().steps.len() + j].last == StepId(
                (old.step_graph().steps.len() + j + old.group_steps_after_new(l, j)) as nat,
            ),
            j + old.group_steps_after_new(l, j) < new_steps(old.schema(), l),
    {
        old.lemma_step_graph_after_at(l, j);
        old.lemma_value_parents(l, j);
        old.lemma_group_step_at(l, j, old.group_steps_after_new(l, j));
    }

    /// The group of new step `j` begins as many steps before it as its key says, inside the link:
    /// the step there has the same last step.
    proof fn lemma_linked_group_begins(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        j: int,
    )
        requires
            old.inv() && old.schema().values@.len() > 0,
            old.live_ok(l),
            shape_ok(old.schema(), l),
            old.inputs_continue_request(l),
            new.linked(old, l, o),
            0 <= j < new_steps(old.schema(), l),
        ensures
            old.before_new(l, j) <= j,
            new.step_graph().steps[old.step_graph().steps.len() + j - old.before_new(l, j)].last
                == new.step_graph().steps[old.step_graph().steps.len() + j].last,
    {
        let b = old.before_new(l, j);
        old.lemma_keys_before(l, j, b);
        old.lemma_step_graph_after_at(l, j);
        old.lemma_step_graph_after_at(l, j - b);
    }

    /// In the session after the link, the step where the group of a new step begins holds an input
    /// token that may begin a piece, or none that a client sent.
    proof fn lemma_linked_begins_whole(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        j: int,
    )
        requires
            old.inv() && old.schema().values@.len() > 0,
            old.live_ok(l),
            shape_ok(old.schema(), l),
            old.inputs_continue_request(l),
            new.linked(old, l, o),
            0 <= j < new_steps(old.schema(), l),
        ensures
            new.schema() == old.schema() && old.before_new(l, j) <= j,
            old.step_graph().steps.len() + j - old.before_new(l, j) < new.step_graph().steps.len(),
            ({
                let ln = line(
                    new.known_requests().steps,
                    StepId((old.step_graph().steps.len() + j - old.before_new(l, j)) as nat),
                );
                ln.token is Some && !ln.fed ==> starts_whole(
                    new.schema().links(),
                    token_id_in(ln.token->0),
                )
            }),
    {
        let b = old.before_new(l, j);
        old.lemma_keys_before(l, j, b);
        old.lemma_step_graph_after_at(l, j - b);
        old.lemma_begins_whole(l, j - b);
    }

    /// **New step `j` of link `l` in the session `new` right after it**: on the edge of each kind
    /// it has the step that holds the value which its input token reads. Its group ends as many
    /// steps after it as its key says, and begins as many before it. No step before the first of
    /// them ends there.
    pub proof fn lemma_linked_step_edges(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        j: int,
    )
        requires
            old.inv() && new.inv() && old.schema().values@.len() > 0,
            old.live_ok(l),
            shape_ok(old.schema(), l),
            old.inputs_continue_request(l),
            new.linked(old, l, o),
            0 <= j < new_steps(old.schema(), l),
        ensures
            new.schema() == old.schema() && old.step_graph().steps.len() + j
                < new.step_graph().steps.len(),
            forall|k: int|
                0 <= k < old.schema().values@.len() ==> parent(
                    new.step_graph(),
                    StepId((old.step_graph().steps.len() + j) as nat),
                    EdgeId((#[trigger] old.schema().values@[k]).id as nat),
                ) == old.value_step_read_by_new(l, j, k),
            new.step_graph().steps[old.step_graph().steps.len() + j].last == StepId(
                (old.step_graph().steps.len() + j + old.group_steps_after_new(l, j)) as nat,
            ),
            old.before_new(l, j) <= j && j + old.group_steps_after_new(l, j) < new_steps(
                old.schema(),
                l,
            ),
            new.step_graph().steps[old.step_graph().steps.len() + j - old.before_new(l, j)].last
                == new.step_graph().steps[old.step_graph().steps.len() + j].last,
            forall|q: StepId|
                q.0 < old.step_graph().steps.len() + j - old.before_new(l, j) ==> (
                #[trigger] new.step_graph().steps[q.0 as int]).last
                    != new.step_graph().steps[old.step_graph().steps.len() + j].last,
    {
        Self::lemma_linked_edges_and_end(old, new, l, o, j);
        Self::lemma_linked_group_begins(old, new, l, o, j);
        Self::lemma_linked_begins_whole(old, new, l, o, j);
        new.lemma_begins_alone(
            StepId((old.step_graph().steps.len() + j - old.before_new(l, j)) as nat),
        );
    }

    /// **What one look at the key of an input token says of its new step**: `token_ids` is the
    /// input of the piece, `x` the four bytes of token `j` of the piece, and `r` what
    /// `StepSchema::value_read_by_key` says of it.
    pub proof fn lemma_row_read(
        &self,
        l: StepsToLink,
        j: int,
        token_ids: Seq<u8>,
        x: u32,
        r: Option<(usize, u32, u32)>,
    )
        requires
            self.inv() && self.schema().values@.len() > 0,
            key_reads_value(self.schema().links(), x as nat, r),
            l.take matches LinkInputs::Input { root, lo, hi } && self.fact_of(*root).input
                == token_ids && 0 <= j && 4 * (lo + j) + 4 <= token_ids.len() && u32_bytes(x)
                == token_ids.subrange(4 * (lo + j), 4 * (lo + j) + 4),
        ensures
            r matches Some((k, n, p)) ==> k < self.schema().values@.len() && p
                < self.schema().values@[k as int].tokens,
            forall|i: int|
                0 <= i < self.schema().values@.len() ==> #[trigger] self.value_step_read_by_new(
                    l,
                    j,
                    i,
                ) == match r {
                    Some((k, n, p)) if k == i => self.holder(k as nat, n as nat),
                    _ => None::<StepId>,
                },
            self.group_steps_after_new(l, j) == match r {
                Some((k, n, p)) if self.schema().values@[k as int].together => (
                self.schema().values@[k as int].tokens - 1 - p) as nat,
                _ => 0,
            },
            self.before_new(l, j) == match r {
                Some((k, n, p)) if self.schema().values@[k as int].together => p as nat,
                _ => 0,
            },
    {
        let (g, vs) = (self.schema(), self.schema().links());
        lemma_byte_key(g, token_ids, l.take->Input_lo + j, x);
        assert(self.key_new(l, j) == Some(x as nat));
        match r {
            None => lemma_plain_around(vs, x as nat),
            Some((k, n, p)) => {
                assert(vs[k as int] == g.values@[k as int].link());
                lemma_kinds_apart(g);
                lemma_is_place(vs, x as nat, k as int);
                lemma_place_around(vs, x as nat, k as int, n as nat, p as nat);
            },
        }
    }

    /// A step that takes in no prompt token reads no value and is computed alone.
    pub proof fn lemma_row_none(&self, l: StepsToLink, j: int)
        requires
            !(l.take is Input),
        ensures
            forall|k: int| #[trigger] self.value_step_read_by_new(l, j, k) is None,
            self.group_steps_after_new(l, j) == 0 && self.before_new(l, j) == 0,
    {
    }

    /// **What a link's input tokens read stays the same when another link is made**: a link adds no
    /// holder of a value, moves no unit and leaves the live steps' facts.
    pub proof fn lemma_reads_stay(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        l2: StepsToLink,
    )
        requires
            old.inv(),
            new.linked(old, l, o),
            old.live_ok(l2),
        ensures
            new.step_in_unit() == old.step_in_unit() && new.schema() == old.schema(),
            forall|j: int, k: int| #[trigger]
                new.value_step_read_by_new(l2, j, k) == old.value_step_read_by_new(l2, j, k),
            forall|j: int| #[trigger]
                new.group_steps_after_new(l2, j) == old.group_steps_after_new(l2, j),
            forall|j: int| #[trigger] new.before_new(l2, j) == old.before_new(l2, j),
    {
        let (t, t2, d2, g) = (
            old.known_requests@,
            old.record_after(l),
            old.step_graph_after(l),
            old.schema(),
        );
        if let LinkInputs::Input { root, .. } = l2.take {
            Self::lemma_fact_kept(old, new, l, o, *root);
        }
        assert forall|j: int| #[trigger] new.key_new(l2, j) == old.key_new(l2, j) by {}
        lemma_push_all_lines(t, d2, input_edge(g)->Some_0, old.news(l));
        assert(t.steps =~= t2.steps.subrange(0, t.steps.len() as int));
        assert forall|i: int| t.steps.len() <= i < t2.steps.len() implies (
        #[trigger] t2.steps[i]).value is None by {
            assert(t2.steps[t.steps.len() + (i - t.steps.len())].value == old.news(l)[i
                - t.steps.len()].value);
        }
        assert forall|k: nat, n: nat| #[trigger] new.holder(k, n) == old.holder(k, n) by {
            lemma_holder_later(t.steps, t2.steps, k, n);
        }
        assert forall|j: int, k: int| #[trigger]
            new.value_step_read_by_new(l2, j, k) == old.value_step_read_by_new(l2, j, k) by {
            assert(new.key_new(l2, j) == old.key_new(l2, j));
        }
        assert forall|j: int| #[trigger]
            new.group_steps_after_new(l2, j) == old.group_steps_after_new(l2, j) by {
            assert(new.key_new(l2, j) == old.key_new(l2, j));
        }
        assert forall|j: int| #[trigger] new.before_new(l2, j) == old.before_new(l2, j) by {
            assert(new.key_new(l2, j) == old.key_new(l2, j));
        }
    }

    /// **What a link's input tokens read does not depend on when their tokens become known**: a
    /// link that stands in the place of another reads what that one reads.
    pub proof fn lemma_reads_late(&self, a: StepsToLink, b: StepsToLink)
        requires
            same_place(self.schema(), a, b),
        ensures
            forall|j: int, k: int| #[trigger]
                self.value_step_read_by_new(b, j, k) == self.value_step_read_by_new(a, j, k),
            forall|j: int| #[trigger]
                self.group_steps_after_new(b, j) == self.group_steps_after_new(a, j),
            forall|j: int| #[trigger] self.before_new(b, j) == self.before_new(a, j),
    {
        reveal(same_place);
        if let (LinkInputs::Input { root, .. }, LinkInputs::Input { root: r, .. }) = (
            a.take,
            b.take,
        ) {
            self.lemma_same_place(*r, *root);
        }
        assert forall|j: int| #[trigger] self.key_new(b, j) == self.key_new(a, j) by {}
        assert forall|j: int, k: int| #[trigger]
            self.value_step_read_by_new(b, j, k) == self.value_step_read_by_new(a, j, k) by {
            assert(self.key_new(b, j) == self.key_new(a, j));
        }
        assert forall|j: int| #[trigger]
            self.group_steps_after_new(b, j) == self.group_steps_after_new(a, j) by {
            assert(self.key_new(b, j) == self.key_new(a, j));
        }
        assert forall|j: int| #[trigger] self.before_new(b, j) == self.before_new(a, j) by {
            assert(self.key_new(b, j) == self.key_new(a, j));
        }
    }
}

} // verus!
