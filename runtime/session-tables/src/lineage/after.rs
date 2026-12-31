//! What a link does to the step graph: each new step's parents, its chain on the input edge and its
//! kept edges, and the session's invariant after the link.
use super::Lineage;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::chain::*;
#[cfg(verus_keep_ghost)]
use super::record::*;
#[cfg(verus_keep_ghost)]
use super::*;

verus! {

impl Lineage {
    /// Every parent of a new step is an earlier step.
    pub(super) proof fn lemma_parents_after(&self, l: StepsToLink, j: int, k: nat, e: EdgeId)
        requires
            0 <= j,
            k <= l.parents@.len(),
            forall|x: int|
                0 <= x < l.parents@.len() ==> (self.fact_of(
                    #[trigger] l.parent(x),
                ).step matches Some(s) ==> s.0 < self.step_graph().steps.len()),
            self.parents_after(l, j, k).contains_key(e),
        ensures
            self.parents_after(l, j, k)[e].0 < self.step_graph().steps.len() + j,
        decreases k,
    {
        if k > 0 {
            let p = l.parents@[k - 1];
            let last = j > 0 && self.schema().edges@[k - 1].chains || self.fact_of(
                l.parent(k - 1),
            ).step is Some;
            if e != EdgeId(p.0 as nat) || !last {
                self.lemma_parents_after(l, j, (k - 1) as nat, e);
            }
        }
    }

    /// A link only appends to the step graph.
    pub proof fn lemma_linked_grows(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            new.linked(old, l, o),
        ensures
            old.step_graph().steps.is_prefix_of(new.step_graph().steps),
            new.schema() == old.schema(),
            new.next_req() == old.next_req(),
            new.learned() == old.learned(),
    {
        assert(old.step_graph_after(l).steps.subrange(0, old.step_graph().steps.len() as int)
            =~= old.step_graph().steps);
    }

    /// The last new step of a link: its number, its request and its chain, which is the parent's
    /// and then the new steps.
    pub proof fn lemma_linked_last(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            old.inv(),
            new.linked(old, l, o),
            shape_ok(old.schema(), l),
            new_steps(old.schema(), l) == 1
                || old.schema().edges@[old.schema().input as int].chains,
        ensures
            o.len() >= 1,
            new.fact(o.last()) matches Some(f) && f.step == Some(
                StepId((old.step_graph().steps.len() + new_steps(old.schema(), l) - 1) as nat),
            ) && f.req == old.taker(l) && f.chain =~= old.fact_of(
                l.parent(old.input_parent_index(l)),
            ).chain + Seq::new(
                new_steps(old.schema(), l),
                |j: int| StepId((old.step_graph().steps.len() + j) as nat),
            ),
    {
        assert(new.fact(o[o.len() - 1]) == Some(old.fact_after(l, old.marked(l, o.len() - 1))));
    }

    /// Each token of a link names a live step.
    pub proof fn lemma_linked_live(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        i: int,
    )
        requires
            new.linked(old, l, o),
            0 <= i < o.len(),
        ensures
            new.fact(o[i]) is Some,
    {
    }

    /// A link adds its steps to the step graph and no others.
    pub proof fn lemma_linked_len(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            new.linked(old, l, o),
        ensures
            new.step_graph().steps.len() == old.step_graph().steps.len() + new_steps(
                old.schema(),
                l,
            ),
    {
    }

    /// A live step keeps its facts when others are linked.
    pub proof fn lemma_fact_kept(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        t: StepHandle,
    )
        requires
            new.linked(old, l, o),
            old.fact(t) is Some,
        ensures
            new.fact(t) == old.fact(t),
            new.is_claimed(t) == old.is_claimed(t),
    {
        assert(new.keeps(old, t));
    }

    /// A live step also keeps its facts in a change that keeps every step, such as registering a
    /// request.
    pub proof fn lemma_all_kept(old: Lineage, new: Lineage, t: StepHandle)
        requires
            new.all_steps_unchanged(old),
            old.fact(t) is Some,
        ensures
            new.keeps(old, t),
    {
    }

    /// A link that fits the graph has one parent on the input edge. If it takes in input or
    /// delivered tokens, there is at least one.
    pub proof fn lemma_fits(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
        ensures
            0 <= self.input_parent_index(l) < l.parents@.len(),
            l.parents@.len() == self.schema().edges@.len(),
            l.parents@[self.input_parent_index(l)].1@.len() == 1,
            l.take matches LinkInputs::Input { root, lo, hi } ==> lo < hi,
            l.take matches LinkInputs::Delivered { root, lo, hi } ==> lo < hi,
            crate::lineage::schema_ok(self.schema()),
    {
    }

    /// A fed link has the bytes of all its tokens.
    pub proof fn lemma_fed_in(&self, l: StepsToLink)
        requires
            self.inputs_continue_request(l),
        ensures
            l.take matches LinkInputs::Fed { token_count: rows, token_id } ==> fed_bytes(
                self.schema().filler(),
                token_id,
            ).len() == rows * self.schema().input_form.width,
    {
    }

    /// The tokens that a later run takes in are among the delivered tokens of its live root.
    pub proof fn lemma_delivered_in(&self, l: StepsToLink)
        requires
            self.live_ok(l),
            self.inputs_continue_request(l),
        ensures
            l.take matches LinkInputs::Delivered { root, lo, hi } ==> {
                &&& self.fact(*root) matches Some(f) && f.step is None && self.fact_of(*root) == f
                &&& hi * self.width() <= self.fact_of(*root).delivered.len()
                &&& shape_ok(self.schema(), l) ==> lo < hi
            },
    {
        reveal(Lineage::delivered_tokens_next);
    }

    /// The input tokens that an input link takes in are of a live root's input.
    pub proof fn lemma_input_in(&self, l: StepsToLink)
        requires
            self.live_ok(l),
            self.inputs_continue_request(l),
        ensures
            l.take matches LinkInputs::Input { root, lo, hi } ==> {
                &&& self.fact(*root) matches Some(f) && f.step is None && self.fact_of(*root) == f
                &&& hi * self.width() <= self.fact_of(*root).input.len()
            },
    {
    }

    /// The request whose last input token a link takes in stays the same when another link is made.
    pub proof fn lemma_takes_last_kept(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        l2: StepsToLink,
    )
        requires
            new.linked(old, l, o),
            old.live_ok(l2),
            old.inputs_continue_request(l2),
        ensures
            new.completed_input_request(l2) == old.completed_input_request(l2),
    {
        old.lemma_input_in(l2);
        if let LinkInputs::Input { root, lo, hi } = l2.take {
            Self::lemma_fact_kept(old, new, l, o, *root);
        }
    }

    /// A request whose last input token a link may take in has no last input step yet.
    pub proof fn lemma_last_open(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
            self.live_ok(l),
            self.inputs_continue_request(l),
        ensures
            self.completed_input_request(l) matches Some(q) ==> self.requests().reqs.contains_key(q)
                && self.requests().reqs[q].last is None,
    {
        if l.take is Input {
            self.lemma_fits(l);
            self.lemma_input_end(l, 0);
        }
    }

    /// A link's parents are live.
    pub proof fn lemma_parent_live(&self, l: StepsToLink, k: int)
        requires
            self.live_ok(l),
            0 <= k < l.parents@.len(),
        ensures
            self.fact(l.parent(k)) is Some,
            self.fact_of(l.parent(k)) == self.fact(l.parent(k))->0,
    {
    }

    /// A root has no chain, and took in no token.
    pub proof fn lemma_root_chain(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is None,
        ensures
            self.fact(t)->0.chain == Seq::<StepId>::empty(),
            self.fact(t)->0.token_ids == Some(Seq::<u8>::empty()),
    {
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
    }

    /// **An input link that takes in all of its request's input, from its first token, leaves at
    /// its last token a step whose chain is the link's new steps**, and whose chain took in the
    /// client's input tokens, all of them.
    pub proof fn lemma_linked_input(old: Lineage, new: Lineage, l: StepsToLink, o: Seq<StepHandle>)
        requires
            old.inv(),
            shape_ok(old.schema(), l),
            old.live_ok(l),
            old.inputs_continue_request(l),
            new.linked(old, l, o),
            l.take matches LinkInputs::Input { root, lo, hi } && lo == 0 && hi * old.width()
                == old.fact_of(*root).input.len(),
        ensures
            ({
                let f = new.fact_of(o.last());
                &&& new.fact(o.last()) is Some
                &&& f.step is Some && f.req == old.taker(l)
                &&& f.token_ids is Some && f.fed is None && f.input_done
                &&& f.chain == Seq::new(
                    new_steps(old.schema(), l),
                    |i: int| StepId((old.step_graph().steps.len() + i) as nat),
                )
            }),
    {
        if let LinkInputs::Input { root, lo, hi } = l.take {
            assert(new.fact(o[o.len() - 1]) == Some(old.fact_after(l, old.marked(l, o.len() - 1))));
            old.lemma_fits(l);
            Lineage::lemma_linked_last(old, new, l, o);
            let p = l.parent(old.input_parent_index(l));
            assert(old.fact(p) is Some);
            assert(old.fact_of(*root).input.subrange(0, lo * old.width()) =~= Seq::<u8>::empty());
            old.lemma_root_has_no_tokens(p);
            assert(new.fact_of(o.last()).chain =~= Seq::new(
                new_steps(old.schema(), l),
                |i: int| StepId((old.step_graph().steps.len() + i) as nat),
            ));
        }
    }

    /// A link's parents still are where the graph's edges ask, when they keep their facts and the
    /// step graph only grows.
    proof fn lemma_parents_kept(old: Lineage, new: Lineage, l2: StepsToLink)
        requires
            old.inv(),
            old.parents_ok(l2),
            shape_ok(old.schema(), l2),
            old.live_ok(l2),
            0 <= old.input_parent_index(l2) < l2.parents@.len(),
            new.schema() == old.schema(),
            old.step_graph().steps.is_prefix_of(new.step_graph().steps),
            forall|k: int|
                0 <= k < l2.parents@.len() ==> new.fact_of(#[trigger] l2.parent(k)) == old.fact_of(
                    l2.parent(k),
                ),
            l2.take matches LinkInputs::Input { root, lo, hi } ==> new.fact(*root) == old.fact(
                *root,
            ),
            forall|k: int| 0 <= k < l2.parents@.len() ==> old.fact(#[trigger] l2.parent(k)) is Some,
        ensures
            new.parents_ok(l2),
    {
        let g = old.schema();
        assert(new.taker(l2) == old.taker(l2));
        if l2.take is Parent {
            Self::lemma_goes_on_kept(old, new, l2);
            Self::lemma_feed_at_root_kept(old, new, l2);
        }
        if l2.take is Parent && g.chain < l2.parents@.len() {
            if let Some(p) = old.fact_of(l2.parent(g.chain as int)).step {
                let t = l2.parent(g.chain as int);
                assert(old.fact(t) is Some);
                old.lemma_step_in_run(t);
                assert forall|k: int|
                    0 <= k < l2.parents@.len() && #[trigger] kept_edge(g, k) implies parent(
                    new.step_graph(),
                    p,
                    edge(g, k),
                ) == parent(old.step_graph(), p, edge(g, k)) by {
                    lemma_parent_prefix(old.step_graph(), new.step_graph(), p, edge(g, k));
                }
            }
        }
    }

    /// A link that fits the graph has a parent on the input edge.
    proof fn lemma_ip_in(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
        ensures
            0 <= self.input_parent_index(l) < l.parents@.len(),
    {
        Lineage::lemma_shape(self.schema(), l);
    }

    /// The tokens a link takes in are still ones it may take in when its parents and root keep
    /// their facts, unless its request's last input step was linked meanwhile.
    proof fn lemma_token_ids_kept(old: Lineage, new: Lineage, l2: StepsToLink)
        requires
            shape_ok(old.schema(), l2),
            0 <= old.input_parent_index(l2) < l2.parents@.len(),
            old.inputs_continue_request(l2),
            new.schema() == old.schema(),
            forall|k: int|
                0 <= k < l2.parents@.len() ==> new.fact(#[trigger] l2.parent(k)) == old.fact(
                    l2.parent(k),
                ),
            l2.take matches LinkInputs::Input { root, lo, hi } ==> new.fact(*root) == old.fact(
                *root,
            ),
            l2.take matches LinkInputs::Delivered { root, lo, hi } ==> new.fact(*root) == old.fact(
                *root,
            ),
            l2.take matches LinkInputs::Input { root, lo, hi } ==> (hi * old.width() == old.fact_of(
                *root,
            ).input.len() ==> new.known_requests().reqs[old.fact_of(*root).req].last is None),
            forall|k: nat, n: nat|
                old.holder(k, n) is Some ==> (#[trigger] new.holder(k, n)) is Some,
        ensures
            new.inputs_continue_request(l2),
    {
        assert forall|k: int| 0 <= k < l2.parents@.len() implies new.fact_of(
            #[trigger] l2.parent(k),
        ) == old.fact_of(l2.parent(k)) by {
            assert(new.fact(l2.parent(k)) == old.fact(l2.parent(k)));
        }
        Lineage::lemma_shape(old.schema(), l2);
        let ip = old.input_parent_index(l2);
        assert(new.fact_of(l2.parent(ip)) == old.fact_of(l2.parent(ip)));
        if l2.take is Input {
            Self::lemma_ready_kept(old, new, l2, l2);
        }
        if !(l2.take is Input) {
            let k = choose|k: int|
                0 <= k < l2.parents@.len() && old.fact_of(#[trigger] l2.parent(k)).input_done;
            assert(new.fact_of(l2.parent(k)).input_done);
            assert(new.fact_of(l2.parent(0)) == old.fact_of(l2.parent(0)));
        }
    }

    /// **A link that may be made may still be made after another one**, with the same parents,
    /// unless the other one took in the last input token that it takes in.
    pub proof fn lemma_link_kept(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        l2: StepsToLink,
    )
        requires
            old.inv(),
            new.linked(old, l, o),
            shape_ok(old.schema(), l2),
            old.live_ok(l2),
            old.inputs_continue_request(l2),
            old.parents_ok(l2),
            old.completed_input_request(l2) matches Some(q) ==> new.requests().reqs[q].last is None,
        ensures
            new.schema() == old.schema(),
            new.live_ok(l2),
            new.inputs_continue_request(l2),
            new.parents_ok(l2),
            new.taker(l2) == old.taker(l2),
            new.fact_of(l2.parent(new.input_parent_index(l2))) == old.fact_of(
                l2.parent(old.input_parent_index(l2)),
            ),
            new.fact_of(l2.parent(old.schema().rule.across as int)) == old.fact_of(
                l2.parent(old.schema().rule.across as int),
            ),
    {
        let g = old.schema();
        Self::lemma_linked_grows(old, new, l, o);
        assert forall|k: int| 0 <= k < l2.parents@.len() implies new.fact(#[trigger] l2.parent(k))
            == old.fact(l2.parent(k)) by {
            Self::lemma_fact_kept(old, new, l, o, l2.parent(k));
        }
        if let LinkInputs::Input { root, lo, hi } = l2.take {
            Self::lemma_fact_kept(old, new, l, o, *root);
        }
        if let LinkInputs::Delivered { root, lo, hi } = l2.take {
            Self::lemma_fact_kept(old, new, l, o, *root);
        }
        old.lemma_ip_in(l2);
        Self::lemma_linked_holders(old, new, l, o);
        Self::lemma_token_ids_kept(old, new, l2);
        assert forall|k: int| 0 <= k < l2.parents@.len() implies new.fact_of(
            #[trigger] l2.parent(k),
        ) == old.fact_of(l2.parent(k)) by {
            assert(new.fact(l2.parent(k)) == old.fact(l2.parent(k)));
        }
        Self::lemma_parents_kept(old, new, l2);
    }

    /// Appending the steps of a link that may be made keeps the step graph well formed: a piece of
    /// a prompt ends where a group does (`values_ready`).
    pub(super) proof fn lemma_step_graph_after(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
        ensures
            step_graph_wf(self.step_graph_after(l)),
            self.step_graph_after(l).steps.len() == self.step_graph().steps.len() + new_steps(
                self.schema(),
                l,
            ),
    {
        let base = self.step_graph().steps.len();
        let after = self.step_graph_after(l);
        assert forall|x: int| 0 <= x < l.parents@.len() implies (self.fact_of(
            #[trigger] l.parent(x),
        ).step matches Some(s) ==> s.0 < base) by {
            let t = l.parent(x);
            assert(self.fact(t) is Some);
            assert(self.slots@[t.slot as int].step is Some);
        }
        self.lemma_load(StepId(0));
        lemma_load_no_value(self.schema());
        lemma_record_len(self.slots@, self.known_requests(), self.step_graph(), self.schema());
        assert forall|i: int, e: EdgeId|
            0 <= i < after.steps.len() && #[trigger] after.steps[i].parents.contains_key(
                e,
            ) implies after.steps[i].parents[e].0 < i by {
            if i < base {
                assert(after.steps[i] == self.step_graph().steps[i]);
            } else {
                self.lemma_linked_parent(l, i - base, e);
                if e != EdgeId(self.schema().load_edge as nat) && !is_value_kind_edge(
                    self.schema(),
                    e,
                ) {
                    self.lemma_parents_after(l, i - base, l.parents@.len(), e);
                }
            }
        }
        self.lemma_load_after(l);
        if self.schema().values@.len() == 0 {
            self.lemma_steps_alone();
            self.lemma_no_value_linked(l);
            lemma_lone_wf(after);
        } else {
            self.lemma_link_groups(l);
        }
    }

    /// The parent of new step `j` on the input edge, over the first `k` edges: none before the
    /// input edge; then the step before it when the input edge chains inside the link, else the
    /// link's parent there (none at a root).
    pub(super) proof fn lemma_input_parent(&self, l: StepsToLink, j: int, k: nat)
        requires
            shape_ok(self.schema(), l),
            input_edge(self.schema()) is Some,
            0 <= j,
            k <= l.parents@.len(),
        ensures
            ({
                let g = self.schema();
                let e = input_edge(g)->Some_0;
                let pa = self.parents_after(l, j, k);
                &&& k <= g.input ==> !pa.contains_key(e)
                &&& k > g.input ==> if j > 0 && g.edges@[g.input as int].chains {
                    pa.contains_key(e) && pa[e] == StepId(
                        (self.step_graph().steps.len() + j - 1) as nat,
                    )
                } else {
                    match self.fact_of(l.parent(g.input as int)).step {
                        Some(p) => pa.contains_key(e) && pa[e] == p,
                        None => !pa.contains_key(e),
                    }
                }
            }),
        decreases k,
    {
        if k > 0 {
            self.lemma_input_parent(l, j, (k - 1) as nat);
            let g = self.schema();
            assert(l.parents@[k - 1].0 == g.edges@[k - 1].id);
            if k - 1 != g.input {
                assert(g.edges@[k - 1].id != g.edges@[g.input as int].id);
            }
        }
    }

    /// New step `j`'s parent on edge `kk`, over the first `k` edges, when no two edges share an id.
    pub(super) proof fn lemma_edge_parent(&self, l: StepsToLink, j: int, kk: int, k: nat)
        requires
            shape_ok(self.schema(), l),
            ids_unique(self.schema()),
            0 <= j,
            0 <= kk < l.parents@.len(),
            k <= l.parents@.len(),
        ensures
            ({
                let g = self.schema();
                let e = edge(g, kk);
                let pa = self.parents_after(l, j, k);
                &&& k <= kk ==> !pa.contains_key(e)
                &&& k > kk ==> if j > 0 && g.edges@[kk].chains {
                    pa.contains_key(e) && pa[e] == StepId(
                        (self.step_graph().steps.len() + j - 1) as nat,
                    )
                } else {
                    match self.fact_of(l.parent(kk)).step {
                        Some(p) => pa.contains_key(e) && pa[e] == p,
                        None => !pa.contains_key(e),
                    }
                }
            }),
        decreases k,
    {
        if k > 0 {
            self.lemma_edge_parent(l, j, kk, (k - 1) as nat);
            let g = self.schema();
            assert(l.parents@[k - 1].0 == g.edges@[k - 1].id);
            if k - 1 != kk {
                assert(g.edges@[k - 1].id != g.edges@[kk].id);
            }
        }
    }

    /// New step `j`'s parent on edge `kk`, read off the step graph after `l`.
    pub(super) proof fn lemma_new_parent_at(&self, l: StepsToLink, j: int, kk: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            ids_unique(self.schema()),
            0 <= j < new_steps(self.schema(), l),
            0 <= kk < l.parents@.len(),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                edge(self.schema(), kk),
            ) == (if j > 0 && self.schema().edges@[kk].chains {
                Some(StepId((self.step_graph().steps.len() + j - 1) as nat))
            } else {
                self.fact_of(l.parent(kk)).step
            }),
    {
        self.lemma_step_graph_after_at(l, j);
        lemma_edge_no_value(self.schema(), kk);
        self.lemma_edge_parent(l, j, kk, l.parents@.len());
        let t = l.parent(kk);
        assert(self.fact(t) is Some);
        let r = self.slots@[t.slot as int].step->0;
        assert(self.live_step_ok(r));
    }

    /// The step graph after `l`: the old steps, then new step `j` with its parents.
    pub(super) proof fn lemma_step_graph_after_at(&self, l: StepsToLink, j: int)
        requires
            0 <= j < new_steps(self.schema(), l),
        ensures
            self.step_graph_after(l).steps.len() == self.step_graph().steps.len() + new_steps(
                self.schema(),
                l,
            ),
            self.step_graph_after(l).steps[self.step_graph().steps.len() + j].parents
                == self.linked_parents(l, j),
            self.step_graph_after(l).steps[self.step_graph().steps.len() + j].last == StepId(
                (self.step_graph().steps.len() + j + self.group_steps_after_new(l, j)) as nat,
            ),
            forall|e: EdgeId|
                !#[trigger] is_value_kind_edge(self.schema(), e) ==> self.linked_parents(
                    l,
                    j,
                ).contains_key(e) == self.parents_after(l, j, l.parents@.len()).insert(
                    EdgeId(self.schema().load_edge as nat),
                    StepId(0),
                ).contains_key(e) && (self.linked_parents(l, j).contains_key(e)
                    ==> self.linked_parents(l, j)[e] == self.parents_after(
                    l,
                    j,
                    l.parents@.len(),
                ).insert(EdgeId(self.schema().load_edge as nat), StepId(0))[e]),
            self.step_graph_after(l).steps[self.step_graph().steps.len() + j].stage
                == self.stage_after(l, j),
            forall|i: int|
                0 <= i < self.step_graph().steps.len() ==> #[trigger] self.step_graph_after(
                    l,
                ).steps[i] == self.step_graph().steps[i],
    {
        assert forall|e: EdgeId|
            !#[trigger] is_value_kind_edge(self.schema(), e) implies self.linked_parents(
            l,
            j,
        ).contains_key(e) == self.parents_after(l, j, l.parents@.len()).insert(
            EdgeId(self.schema().load_edge as nat),
            StepId(0),
        ).contains_key(e) && (self.linked_parents(l, j).contains_key(e) ==> self.linked_parents(
            l,
            j,
        )[e] == self.parents_after(l, j, l.parents@.len()).insert(
            EdgeId(self.schema().load_edge as nat),
            StepId(0),
        )[e]) by {
            self.lemma_linked_parent(l, j, e);
        }
    }

    /// The parent of a live link on the input edge meets `input_parent_ok`, by the invariant of the
    /// live steps.
    pub(super) proof fn lemma_input_parent_ok(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            input_edge(self.schema()) is Some,
        ensures
            self.input_parent_ok(l),
    {
        let t = l.parent(self.schema().input as int);
        assert(self.fact(t) is Some);
        let r = self.slots@[t.slot as int].step->0;
        assert(self.live_step_ok(r));
    }

    /// New step `j`'s parent on the input edge: the step before it when the input edge chains
    /// inside the link, else the link's parent there (none at a root).
    pub(super) proof fn lemma_new_input_parent(&self, l: StepsToLink, j: int)
        requires
            shape_ok(self.schema(), l),
            input_edge(self.schema()) is Some,
            load_apart(self.schema()) && value_edges_ok(self.schema()),
            0 <= j < new_steps(self.schema(), l),
            self.input_parent_ok(l),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                input_edge(self.schema())->Some_0,
            ) == (if j > 0 && self.schema().edges@[self.schema().input as int].chains {
                Some(StepId((self.step_graph().steps.len() + j - 1) as nat))
            } else {
                self.fact_of(l.parent(self.schema().input as int)).step
            }),
    {
        let g = self.schema();
        let e = input_edge(g)->Some_0;
        self.lemma_step_graph_after_at(l, j);
        lemma_edge_no_value(g, g.input as int);
        self.lemma_input_parent(l, j, l.parents@.len());
        assert(g.edges@[g.input as int].id != g.load_edge);
        let pa = self.parents_after(l, j, l.parents@.len());
        let ps = self.step_graph_after(l).steps[self.step_graph().steps.len() + j].parents;
        assert(ps.contains_key(e) == pa.contains_key(e));
        assert(pa.contains_key(e) ==> ps[e] == pa[e]);
    }

    /// **New step `j`'s chain lists the steps before it on the input edge.**
    pub(super) proof fn lemma_new_chain(&self, l: StepsToLink, j: int)
        requires
            shape_ok(self.schema(), l),
            input_edge(self.schema()) is Some,
            load_apart(self.schema()) && value_edges_ok(self.schema()),
            0 <= j < new_steps(self.schema(), l),
            self.input_parent_ok(l),
        ensures
            is_chain_to(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                input_edge(self.schema())->Some_0,
                self.chain_after(l, j),
            ),
        decreases j,
    {
        let g = self.schema();
        if j > 0 && g.edges@[g.input as int].chains {
            self.lemma_new_chain(l, j - 1);
            self.lemma_new_chain_next(l, j);
        } else {
            self.lemma_new_chain_start(l, j);
        }
    }

    /// New step `j` inside a link whose input edge chains: the step before's chain, then `j`.
    proof fn lemma_new_chain_next(&self, l: StepsToLink, j: int)
        requires
            shape_ok(self.schema(), l),
            input_edge(self.schema()) is Some,
            load_apart(self.schema()) && value_edges_ok(self.schema()),
            0 < j < new_steps(self.schema(), l),
            self.schema().edges@[self.schema().input as int].chains,
            self.input_parent_ok(l),
            is_chain_to(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j - 1) as nat),
                input_edge(self.schema())->Some_0,
                self.chain_after(l, j - 1),
            ),
        ensures
            is_chain_to(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                input_edge(self.schema())->Some_0,
                self.chain_after(l, j),
            ),
    {
        let e = input_edge(self.schema())->Some_0;
        let base = self.step_graph().steps.len();
        let s = StepId((base + j) as nat);
        self.lemma_new_input_parent(l, j);
        let c0 = self.chain_after(l, j - 1);
        assert(self.chain_after(l, j) =~= c0.push(s));
        lemma_chain_parent(self.step_graph_after(l), s, e, StepId((base + j - 1) as nat), c0);
    }

    /// The first new step of a link, or any step of one whose input edge does not chain: the link's
    /// input-edge parent's chain, then the step.
    proof fn lemma_new_chain_start(&self, l: StepsToLink, j: int)
        requires
            shape_ok(self.schema(), l),
            input_edge(self.schema()) is Some,
            load_apart(self.schema()) && value_edges_ok(self.schema()),
            0 <= j < new_steps(self.schema(), l),
            !(j > 0 && self.schema().edges@[self.schema().input as int].chains),
            self.input_parent_ok(l),
        ensures
            is_chain_to(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                input_edge(self.schema())->Some_0,
                self.chain_after(l, j),
            ),
    {
        let g = self.schema();
        let e = input_edge(g)->Some_0;
        let base = self.step_graph().steps.len();
        let d1 = self.step_graph_after(l);
        let s = StepId((base + j) as nat);
        self.lemma_new_input_parent(l, j);
        let t = l.parent(g.input as int);
        let pc = self.fact_of(t).chain;
        assert(self.chain_after(l, j) =~= pc.push(s));
        match self.fact_of(t).step {
            Some(p) => {
                lemma_chain_prefix(self.step_graph(), d1, p, e, pc);
                lemma_chain_parent(d1, s, e, p, pc);
            },
            None => {
                assert(pc == Seq::<StepId>::empty());
                lemma_chain_first(d1, s, e);
            },
        }
    }

    /// New step `j` keeps, on kept edge `k`, its predecessor's parent there.
    spec fn kept_new_at(&self, l: StepsToLink, j: int, k: int) -> bool {
        let d1 = self.step_graph_after(l);
        let s = StepId((self.step_graph().steps.len() + j) as nat);
        parent(d1, s, edge(self.schema(), self.schema().chain as int)) matches Some(p) ==> parent(
            d1,
            s,
            edge(self.schema(), k),
        ) == parent(d1, p, edge(self.schema(), k))
    }

    /// New step `j` keeps, on each kept edge, its predecessor's parent there.
    pub(super) proof fn lemma_kept_new(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            forall|k: int|
                0 <= k < self.schema().edges@.len() && #[trigger] kept_edge(self.schema(), k) ==> (
                parent(
                    self.step_graph_after(l),
                    StepId((self.step_graph().steps.len() + j) as nat),
                    edge(self.schema(), self.schema().chain as int),
                ) matches Some(p) ==> parent(
                    self.step_graph_after(l),
                    StepId((self.step_graph().steps.len() + j) as nat),
                    edge(self.schema(), k),
                ) == parent(self.step_graph_after(l), p, edge(self.schema(), k))),
    {
        assert forall|k: int|
            0 <= k < self.schema().edges@.len() && #[trigger] kept_edge(
                self.schema(),
                k,
            ) implies self.kept_new_at(l, j, k) by {
            let g = self.schema();
            let c = g.chain as int;
            if j > 0 && g.edges@[c].chains {
                self.lemma_kept_chained(l, j, k);
            } else if !(l.take is Parent) {
                self.lemma_kept_rows(l, j, k);
            } else {
                self.lemma_kept_parent(l, j, k);
            }
        }
    }

    /// Inside a link whose chain edge chains, new step `j` has the step before it as predecessor,
    /// and both have the link's parent on the kept edge.
    proof fn lemma_kept_chained(&self, l: StepsToLink, j: int, k: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            0 < j < new_steps(self.schema(), l),
            0 <= k < self.schema().edges@.len(),
            kept_edge(self.schema(), k),
            self.schema().edges@[self.schema().chain as int].chains,
        ensures
            self.kept_new_at(l, j, k),
    {
        let g = self.schema();
        let c = g.chain as int;
        self.lemma_new_parent_at(l, j, c);
        self.lemma_new_parent_at(l, j, k);
        assert(!g.edges@[k].chains);
        self.lemma_new_parent_at(l, j - 1, k);
    }

    /// A link that takes in tokens has its request's root on the chain edge (not its input edge
    /// here), so its first step has no predecessor.
    proof fn lemma_kept_rows(&self, l: StepsToLink, j: int, k: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            0 <= j < new_steps(self.schema(), l),
            0 <= k < self.schema().edges@.len(),
            kept_edge(self.schema(), k),
            !(j > 0 && self.schema().edges@[self.schema().chain as int].chains),
            !(l.take is Parent),
        ensures
            self.kept_new_at(l, j, k),
    {
        let g = self.schema();
        let c = g.chain as int;
        self.lemma_new_parent_at(l, j, c);
        assert(c != g.input);
        assert(self.other_parent_ok(l, l.parent(c), c));
        assert(self.fact_of(l.parent(c)).step is None);
    }

    /// A link that takes in nothing has, on the kept edge, the parent its predecessor has there.
    proof fn lemma_kept_parent(&self, l: StepsToLink, j: int, k: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            0 <= j < new_steps(self.schema(), l),
            0 <= k < self.schema().edges@.len(),
            kept_edge(self.schema(), k),
            !(j > 0 && self.schema().edges@[self.schema().chain as int].chains),
            l.take is Parent,
        ensures
            self.kept_new_at(l, j, k),
    {
        let g = self.schema();
        let c = g.chain as int;
        let d1 = self.step_graph_after(l);
        self.lemma_new_parent_at(l, j, c);
        self.lemma_new_parent_at(l, j, k);
        assert(new_steps(g, l) == 1);
        if let Some(p0) = self.fact_of(l.parent(c)).step {
            let t = l.parent(c);
            assert(self.fact(t) is Some);
            let r = self.slots@[t.slot as int].step->0;
            assert(self.live_step_ok(r));
            self.lemma_step_graph_after_at(l, 0);
            lemma_parent_prefix(self.step_graph(), d1, p0, edge(g, k));
        }
    }

    /// The step graph after `l` keeps every kept parent.
    pub(super) proof fn lemma_kept_after(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
        ensures
            kept_ok(self.step_graph_after(l), self.schema()),
    {
        let g = self.schema();
        let d0 = self.step_graph();
        let d1 = self.step_graph_after(l);
        let base = d0.steps.len();
        Lineage::lemma_shape(g, l);
        self.lemma_step_graph_after_at(l, 0);
        assert forall|i: int| 0 <= i < base implies d1.steps[i] == d0.steps[i] by {}
        assert forall|i: int, k: int|
            #![trigger d1.steps[i], kept_edge(g, k)]
            0 <= i < d1.steps.len() && 0 <= k < g.edges@.len() && kept_edge(g, k) implies (parent(
            d1,
            StepId(i as nat),
            edge(g, g.chain as int),
        ) matches Some(p) ==> parent(d1, StepId(i as nat), edge(g, k)) == parent(
            d1,
            p,
            edge(g, k),
        )) by {
            if i < base {
                assert(d0.steps[i] == d1.steps[i]);
                lemma_parent_prefix(d0, d1, StepId(i as nat), edge(g, g.chain as int));
                lemma_parent_prefix(d0, d1, StepId(i as nat), edge(g, k));
                if let Some(p) = parent(d0, StepId(i as nat), edge(g, g.chain as int)) {
                    lemma_parent_prefix(d0, d1, p, edge(g, k));
                }
            } else {
                self.lemma_kept_new(l, i - base);
                assert(StepId(i as nat) == StepId((base + (i - base)) as nat));
            }
        }
    }

    /// The session with the steps of `l` appended keeps its invariant, and the live steps that the
    /// link makes are right in it.
    pub(super) proof fn lemma_link_inv(&self, mid: Lineage, l: StepsToLink, steps: Seq<LiveStep>)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            self.inputs_continue_request(l),
            mid.slots == self.slots,
            mid.known_requests@ == self.record_after(l) && mid.given@ == self.given_after(l),
            mid.claimed == self.claimed,
            mid.free == self.free,
            mid.table == self.table,
            mid.valued == self.valued && mid.known == self.known && mid.aux_inputs
                == self.aux_inputs,
            mid.schema == self.schema,
            mid.inputs == self.inputs,
            mid.next_req == self.next_req,
            mid.input_complete@ == self.input_complete_after(l),
            mid.step_graph@ == self.step_graph_after(l),
            mid.learned == self.learned,
            mid.steps matches Some(n) ==> n == self.step_graph_after(l).steps.len(),
            mid.steps is None ==> self.step_graph_after(l).steps.len() > usize::MAX,
            forall|x: int|
                0 <= x < steps.len() ==> self.made_live_step(
                    l,
                    self.marked(l, x),
                    #[trigger] steps[x],
                ) && 0 <= self.marked(l, x) < new_steps(self.schema(), l),
        ensures
            forall|x: int| 0 <= x < steps.len() ==> mid.live_step_ok(#[trigger] steps[x]),
            forall|x: int|
                0 <= x < steps.len() ==> live_step_tied(
                    #[trigger] steps[x],
                    mid.known_requests@,
                    mid.schema,
                ),
            forall|x: int| 0 <= x < steps.len() ==> (#[trigger] steps[x]).root is None,
            mid.inv(),
    {
        self.lemma_ends_link(l);
        self.lemma_no_roots(l, steps);
        self.lemma_steps_link(l);
        self.lemma_stages_link(l);
        self.lemma_step_graph_after(l);
        self.lemma_kept_after(l);
        self.lemma_load_after(l);
        self.lemma_values_link(l);
        self.lemma_rows_after(mid, l, steps);
        self.lemma_record_after(l);
        self.lemma_lines_after(l);
        self.lemma_live_steps_tied(l, steps);
        lemma_learned_grown(
            self.learned@,
            self.known_requests@.steps.len(),
            mid.known_requests@.steps.len(),
        );
        self.lemma_given_after(l);
        self.lemma_places_link(l);
    }

    /// The live steps that `l` adds, and every live step before, are right in the session after
    /// `l`.
    pub(super) proof fn lemma_rows_after(&self, mid: Lineage, l: StepsToLink, steps: Seq<LiveStep>)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            mid.slots == self.slots,
            mid.schema == self.schema,
            mid.inputs == self.inputs,
            mid.step_graph@ == self.step_graph_after(l),
            forall|x: int|
                0 <= x < steps.len() ==> self.made_live_step(
                    l,
                    self.marked(l, x),
                    #[trigger] steps[x],
                ) && 0 <= self.marked(l, x) < new_steps(self.schema(), l),
        ensures
            forall|x: int| 0 <= x < steps.len() ==> mid.live_step_ok(#[trigger] steps[x]),
            mid.live_steps_ok(),
    {
        Lineage::lemma_shape(self.schema(), l);
        self.lemma_step_graph_after_at(l, 0);
        assert forall|i: int|
            0 <= i < self.step_graph().steps.len() implies mid.step_graph().steps[i]
            == self.step_graph().steps[i] by {}
        if input_edge(self.schema()) is Some {
            self.lemma_input_parent_ok(l);
        }
        assert forall|x: int| 0 <= x < steps.len() implies mid.live_step_ok(
            #[trigger] steps[x],
        ) by {
            if input_edge(self.schema()) is Some {
                self.lemma_new_chain(l, self.marked(l, x));
            }
        }
        assert forall|k: int| 0 <= k < mid.slots@.len() implies ((
        #[trigger] mid.slots@[k]).step matches Some(r) ==> mid.live_step_ok(r)) by {
            if let Some(r) = self.slots@[k].step {
                assert(self.live_step_ok(r));
                if let (Some(st), Some(e)) = (r.step, input_edge(self.schema())) {
                    lemma_chain_prefix(self.step_graph(), mid.step_graph(), st, e, r.chain);
                }
                if let (Some(st), Some(ps)) = (r.step, r.nums.parents) {
                    lemma_parents_known_prefix(
                        self.step_graph(),
                        mid.step_graph(),
                        self.schema(),
                        st,
                        ps,
                    );
                }
            }
        }
    }
}

/// Mark `x` is after the one before it. It has a name of its own because the fact about one mark
/// speaks of the mark before: a proof that unfolds it at every mark it sees never ends.
#[verifier::opaque]
spec fn rises_at(m: Seq<u32>, x: int) -> bool {
    m[x - 1] < m[x]
}

proof fn lemma_rise(m: Seq<u32>, i: int, j: int)
    requires
        0 <= i < j < m.len(),
        forall|x: int| 0 < x < m.len() ==> #[trigger] rises_at(m, x),
    ensures
        m[i] < m[j],
    decreases j - i,
{
    if i + 1 < j {
        lemma_rise(m, i, j - 1);
    }
    assert(rises_at(m, j));
    reveal(rises_at);
}

} // verus!
