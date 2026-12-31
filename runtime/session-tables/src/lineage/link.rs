//! Linking: what the session keeps of a link's new steps, and adding them with the record and the
//! step graph after the link.
use super::*;
use coral_collections::ragged::Ragged;

verus! {

impl Lineage {
    /// The live step of each step that `l` adds and that gets a name: of the marked ones, then of
    /// the last.
    fn rows_of(&self, l: &StepsToLink, n: usize) -> (steps: Vec<UnplacedLiveStep>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            n == new_steps(self.schema(), *l),
        ensures
            steps@.len() == l.marks@.len() + 1,
            forall|x: int|
                0 <= x < steps@.len() ==> self.made_live_step(
                    *l,
                    self.marked(*l, x),
                    (#[trigger] steps@[x]).step@,
                ) && steps@[x].right(self.slots.form()) && 0 <= self.marked(*l, x) < new_steps(
                    self.schema(),
                    *l,
                ),
    {
        let m = l.marks.len();
        let mut steps: Vec<UnplacedLiveStep> = Vec::with_capacity(m.saturating_add(1));
        let mut i: usize = 0;
        while i < m
            invariant
                i <= m == l.marks@.len(),
                self.inv(),
                self.live_ok(*l),
                shape_ok(self.schema(), *l),
                self.inputs_continue_request(*l),
                n == new_steps(self.schema(), *l),
                steps@.len() == i,
                forall|x: int|
                    0 <= x < i ==> self.made_live_step(
                        *l,
                        self.marked(*l, x),
                        (#[trigger] steps@[x]).step@,
                    ) && steps@[x].right(self.slots.form()) && 0 <= self.marked(*l, x) < n,
            decreases m - i,
        {
            assert(l.marks@[i as int] + 1 < n);
            steps.push(self.build_live_step(l, l.marks[i] as usize));
            i += 1;
        }
        steps.push(self.build_live_step(l, n - 1));
        steps
    }

    /// Adds the steps of `l`. It does not ask that the steps a new step reads are stored:
    /// submission checks that cell by cell.
    pub fn link(&mut self, l: &StepsToLink) -> (o: Vec<StepHandle>)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
        ensures
            final(self).inv(),
            final(self).linked(*old(self), *l, o@),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema(),
    {
        hide(Lineage::inv);
        let n = self.count(l);
        let steps = self.rows_of(l, n);
        let ghost made = live_steps_in(steps@);
        proof {
            assert forall|x: int| 0 <= x < made.len() implies self.made_live_step(
                *l,
                self.marked(*l, x),
                #[trigger] made[x],
            ) && 0 <= self.marked(*l, x) < new_steps(self.schema(), *l) by {
                assert(made[x] == steps@[x].step@);
            }
        }
        let ghost n0 = self.step_graph().steps.len();
        proof {
            self.lemma_steps_below();
            self.lemma_rows_rise(*l, steps@);
        }
        self.extend(l, n, Ghost(made));
        let ghost mid = *self;
        proof {
            assert forall|x: int| 0 <= x < steps@.len() implies (#[trigger] steps@[x]).step@
                == made[x] by {}
            assert(forall|x: int|
                0 <= x < steps@.len() ==> self.live_step_ok((#[trigger] steps@[x]).step@));
            assert(forall|x: int|
                0 <= x < steps@.len() ==> input_ok(
                    (#[trigger] steps@[x]).step@,
                    self.inputs@,
                    self.schema.input_form.width,
                ));
            assert(forall|x: int|
                0 <= x < steps@.len() ==> live_step_tied(
                    (#[trigger] steps@[x]).step@,
                    self.known_requests@,
                    self.schema,
                ));
            assert(forall|x: int|
                0 <= x < steps@.len() ==> (#[trigger] steps@[x]).step@.root is None);
        }
        let o = self.mint_all(steps, Ghost(n0));
        proof {
            Lineage::lemma_keeps(mid, *old(self), *self);
            Lineage::lemma_freed_through(*old(self), mid, *self, n0);
        }
        o
    }

    /// [`Lineage::link`] with the step names as one more row of `out`. A link of one step, as every
    /// step of token IDs has, allocates no list of its own.
    pub fn link_into(&mut self, l: &StepsToLink, out: &mut Ragged<StepHandle>)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
        ensures
            final(self).inv(),
            final(out)@.len() > 0 && final(out)@ == old(out)@.push(final(out)@.last()),
            final(self).linked(*old(self), *l, final(out)@.last()),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema(),
    {
        let marks = l.marks.len();
        if marks > 0 {
            out.append_row(self.link(l));
            return;
        }
        let n = self.count(l);
        let t = self.link_one(l, n);
        out.open_row();
        out.push_item(t);
        proof {
            assert(out@.last() =~= seq![t]);
            assert(out@ =~= old(out)@.push(seq![t]));
        }
    }

    /// [`Lineage::link`] of a link that has no marks: it returns the name of its last step and no
    /// list. A request slot links its next step with it and then lets the old one go, whose slot is
    /// the next that is given out.
    pub fn link_row(&mut self, l: &StepsToLink) -> (t: StepHandle)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
            l.marks@.len() == 0,
        ensures
            final(self).inv(),
            final(self).linked(*old(self), *l, seq![t]),
    {
        let n = self.count(l);
        self.link_one(l, n)
    }

    /// [`Lineage::link`] with one new live step, which goes into its slot at once.
    fn link_one(&mut self, l: &StepsToLink, n: usize) -> (t: StepHandle)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
            n == new_steps(old(self).schema(), *l) && l.marks@.len() == 0,
        ensures
            final(self).inv(),
            final(self).linked(*old(self), *l, seq![t]),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema(),
    {
        hide(Lineage::inv);
        if let Some((token_id, number, from)) = self.fed_token_goes_on(l) {
            return self.link_fed_token(l, token_id, number, from);
        }
        let step = self.extend_one(l, n);
        let ghost (mid, n0) = (*self, old(self).step_graph().steps.len());
        proof {
            old(self).lemma_made_above(*l, old(self).marked(*l, 0), step.step@);
        }
        let t = self.mint_one(step);
        proof {
            assert(seq![t][0] == t);
            Lineage::lemma_keeps(mid, *old(self), *self);
            Lineage::lemma_freed_new(*old(self), mid, *self, t, n0);
        }
        t
    }

    /// [`Lineage::extend`] by the last new step of `l`, and its live step.
    pub(super) fn extend_one(&mut self, l: &StepsToLink, n: usize) -> (step: UnplacedLiveStep)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
            n == new_steps(old(self).schema(), *l) && l.marks@.len() == 0,
        ensures
            final(self).inv(),
            final(self).slots == old(self).slots,
            final(self).claimed == old(self).claimed,
            final(self).inputs == old(self).inputs,
            final(self).next_req == old(self).next_req,
            final(self).same_run_after(*old(self), *l),
            final(self).known_requests@ == old(self).record_after(*l) && final(self).given@ == old(
                self,
            ).given_after(*l),
            old(self).made_live_step(*l, old(self).marked(*l, 0), step.step@),
            step.right(old(self).slots.form()),
            final(self).live_step_ok(step.step@),
            input_ok(step.step@, final(self).inputs@, final(self).schema.input_form.width),
            live_step_tied(step.step@, final(self).known_requests@, final(self).schema),
            step.step@.root is None,
    {
        let step = self.build_live_step(l, n - 1);
        let ghost steps = seq![step.step@];
        proof {
            assert forall|x: int| 0 <= x < steps.len() implies self.made_live_step(
                *l,
                self.marked(*l, x),
                #[trigger] steps[x],
            ) && 0 <= self.marked(*l, x) < new_steps(self.schema(), *l) by {
                assert(steps[x] == step.step@);
            }
            assert(steps[0] == step.step@);
        }
        self.extend(l, n, Ghost(steps));
        proof {
            assert(steps[0] == step.step@);
        }
        step
    }

    /// [`Lineage::mint_all`] of one live step.
    fn mint_one(&mut self, step: UnplacedLiveStep) -> (t: StepHandle)
        requires
            old(self).inv(),
            step.right(old(self).slots.form()),
            old(self).live_step_ok(step.step@),
            input_ok(step.step@, old(self).inputs@, old(self).schema.input_form.width),
            live_step_tied(step.step@, old(self).known_requests@, old(self).schema),
            step.step@.root is None,
            step.step@.step matches Some(s) ==> steps_below(old(self).slots@, s.0),
        ensures
            final(self).unchanged_except_handle(*old(self), t),
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given,
            final(self).inv(),
            final(self).same_run(*old(self)),
            final(self).all_steps_unchanged(*old(self)),
            final(self).fact(t) == Some(step.step@.fact()) && !final(self).is_claimed(t),
    {
        self.mint(step)
    }

    /// The step graph, the record, the step count and the flags of the root slots after `l`, whose
    /// new live steps are `rows`. The slots and the table stay as they are.
    pub(super) fn extend(&mut self, l: &StepsToLink, n: usize, Ghost(rows): Ghost<Seq<LiveStep>>)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
            n == new_steps(old(self).schema(), *l),
            forall|x: int|
                0 <= x < rows.len() ==> old(self).made_live_step(
                    *l,
                    old(self).marked(*l, x),
                    #[trigger] rows[x],
                ) && 0 <= old(self).marked(*l, x) < new_steps(old(self).schema(), *l),
        ensures
            final(self).inv(),
            final(self).slots == old(self).slots,
            final(self).claimed == old(self).claimed,
            final(self).inputs == old(self).inputs,
            final(self).next_req == old(self).next_req,
            final(self).same_run_after(*old(self), *l),
            final(self).known_requests@ == old(self).record_after(*l) && final(self).given@ == old(
                self,
            ).given_after(*l),
            forall|x: int| 0 <= x < rows.len() ==> final(self).live_step_ok(#[trigger] rows[x]),
            forall|x: int|
                0 <= x < rows.len() ==> input_ok(
                    #[trigger] rows[x],
                    final(self).inputs@,
                    final(self).schema.input_form.width,
                ),
            forall|x: int|
                0 <= x < rows.len() ==> live_step_tied(
                    #[trigger] rows[x],
                    final(self).known_requests@,
                    final(self).schema,
                ),
            forall|x: int| 0 <= x < rows.len() ==> (#[trigger] rows[x]).root is None,
    {
        let steps = self.number_at(n);
        let end = self.end_slot(l, n);
        proof {
            self.lemma_step_graph_after(*l);
            self.lemma_ended_after(*l, end);
        }
        self.step_graph = Ghost(old(self).step_graph_after(*l));
        self.known_requests = Ghost(old(self).record_after(*l));
        self.given = Ghost(old(self).given_after(*l));
        self.steps = steps;
        if let Some(k) = end {
            self.input_complete.set(k, true);
        }
        proof {
            old(self).lemma_link_inv(*self, *l, rows);
            assert forall|x: int| 0 <= x < rows.len() implies input_ok(
                #[trigger] rows[x],
                self.inputs@,
                self.schema.input_form.width,
            ) by {
                assert(old(self).made_live_step(*l, old(self).marked(*l, x), rows[x]));
            }
        }
    }

    /// The session after `l`: its name, number and schema, and the step graph with the link's steps
    /// appended.
    // verus-lint: allow(no-new-open-spec): `token_id` reads what `extend` says with it
    pub(super) open spec fn same_run_after(&self, old: Lineage, l: StepsToLink) -> bool {
        self.name() == old.name() && self.number() == old.number() && self.schema() == old.schema()
            && self.step_graph() == old.step_graph_after(l) && self.learned() == old.learned()
            && self.step_in_unit() == old.step_in_unit()
    }

    /// Puts each live step into a slot, in order. `n`: how many steps the run had before these.
    fn mint_all(&mut self, steps: Vec<UnplacedLiveStep>, Ghost(n): Ghost<nat>) -> (o: Vec<
        StepHandle,
    >)
        requires
            old(self).inv(),
            forall|x: int|
                0 <= x < steps@.len() ==> (#[trigger] steps@[x]).right(old(self).slots.form()),
            forall|x: int|
                0 <= x < steps@.len() ==> old(self).live_step_ok((#[trigger] steps@[x]).step@),
            forall|x: int|
                0 <= x < steps@.len() ==> input_ok(
                    (#[trigger] steps@[x]).step@,
                    old(self).inputs@,
                    old(self).schema.input_form.width,
                ),
            forall|x: int|
                0 <= x < steps@.len() ==> live_step_tied(
                    (#[trigger] steps@[x]).step@,
                    old(self).known_requests@,
                    old(self).schema,
                ),
            forall|x: int| 0 <= x < steps@.len() ==> (#[trigger] steps@[x]).step@.root is None,
            steps_below(old(self).slots@, n),
            steps_rise(steps@, n),
        ensures
            final(self).frees_none_below(*old(self), n),
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given,
            final(self).inv(),
            final(self).same_run(*old(self)),
            final(self).all_steps_unchanged(*old(self)),
            o@.len() == steps@.len(),
            forall|x: int|
                0 <= x < o@.len() ==> final(self).fact(#[trigger] o@[x]) == Some(
                    steps@[x].step@.fact(),
                ) && !final(self).is_claimed(o@[x]),
    {
        let mut o: Vec<StepHandle> = Vec::with_capacity(steps.len());
        proof {
            Lineage::lemma_freed_slots(*self, *self, n);
            reveal(end_with);
        }
        for step in it: steps
            invariant
                self.frees_none_below(*old(self), n),
                steps_rise(steps@, n) && steps_below(
                    self.slots@,
                    end_with(steps@, n, it.index@ as int),
                ),
                self.inv(),
                self.same_run(*old(self)),
                self.all_steps_unchanged(*old(self)),
                forall|x: int|
                    0 <= x < steps@.len() ==> old(self).live_step_ok((#[trigger] steps@[x]).step@),
                forall|x: int|
                    0 <= x < steps@.len() ==> input_ok(
                        (#[trigger] steps@[x]).step@,
                        old(self).inputs@,
                        old(self).schema.input_form.width,
                    ),
                forall|x: int|
                    0 <= x < steps@.len() ==> live_step_tied(
                        (#[trigger] steps@[x]).step@,
                        old(self).known_requests@,
                        old(self).schema,
                    ),
                forall|x: int| 0 <= x < steps@.len() ==> (#[trigger] steps@[x]).step@.root is None,
                forall|x: int|
                    0 <= x < steps@.len() ==> (#[trigger] steps@[x]).right(old(self).slots.form()),
                self.slots.form() == old(self).slots.form(),
                self.inputs == old(self).inputs,
                self.known_requests == old(self).known_requests && self.given == old(self).given,
                self.next_req == old(self).next_req,
                o@.len() == it.index@,
                forall|x: int|
                    0 <= x < o@.len() ==> self.fact(#[trigger] o@[x]) == Some(
                        steps@[x].step@.fact(),
                    ) && !self.is_claimed(o@[x]),
        {
            let ghost before = *self;
            proof {
                lemma_rise_at(self.slots@, steps@, n, it.index@ as int);
            }
            let t = self.mint(step);
            proof {
                Lineage::lemma_freed_beside(*old(self), before, *self, t, n);
                assert forall|x: int| 0 <= x < o@.len() implies self.fact(#[trigger] o@[x]) == Some(
                    steps@[x].step@.fact(),
                ) && !self.is_claimed(o@[x]) by {
                    assert(before.fact(o@[x]) is Some);
                }
            }
            o.push(t);
        }
        o
    }

    /// The slot of the root of the request whose last input token `l` takes in, if it takes it in:
    /// that slot will say the request has its last input step.
    fn end_slot(&self, l: &StepsToLink, n: usize) -> (k: Option<usize>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            n == new_steps(self.schema(), *l),
        ensures
            match k {
                Some(j) => j < self.input_complete@.len() && j as int == self.end_of(*l),
                None => self.end_of(*l) < 0,
            },
    {
        proof {
            self.lemma_end_of(*l);
        }
        match &l.take {
            LinkInputs::Input { root, lo, hi } => {
                let Some(token_ids) = self.input_token_ids(root) else {
                    return vstd::pervasive::unreached()
                };
                let w = self.step_input_bytes();
                proof {
                    assert(self.slots@[root.slot as int].step is Some);
                    assert(self.live_step_ok(self.slots@[root.slot as int].step->0));
                    lemma_ends_at(
                        self.slots@,
                        self.input_complete@,
                        self.known_requests@,
                        root.slot as int,
                    );
                }
                let len = token_ids.len();
                proof {
                    assert((*hi as int) * (w as int) <= len as int);
                }
                if (*hi as usize) * w == len {
                    Some(root.slot)
                } else {
                    None
                }
            },
            _ => None,
        }
    }

    /// The live steps that a link makes are no roots.
    pub(super) proof fn lemma_no_roots(&self, l: StepsToLink, steps: Seq<LiveStep>)
        requires
            forall|x: int|
                0 <= x < steps.len() ==> self.made_live_step(
                    l,
                    self.marked(l, x),
                    #[trigger] steps[x],
                ) && 0 <= self.marked(l, x) < new_steps(self.schema(), l),
        ensures
            forall|x: int| 0 <= x < steps.len() ==> (#[trigger] steps[x]).root is None,
    {
        assert forall|x: int| 0 <= x < steps.len() implies (#[trigger] steps[x]).root is None by {
            assert(self.made_live_step(l, self.marked(l, x), steps[x]));
            assert(self.fact_after(l, self.marked(l, x)).step is Some);
        }
    }

    /// How many steps `l` adds.
    pub(super) fn count(&self, l: &StepsToLink) -> (n: usize)
        requires
            shape_ok(self.schema(), *l),
        ensures
            n == new_steps(self.schema(), *l),
    {
        match &l.take {
            LinkInputs::Input { lo, hi, .. } => (*hi - *lo) as usize,
            LinkInputs::Fed { token_count: rows, .. } => *rows as usize,
            LinkInputs::Delivered { lo, hi, .. } => (*hi - *lo) as usize,
            LinkInputs::Parent => 1,
        }
    }

    /// **What the steps of several known token IDs are.** The link `l` fed the token IDs `bytes`,
    /// and `new` is the session right after it. The step that name `i` names is new step `j`, the
    /// one of token ID `j`: it took in exactly that token ID; its chain is the one that the link
    /// follows, then the link's steps up to it, and the token IDs of its chain are those before the
    /// link, then `0..=j` of the link; and on the input edge it follows new step `j - 1`, the first
    /// one the link's own parent. A link of one token ID is the case of one step. It speaks of the
    /// steps that get a name, so a link of proposed tokens marks each of its steps.
    pub proof fn lemma_linked_known(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        i: int,
    )
        requires
            old.inv(),
            old.live_ok(l),
            shape_ok(old.schema(), l),
            old.inputs_continue_request(l),
            new.linked(old, l, o),
            l.take matches LinkInputs::Fed { token_id, .. } && token_id is Known,
            0 <= i <= l.marks@.len(),
        ensures
            o.len() == l.marks@.len() + 1,
            l.take matches LinkInputs::Fed { token_count: rows, token_id: FedToken::Known(bytes) }
                && {
                let (j, w, n) = (
                    old.marked(l, i),
                    old.width() as int,
                    old.step_graph().steps.len(),
                );
                let before = old.fact_of(l.parent(old.input_parent_index(l)));
                &&& 0 <= j < rows && bytes@.len() == rows * w
                &&& new.fact(o[i]) matches Some(f) && {
                    &&& f.req == before.req && f.input == before.input && f.input_done
                    &&& f.step == Some(StepId((n + j) as nat))
                    &&& f.fed == Some(bytes@.subrange(j * w, (j + 1) * w))
                    &&& f.token_ids == match before.token_ids {
                        Some(b) => Some(b + bytes@.subrange(0, (j + 1) * w)),
                        None => None,
                    }
                    &&& f.chain == before.chain + Seq::new(
                        (j + 1) as nat,
                        |x: int| StepId((n + x) as nat),
                    )
                    &&& parent(
                        new.step_graph(),
                        StepId((n + j) as nat),
                        edge(old.schema(), old.input_parent_index(l)),
                    ) == if j > 0 {
                        Some(StepId((n + j - 1) as nat))
                    } else {
                        before.step
                    }
                }
            },
    {
        let g = old.schema();
        let j = old.marked(l, i);
        Lineage::lemma_shape(g, l);
        Lineage::lemma_schema_parts(g);
        old.lemma_fed_tokens_parts(l);
        assert(new.fact(o[i]) == Some(old.fact_after(l, j)));
        old.lemma_new_parent_at(l, j, old.input_parent_index(l));
        let pc = old.fact_of(l.parent(old.input_parent_index(l))).chain;
        let n = old.step_graph().steps.len();
        if !g.edges@[g.input as int].chains {
            assert(j == 0);
            assert(pc.push(StepId((n + j) as nat)) =~= pc + Seq::new(
                (j + 1) as nat,
                |x: int| StepId((n + x) as nat),
            ));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "a test that cannot set up fails")]
    use super::*;
    use coral_spec::model::value::WordKindData;
    use coral_spec::model::value::TensorCodec;
    use coral_spec::serving::request::ReqId;

    /// One edge, which chains or not, and input tokens of one `u32` each.
    fn schema(chains: bool) -> StepSchema {
        StepSchema {
            rule: RuleStages {
                stage: 0,
                input_stage: 2,
                first_stage: 3,
                input_first: true,
                fed: true,
                across: 0,
                within: 0,
                feed: None,
            },
            edges: vec![StepEdge {
                id: 0,
                chains,
                kept: false,
            }],
            input: 0,
            chain: 0,
            windows: Vec::new(),
            load_edge: 9,
            load_stage: 1,
            input_form: StepInputForm {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: Vec::new(),
                width: 4,
            },
            values: Vec::new(),
            numbers: crate::lineage::keys::ledger_for_kinds(&[], 0),
        }
    }

    /// A session with one request whose prompt, the token 7, is taken in, and the step that took it
    /// in.
    fn after_prompt(chains: bool) -> (Lineage, StepHandle) {
        let mut s = Lineage::open(schema(chains), 1);
        let r = s
            .register(
                ReqId(0),
                vec![7, 0, 0, 0],
                Ghost::assume_new(),
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .ok()
            .unwrap();
        let l = StepsToLink {
            parents: &[(0, &[&r])],
            take: LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
            marks: &[],
        };
        assert!(s.check_link(&l).is_ok());
        let p = s.link(&l).pop().unwrap();
        (s, p)
    }

    /// The last output and three proposed tokens after it.
    const TOKEN_ID_BYTES: [u8; 16] = [5, 0, 0, 0, 6, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0];

    /// Four known tokens in one link are four steps, one after the other, and each took in its own
    /// token: the same tokens as four links of one token.
    #[test]
    fn several_known_tokens_are_the_steps_that_one_token_at_a_time_gives() {
        let (mut s, p) = after_prompt(true);
        let l = StepsToLink {
            parents: &[(0, &[&p])],
            take: LinkInputs::Fed {
                token_count: 4,
                token_id: FedToken::Known(&TOKEN_ID_BYTES),
            },
            marks: &[0, 1, 2],
        };
        assert!(s.check_link(&l).is_ok());
        let four = s.link(&l);
        let (mut one, mut at) = after_prompt(true);
        assert_eq!(four.len(), 4);
        for (j, t) in four.iter().enumerate() {
            let token_id = &TOKEN_ID_BYTES[4 * j..4 * j + 4];
            let l = StepsToLink {
                parents: &[(0, &[&at])],
                take: LinkInputs::Fed {
                    token_count: 1,
                    token_id: FedToken::Known(token_id),
                },
                marks: &[],
            };
            assert!(one.check_link(&l).is_ok());
            let next = one.link(&l).pop().unwrap();
            at = next;
            assert_eq!(s.fed_input_token(t), Some(token_id));
            assert_eq!(s.fed_input_token(t), one.fed_input_token(&at));
            let took: Vec<u8> = [7, 0, 0, 0]
                .into_iter()
                .chain(TOKEN_ID_BYTES[..4 * j + 4].iter().copied())
                .collect();
            assert!(s.took(t, &took) && one.took(&at, &took));
        }
    }

    /// Too few bytes for the tokens, too many bytes, and several tokens where each new step would
    /// follow the same step.
    #[test]
    fn several_tokens_that_are_not_whole_rows_or_do_not_chain_are_refused() {
        let fed = |rows, bytes| LinkInputs::Fed {
            token_count: rows,
            token_id: FedToken::Known(bytes),
        };
        let (s, p) = after_prompt(true);
        let asks = |s: &Lineage, p: &StepHandle, take| {
            s.check_link(&StepsToLink {
                parents: &[(0, &[p])],
                take,
                marks: &[],
            })
        };
        assert!(asks(&s, &p, fed(4, &TOKEN_ID_BYTES)).is_ok());
        assert_eq!(
            asks(&s, &p, fed(4, &TOKEN_ID_BYTES[..12])),
            Err(CallRefusal::BadBinding)
        );
        assert_eq!(
            asks(&s, &p, fed(3, &TOKEN_ID_BYTES)),
            Err(CallRefusal::BadBinding)
        );
        let (s, p) = after_prompt(false);
        assert!(asks(&s, &p, fed(1, &TOKEN_ID_BYTES[..4])).is_ok());
        assert_eq!(
            asks(&s, &p, fed(4, &TOKEN_ID_BYTES)),
            Err(CallRefusal::BadBinding)
        );
    }
}
