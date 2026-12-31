//! **A step of one token**, as every step of a served request is after its prompt: one known token,
//! one step on the input edge, no other parent and no marks. The host reads the line of the step
//! before it, writes one line, and allocates no list. The result is what [`Lineage::link`] says.
use super::*;

verus! {

impl Lineage {
    /// The token of `l`, the number of its step and the slot of the step before it, when that
    /// step's line has all that the new one needs.
    #[inline]
    pub(super) fn fed_token_goes_on<'t>(&self, l: &StepsToLink<'t>) -> (r: Option<
        (&'t [u8], usize, usize),
    >)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
        ensures
            r matches Some((token_id, number, from)) ==> {
                &&& l.take == (LinkInputs::Fed {
                    token_count: 1,
                    token_id: FedToken::Known(token_id),
                }) && number == self.step_graph().steps.len() && !self.slots.form().wide
                &&& from == l.parent(self.input_parent_index(*l)).slot
                    && self.slots@[from as int].step is Some
                    && self.slots@[from as int].step->0.nums.number is Some
            },
    {
        let token_id = match &l.take {
            LinkInputs::Fed { token_count: rows, token_id: FedToken::Known(token_id) } if *rows
                == 1 => *token_id,
            _ => return None,
        };
        let number = self.steps?;
        let from = l.parents[self.schema.input].1[0].slot;
        proof {
            assert(self.fact(l.parent(self.input_parent_index(*l))) is Some);
        }
        if self.slots.goes_on(from) {
            Some((token_id, number, from))
        } else {
            None
        }
    }

    /// What the session knows of the step that `l` adds, when it feeds one known token.
    spec fn live_step_of_fed_token(&self, l: StepsToLink) -> LiveStep {
        let (f, g) = (self.fact_after(l, 0), self.schema());
        let was = self.slots@[l.parent(self.input_parent_index(l)).slot as int].step->0;
        LiveStep {
            req: f.req,
            root: None,
            history: f.token_ids,
            input_done: f.input_done,
            step: f.step,
            input: f.input,
            chain: f.chain,
            fed: f.fed,
            delivered: f.delivered,
            owes: f.owes,
            nums: LiveStepCounts {
                number: Some(self.step_graph().steps.len() as usize),
                parents: Some(
                    Seq::new(
                        g.edges@.len(),
                        |e: int|
                            if e == g.input {
                                was.nums.number
                            } else {
                                None
                            },
                    ),
                ),
                len: next_of(was.nums.len),
                stage: Some(g.rule.stage),
                input_rows: None,
            },
        }
    }

    /// The live step made from one fed token is the one that the link makes, and it goes on from
    /// the step before it.
    proof fn lemma_fed_token_row(&self, l: StepsToLink, token_id: &[u8])
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            l.take == (LinkInputs::Fed { token_count: 1, token_id: FedToken::Known(token_id) }),
            self.step_graph().steps.len() <= usize::MAX && !self.slots.form().wide,
            self.slots@[l.parent(self.input_parent_index(l)).slot as int].step matches Some(was)
                && was.nums.number is Some,
        ensures
            self.made_live_step(l, 0, self.live_step_of_fed_token(l)),
            goes_on(
                self.slots.form(),
                self.slots@[l.parent(self.input_parent_index(l)).slot as int].step->0,
                self.step_graph().steps.len() as usize,
                self.live_step_of_fed_token(l),
            ),
            self.live_step_of_fed_token(l).fed == Some(token_id@),
    {
        let (g, r, s) = (
            self.schema(),
            self.live_step_of_fed_token(l),
            StepId(self.step_graph().steps.len()),
        );
        let at = l.parent(self.input_parent_index(l));
        let was = self.slots@[at.slot as int].step->0;
        Lineage::lemma_schema_parts(g);
        assert(self.fact(at) == Some(was.fact()));
        assert(self.live_step_ok(was));
        lemma_inputs_at(
            self.slots@,
            self.inputs@,
            self.next_req,
            g.input_form.width,
            at.slot as int,
        );
        let token_id = token_id@;
        assert(token_id.len() == self.width());
        assert(token_id.subrange(0int * self.width(), (0int + 1) * self.width()) =~= token_id);
        assert(token_id.subrange(0, (0int + 1) * self.width()) =~= token_id);
        assert(self.fact_after(l, 0).token_ids == (match was.history {
            Some(h) => Some(h + token_id),
            None => None,
        }));
        let ps = r.nums.parents->0;
        assert forall|e: int| 0 <= e < ps.len() implies #[trigger] num_is(
            ps[e],
            parent(self.step_graph_after(l), s, edge(g, e)),
        ) by {
            self.lemma_new_parent_at(l, 0, e);
            if e != self.input_parent_index(l) {
                assert(self.other_parent_ok(l, l.parent(e), e));
            }
        }
    }

    /// [`Lineage::link_one`] of a link that feeds one known token after the step in slot `from`.
    pub(super) fn link_fed_token(
        &mut self,
        l: &StepsToLink,
        token_id: &[u8],
        number: usize,
        from: usize,
    ) -> (t: StepHandle)
        requires
            old(self).inv(),
            old(self).live_ok(*l),
            shape_ok(old(self).schema(), *l),
            old(self).inputs_continue_request(*l),
            old(self).parents_ok(*l),
            l.marks@.len() == 0,
            l.take == (LinkInputs::Fed { token_count: 1, token_id: FedToken::Known(token_id) }),
            number == old(self).step_graph().steps.len(),
            !old(self).slots.form().wide,
            from == l.parent(old(self).input_parent_index(*l)).slot,
            old(self).slots@[from as int].step matches Some(was) && was.nums.number is Some,
        ensures
            final(self).inv(),
            final(self).linked(*old(self), *l, seq![t]),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema(),
    {
        let ghost step = self.live_step_of_fed_token(*l);
        let ghost steps = seq![step];
        proof {
            self.lemma_fed_token_row(*l, token_id);
        }
        let ghost n0 = self.step_graph().steps.len();
        proof {
            self.lemma_steps_below();
        }
        self.extend(l, 1, Ghost(steps));
        proof {
            assert(steps[0] == step);
        }
        let ghost mid = *self;
        let slot = self.spare();
        let ghost spared = *self;
        proof {
            assert(step.fact().step == step.step && step.step == Some(StepId(n0)));
        }
        let t = self.mint_fed_token(slot, from, number, token_id, Ghost(step));
        proof {
            assert(seq![t][0] == t);
            Lineage::lemma_keeps(mid, *old(self), *self);
            Lineage::lemma_freed_same(mid, spared, n0);
            Lineage::lemma_freed_beside(mid, spared, *self, t, n0);
            Lineage::lemma_freed_through(*old(self), mid, *self, n0);
        }
        t
    }

    /// An empty slot, taken off the list of empty ones.
    #[allow(clippy::len_zero, reason = "Verus has no specification for Vec::is_empty")]
    fn spare(&mut self) -> (slot: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).same_run(*old(self)) && final(self).all_steps_unchanged(*old(self)),
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given && final(self).inputs == old(self).inputs,
            final(self).next_req == old(self).next_req && final(self).schema == old(self).schema
                && final(self).slots.form() == old(self).slots.form(),
            final(self).step_graph == old(self).step_graph,
            slot < final(self).slots@.len() && final(self).slots@[slot as int].step is None
                && !final(self).free@.contains(slot),
            old(self).slots@.len() <= final(self).slots@.len(),
            forall|k: int|
                0 <= k < old(self).slots@.len() ==> #[trigger] final(self).slots@[k] == old(
                    self,
                ).slots@[k],
            forall|u: StepHandle| #[trigger]
                final(self).fact(u) == old(self).fact(u) && final(self).is_claimed(u) == old(
                    self,
                ).is_claimed(u),
            forall|n: nat|
                steps_below(old(self).slots@, n) ==> #[trigger] steps_below(final(self).slots@, n),
    {
        if self.free.len() > 0 {
            let Some(slot) = self.free.pop() else { return vstd::pervasive::unreached() };
            proof {
                let before = old(self).free@;
                assert(before[before.len() - 1] == slot);
                assert(self.free@ =~= before.drop_last());
            }
            slot
        } else {
            let slot = self.slots.len();
            let ghost s = Slot { generation: 0, step: None };
            proof {
                lemma_inputs_set(
                    self.slots@,
                    self.inputs@,
                    self.next_req,
                    self.schema.input_form.width,
                    slot as int,
                    s,
                );
                lemma_record_set(
                    self.slots@,
                    self.known_requests@,
                    self.step_graph@,
                    self.schema,
                    slot as int,
                    s,
                );
                lemma_ends_set(
                    self.slots@,
                    self.input_complete@,
                    self.known_requests@,
                    slot as int,
                    s,
                    false,
                );
                lemma_name_set(self.slots@, slot as int, s);
            }
            self.slots.grow();
            self.claimed.push(false);
            self.input_complete.push(false);
            slot
        }
    }

    /// Puts the step `number`, fed `token_id`, after the one in slot `from`, into the empty slot
    /// `slot`.
    fn mint_fed_token(
        &mut self,
        slot: usize,
        from: usize,
        number: usize,
        token_id: &[u8],
        Ghost(step): Ghost<LiveStep>,
    ) -> (t: StepHandle)
        requires
            old(self).inv(),
            slot < old(self).slots@.len() && old(self).slots@[slot as int].step is None && !old(
                self,
            ).free@.contains(slot),
            from < old(self).slots@.len() && !old(self).slots.form().wide,
            old(self).slots@[from as int].step matches Some(was) && goes_on(
                old(self).slots.form(),
                was,
                number,
                step,
            ) && step.fed == Some(token_id@),
            old(self).live_step_ok(step),
            input_ok(step, old(self).inputs@, old(self).schema.input_form.width),
            live_step_tied(step, old(self).known_requests@, old(self).schema),
            step.step matches Some(s) ==> steps_below(old(self).slots@, s.0),
        ensures
            final(self).unchanged_except_handle(*old(self), t),
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given,
            final(self).inv(),
            final(self).same_run(*old(self)),
            final(self).all_steps_unchanged(*old(self)),
            final(self).fact(t) == Some(step.fact()) && !final(self).is_claimed(t),
    {
        let generation = self.slots.generation(slot);
        let ghost s = Slot { generation, step: Some(step) };
        proof {
            Lineage::lemma_schema_parts(self.schema);
            lemma_inputs_set(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                slot as int,
                s,
            );
            lemma_record_set(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                slot as int,
                s,
            );
            lemma_ends_set(
                self.slots@,
                self.input_complete@,
                self.known_requests@,
                slot as int,
                s,
                false,
            );
            lemma_name_set(self.slots@, slot as int, s);
        }
        self.slots.write_fed_token(slot, generation, from, number, token_id, Ghost(step));
        self.claimed.set(slot, false);
        self.input_complete.set(slot, false);
        let t = StepHandle { session: self.number, slot, generation };
        proof {
            assert(self.unchanged_except_handle(*old(self), t)) by {
                reveal(Lineage::unchanged_except_handle);
            }
        }
        t
    }
}

} // verus!
