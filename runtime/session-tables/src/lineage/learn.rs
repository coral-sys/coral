//! **The host has read a token that a step took on the GPU.** This takes two calls, the first for
//! the claim and the second for what goes on from the step:
//!
//! - [`Lineage::outputs_read`] enters it in the record. From then on each step that took such a
//!   token in counts as one that the host fed with it (`seen_step_graph`). It speaks of steps and
//!   needs no live name of one, so it is always possible, and nothing of it runs.
//! - [`Lineage::learn`] gives a live step the tokens of its chain, once those of the step before it
//!   are known. Then the cache can take its page, and another request can go on from it if its
//!   input begins with those very tokens.
#[cfg(verus_keep_ghost)]
use super::requests::step_graph::*;
#[cfg(verus_keep_ghost)]
use super::requests::learned::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
#[cfg(verus_keep_ghost)]
use super::says::line_filled_in;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_spec::model::value::TensorDataV;

verus! {

/// The input tokens of the bytes `before` followed by the one token `token_id`.
proof fn lemma_token_rows(g: StepSchema, before: Seq<u8>, token_id: Seq<u8>)
    requires
        g.input_form.width > 0,
        (before.len() as int) % (g.input_form.width as int) == 0,
        token_id.len() == g.input_form.width,
    ensures
        input_tokens_of(g, before + token_id) == input_tokens_of(g, before).push(
            record::input_token_at(g, token_id, 0),
        ),
        ((before + token_id).len() as int) % (g.input_form.width as int) == 0,
{
    let w = g.input_form.width as int;
    record::lemma_input_tokens_concat(g, before, token_id);
    vstd::arithmetic::div_mod::lemma_div_by_self(w);
    vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(before.len() as int, w);
    assert(input_tokens_of(g, token_id) =~= seq![record::input_token_at(g, token_id, 0)]);
    assert(input_tokens_of(g, before) + seq![record::input_token_at(g, token_id, 0)]
        =~= input_tokens_of(g, before).push(record::input_token_at(g, token_id, 0)));
}

/// The lines of `t2` are those of `t`, except for the input token of step `s` and what is known of
/// its chain; and that input token is in the schema's form.
spec fn one_line_learned(t: LineageLog, t2: LineageLog, g: StepSchema, s: StepId) -> bool {
    &&& s.0 < t.steps.len() && t2.steps.len() == t.steps.len() && t2.reqs == t.reqs
    &&& lines_same_shape(line(t2.steps, s), line(t.steps, s)) && in_form(line(t2.steps, s), g)
    &&& forall|x: StepId|
        x != s && x.0 < t.steps.len() ==> #[trigger] line(t2.steps, x) == line(t.steps, x)
}

/// What reads the lines alone stays true: their form, and what the steps' stages say.
proof fn lemma_learned_lines(d: StepGraph, t: LineageLog, t2: LineageLog, g: StepSchema, s: StepId)
    requires
        one_line_learned(t, t2, g, s),
        lines_in_form(t.steps, g) && step_stages_ok(d, g, t) && t.steps.len() == d.steps.len(),
    ensures
        lines_in_form(t2.steps, g) && step_stages_ok(d, g, t2),
{
    assert(lines_in_form(t2.steps, g)) by {
        reveal(lines_in_form);
        assert forall|i: int| 0 <= i < t2.steps.len() implies in_form(
            #[trigger] t2.steps[i],
            g,
        ) by {
            let x = StepId(i as nat);
            assert(t2.steps[i] == line(t2.steps, x) && t.steps[i] == line(t.steps, x));
            assert(in_form(t.steps[i], g));
        }
    }
    lemma_stages_learned(d, g, t, t2);
}

/// Every slot but `k` still agrees with the record after the change of step `s`, if a record that
/// knew the tokens of the chain of `s` keeps them and the input token of `s`.
proof fn lemma_learned_slots(
    slots: Seq<Slot>,
    t: LineageLog,
    t2: LineageLog,
    d: StepGraph,
    g: StepSchema,
    s: StepId,
    k: int,
)
    requires
        record_ok(slots, t, d, g),
        one_line_learned(t, t2, g, s) && line(t.steps, s).fed,
        line(t.steps, s).took is Some ==> line(t2.steps, s).took == line(t.steps, s).took && line(
            t2.steps,
            s,
        ).token == line(t.steps, s).token,
    ensures
        forall|i: int|
            0 <= i < slots.len() && i != k ==> ((#[trigger] slots[i]).step matches Some(r)
                ==> live_step_tied(r, t2, g)),
{
    reveal(record_ok);
    assert forall|i: int| 0 <= i < slots.len() && i != k implies ((
    #[trigger] slots[i]).step matches Some(r) ==> live_step_tied(r, t2, g)) by {
        if let Some(r) = slots[i].step {
            assert(live_step_tied(r, t, g));
            if let Some(x) = r.step {
                assert(x != s ==> line(t2.steps, x) == line(t.steps, x));
            }
        }
    }
}

impl Lineage {
    /// Step `s` took its token on the GPU, and the session has not learned yet that the host read
    /// it.
    pub closed spec fn unread(&self, s: StepId) -> bool {
        !self.learned().contains(s) && step_graph_feed_parent(
            self.step_graph(),
            schema_links(self.schema()),
            s,
        ) is Some
    }

    /// The session in which step `s` learned that its token is `token_id`: its line holds it, and
    /// `learned` has it. Everything else is as it was.
    pub closed spec fn with_token_read_back(self, s: StepId, token_id: TensorDataV) -> Lineage {
        Lineage {
            learned: Ghost(self.learned@.insert(s)),
            known_requests: Ghost(with_token(self.known_requests@, s, token_id)),
            ..self
        }
    }

    /// The session in which some of its first `n` steps learned their token: those that took in one
    /// of the outputs `token_ids`, each by the step that gave it, and did not know it.
    pub closed spec fn with_tokens_read_below(
        self,
        token_ids: IMap<StepId, TensorDataV>,
        n: nat,
    ) -> Lineage
        decreases n,
    {
        if n == 0 {
            self
        } else {
            let (x, s) = (
                self.with_tokens_read_below(token_ids, (n - 1) as nat),
                StepId((n - 1) as nat),
            );
            match x.token_for(token_ids, s) {
                Some(token_id) => x.with_token_read_back(s, token_id),
                None => x,
            }
        }
    }

    /// The token that step `s` learns when the host has read `token_ids`: it took it in on the GPU,
    /// and has not learned it yet.
    // verus-lint: allow(no-new-open-spec): what lemma_outputs_learned says of each step's line, read as stated by its callers
    pub open spec fn token_for(&self, token_ids: IMap<StepId, TensorDataV>, s: StepId) -> Option<
        TensorDataV,
    > {
        match step_graph_feed_parent(self.step_graph(), schema_links(self.schema()), s) {
            Some(p) => if !self.learned().contains(s) && token_ids.contains_key(p) {
                Some(token_ids[p])
            } else {
                None
            },
            None => None,
        }
    }

    /// `token_ids` have the form of input tokens, and each is a token and no place of a value
    /// (`StepSchema::plain`).
    #[verifier::opaque]
    pub open spec fn token_ids_like_input(&self, token_ids: IMap<StepId, TensorDataV>) -> bool {
        forall|p: StepId| #[trigger]
            token_ids.contains_key(p) ==> token_ids[p].codec == self.schema().input_form.codec
                && token_ids[p].shape == nats(self.schema().input_form.shape@) && !keys::valued(
                self.schema().links(),
                keys::token_id_in(token_ids[p]),
            )
    }

    /// **One step that learns its token keeps the invariant**: it has no feed parent in the seen
    /// graph, so it counts as fed by the host. No live step's facts change.
    proof fn lemma_learned_one(self, s: StepId, token_id: TensorDataV)
        requires
            self.inv(),
            self.unread(s),
            token_id.codec == self.schema().input_form.codec && token_id.shape == nats(
                self.schema().input_form.shape@,
            ) && !keys::valued(self.schema().links(), keys::token_id_in(token_id)),
        ensures
            self.with_token_read_back(s, token_id).inv(),
    {
        let new = self.with_token_read_back(s, token_id);
        let (g, l, q, q2) = (
            self.schema(),
            schema_links(self.schema()),
            self.known_requests(),
            new.known_requests(),
        );
        self.lemma_filler(s);
        self.lemma_kept();
        self.lemma_seen_requests();
        self.lemma_known_lines();
        self.lemma_input_edge_at();
        lemma_seen(self.step_graph(), l, self.learned());
        lemma_unknown(self.seen(), l, q, s);
        lemma_with_token(q, s, token_id);
        lemma_token_id_read(self.seen(), l, q, s, token_id);
        lemma_seen_insert(self.step_graph(), l, self.learned(), s);
        lemma_seen(self.step_graph(), l, new.learned());
        lemma_requests_same(q2, new.seen(), self.step_graph(), l.input_edge);
        assert(in_form(line(q2.steps, s), g));
        lemma_learned_lines(self.step_graph(), q, q2, g, s);
        lemma_learned_slots(self.slots@, q, q2, self.step_graph(), g, s, -1);
        assert(record_ok(new.slots@, q2, self.step_graph(), g)) by {
            reveal(record_ok);
        }
        lemma_ends_same(self.slots@, self.input_complete@, q, q2);
        lemma_steps_kept_parts(self.seen(), g, q, self.next_req);
        lemma_steps_learned(self.seen(), new.seen(), g, q, q2, self.next_req, s);
        self.lemma_learned_values(q2, s);
        assert(learned_below(new.learned(), q2.steps.len())) by {
            reveal(learned_below);
        }
        lemma_like_learned(self.given@, q.steps, q2.steps, self.learned(), new.learned(), s);
        assert forall|i: int| 0 <= i < new.slots@.len() implies ((
        #[trigger] new.slots@[i]).step matches Some(r) ==> new.live_step_ok(r)) by {
            assert(self.slots@[i].step matches Some(r) ==> self.live_step_ok(r));
        }
    }

    /// Every step among the first `n` that took in one of `token_ids` learned it, and no other
    /// step's line changed.
    proof fn lemma_learned_below(self, token_ids: IMap<StepId, TensorDataV>, n: nat)
        requires
            self.inv(),
            self.token_ids_like_input(token_ids),
        ensures
            ({
                let x = self.with_tokens_read_below(token_ids, n);
                &&& x.inv() && x == (Lineage {
                    learned: x.learned,
                    known_requests: x.known_requests,
                    ..self
                })
                &&& forall|s: StepId| #[trigger]
                    x.learned().contains(s) == (self.learned().contains(s) || s.0 < n
                        && self.token_for(token_ids, s) is Some)
                &&& x.known_requests().reqs == self.known_requests().reqs
                    && x.known_requests().steps.len() == self.known_requests().steps.len()
                &&& forall|s: StepId|
                    s.0 < self.known_requests().steps.len() ==> #[trigger] line(
                        x.known_requests().steps,
                        s,
                    ) == if s.0 < n && self.token_for(token_ids, s) is Some {
                        StepLine {
                            token: self.token_for(token_ids, s),
                            ..line(self.known_requests().steps, s)
                        }
                    } else {
                        line(self.known_requests().steps, s)
                    }
            }),
        decreases n,
    {
        reveal(Lineage::token_ids_like_input);
        if n > 0 {
            self.lemma_learned_below(token_ids, (n - 1) as nat);
            let (x, s) = (
                self.with_tokens_read_below(token_ids, (n - 1) as nat),
                StepId((n - 1) as nat),
            );
            assert(x.token_for(token_ids, s) == self.token_for(token_ids, s));
            if let Some(token_id) = x.token_for(token_ids, s) {
                x.lemma_filler(s);
                x.lemma_learned_one(s, token_id);
                lemma_with_token(x.known_requests(), s, token_id);
            }
        }
    }

    /// **The record in which the host has read the outputs `token_ids`**, each by the step that
    /// gave it, in the form of an input token: each step linked so far that took one of them in on
    /// the GPU holds it in its line and has no feed parent in the seen graph. A step that learned
    /// its token before keeps what it has.
    ///
    /// It is a function of the record and of the tokens, so a proof about what was read by some
    /// moment uses this record, and nothing has to be recorded at each read.
    pub closed spec fn with_outputs_read(self, token_ids: IMap<StepId, TensorDataV>) -> Lineage {
        self.with_tokens_read_below(token_ids, self.known_requests().steps.len())
    }

    /// **What [`Lineage::with_outputs_read`] is**: a record of the same steps, given the same input
    /// tokens, in which exactly the steps that `token_ids` speaks of learned their token.
    pub proof fn lemma_outputs_learned(self, token_ids: IMap<StepId, TensorDataV>)
        requires
            self.inv(),
            self.token_ids_like_input(token_ids),
        ensures
            self.with_outputs_read(token_ids).same_except_learned(self),
            self.with_outputs_read(token_ids).inv(),
            self.with_outputs_read(token_ids).requests() == self.requests(),
            forall|s: StepId| #[trigger]
                self.with_outputs_read(token_ids).learned().contains(s) == (self.learned().contains(
                    s,
                ) || self.token_for(token_ids, s) is Some),
            self.with_outputs_read(token_ids).known_requests().reqs == self.known_requests().reqs
                && self.with_outputs_read(token_ids).known_requests().steps.len()
                == self.known_requests().steps.len(),
            forall|s: StepId|
                s.0 < self.known_requests().steps.len() ==> #[trigger] line(
                    self.with_outputs_read(token_ids).known_requests().steps,
                    s,
                ) == if self.token_for(token_ids, s) is Some {
                    StepLine {
                        token: self.token_for(token_ids, s),
                        ..line(self.known_requests().steps, s)
                    }
                } else {
                    line(self.known_requests().steps, s)
                },
    {
        self.lemma_learned_below(token_ids, self.known_requests().steps.len());
        // A step with a feed parent is a step of the record.
        assert forall|s: StepId| #[trigger] self.token_for(token_ids, s) is Some implies s.0
            < self.known_requests().steps.len() by {
            self.lemma_filler(s);
        }
    }

    /// **The run goes on when outputs are read**: a step that learns its token was one whose chain
    /// the record did not know, and no name changes.
    pub proof fn lemma_went_on_read(self, token_ids: IMap<StepId, TensorDataV>)
        requires
            self.inv(),
            self.token_ids_like_input(token_ids),
        ensures
            self.with_outputs_read(token_ids).is_later_lineage_of(self),
            self.with_outputs_read(token_ids).no_old_step_unclaimed(self),
    {
        let (new, l) = (self.with_outputs_read(token_ids), schema_links(self.schema()));
        let (t, t2) = (self.known_requests(), new.known_requests());
        self.lemma_outputs_learned(token_ids);
        new.lemma_same_except_learned(self);
        Lineage::lemma_freed_same(self, new, self.step_graph().steps.len());
        lemma_seen(self.step_graph(), l, self.learned());
        self.lemma_kept();
        assert forall|n: int| 0 <= n < t.steps.len() implies line_filled_in(
            #[trigger] t.steps[n],
            t2.steps[n],
        ) by {
            let s = StepId(n as nat);
            assert(line(t2.steps, s) == t2.steps[n] && line(t.steps, s) == t.steps[n]);
            if self.token_for(token_ids, s) is Some {
                self.lemma_unread_unknown(s);
            }
        }
        reveal(Lineage::is_later_lineage_of);
    }

    /// The record does not know the chain of a step whose token nobody has read.
    proof fn lemma_unread_unknown(self, s: StepId)
        requires
            self.inv(),
            self.unread(s),
        ensures
            line(self.known_requests().steps, s).took is None,
    {
        let l = schema_links(self.schema());
        self.lemma_kept();
        lemma_seen(self.step_graph(), l, self.learned());
        lemma_steps_kept_parts(self.seen(), self.schema(), self.known_requests(), self.next_req);
        lemma_unknown(self.seen(), l, self.known_requests(), s);
    }

    /// The record is `old` but for what was learned: every live name, every step and every token
    /// given is the same.
    pub closed spec fn same_except_learned(self, old: Lineage) -> bool {
        self == (Lineage { learned: self.learned, known_requests: self.known_requests, ..old })
    }

    /// What stays when only learned tokens differ.
    pub proof fn lemma_same_except_learned(self, old: Lineage)
        requires
            self.same_except_learned(old),
        ensures
            self.name() == old.name() && self.number() == old.number(),
            self.schema() == old.schema() && self.step_graph() == old.step_graph(),
            self.next_req() == old.next_req() && self.requests().steps == old.requests().steps,
            self.step_in_unit() == old.step_in_unit(),
            forall|u: StepHandle| #[trigger]
                self.fact(u) == old.fact(u) && self.is_claimed(u) == old.is_claimed(u),
    {
    }

    /// **The host has read outputs**, and the record learns them. It asks for no live name, so it
    /// is always possible, and nothing runs. `token_ids` may be any tokens in the form of the
    /// input: that they are what those steps put out is not asked here, and the session that calls
    /// it has to ensure it.
    pub fn outputs_read(&mut self, Ghost(token_ids): Ghost<IMap<StepId, TensorDataV>>)
        requires
            old(self).inv(),
            old(self).token_ids_like_input(token_ids),
        ensures
            *final(self) == old(self).with_outputs_read(token_ids),
            final(self).inv(),
    {
        let ghost new = self.with_outputs_read(token_ids);
        proof {
            self.lemma_outputs_learned(token_ids);
        }
        self.learned = Ghost(new.learned@);
        self.known_requests = Ghost(new.known_requests@);
        proof {
            assert(*self == new);
        }
    }

    /// What `learn` is given, as the session checked it: `t` names a fed step whose tokens are not
    /// known, `before` the step before it on the input edge, whose tokens are; the line of `t`
    /// holds `token`; and verified code does not hold `t`.
    spec fn may_learn(&self, t: StepHandle, before: StepHandle, token: TensorDataV) -> bool {
        &&& self.fact(before) matches Some(b) && b.step is Some && b.token_ids is Some
        &&& self.fact(t) matches Some(f) && f.step is Some && f.token_ids is None && f.fed is Some
        &&& !self.is_claimed(t)
        &&& self.fed_token_known(t, token)
        &&& parent(
            self.step_graph(),
            self.fact_of(t).step->0,
            schema_links(self.schema()).input_edge,
        ) == self.fact_of(before).step
    }

    /// The step that `t` names was fed by the host, or its token was read since; and its line holds
    /// `token`.
    // verus-lint: allow(no-new-open-spec): what a caller of learn shows
    pub open spec fn fed_token_known(&self, t: StepHandle, token: TensorDataV) -> bool {
        self.fact(t) matches Some(f) && f.step matches Some(s) && {
            &&& self.learned().contains(s) || step_graph_feed_parent(
                self.step_graph(),
                schema_links(self.schema()),
                s,
            ) is None
            &&& line(self.known_requests().steps, s).token == Some(token)
        }
    }

    /// **The live step `t` learns the tokens of its chain**: those of the step before it, which
    /// `before` names, and then its own, `token_id`. Called in the order of a chain, each step
    /// learns its own.
    ///
    /// From then on the facts of `t` are those of a step that the host fed with `token_id`.
    /// Refused, with nothing changed, if `t` is no fed step or its tokens are known; if `before`
    /// does not name the step before it, or that one's tokens are not known; or if verified code
    /// holds `t`: the facts of a held step stay as they are.
    pub fn learn(&mut self, t: &StepHandle, before: &StepHandle, token_id: &[u8]) -> (r: Result<
        (),
        CallRefusal,
    >)
        requires
            old(self).inv(),
            old(self).fact(*t) is Some ==> old(self).fed_token_known(
                *t,
                record::input_token_at(old(self).schema(), token_id@, 0),
            ),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema() && final(self).step_graph() == old(
                self,
            ).step_graph() && final(self).learned() == old(self).learned(),
            final(self).next_req() == old(self).next_req() && final(self).requests() == old(
                self,
            ).requests() && final(self).step_in_unit() == old(self).step_in_unit(),
            final(self).is_later_lineage_of(*old(self)) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            // A name that named no live step names none now.
            forall|u: StepHandle| #[trigger]
                final(self).fact(u) is Some ==> old(self).fact(u) is Some,
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            match r {
                Ok(_) => old(self).fact(*before) matches Some(b) && b.token_ids matches Some(w)
                    && old(self).fact(*t) matches Some(f) && f.step matches Some(s) && {
                    &&& f.token_ids is None
                    &&& final(self).known_requests() == with_took(
                        old(self).known_requests(),
                        s,
                        input_tokens_of(old(self).schema(), w + token_id@),
                    )
                    &&& final(self).fact(*t) == Some(
                        StepFact { token_ids: Some(w + token_id@), fed: Some(token_id@), ..f },
                    )
                    &&& !final(self).is_claimed(*t)
                },
                Err(_) => *final(self) == *old(self),
            },
    {
        proof {
            self.lemma_went_on_itself();
            self.lemma_freed_itself();
        }
        let input = self.schema.input;
        if token_id.len() != self.schema.input_form.width {
            return Err(CallRefusal::OutOfRange);
        }
        let Some(from) = self.find(before) else {
            return Err(CallRefusal::NotLive);
        };
        let Some(line) = self.find(t) else {
            return Err(CallRefusal::NotLive);
        };
        let ghost was = self.slots@[t.slot as int].step->0;
        proof {
            assert(self.live_step_ok(was) && self.live_step_ok(
                self.slots@[before.slot as int].step->0,
            ));
        }
        if self.claimed[t.slot] {
            return Err(CallRefusal::StepClaimed);
        }
        let Some(token_ids) = self.slots.token_ids(before.slot) else {
            return Err(CallRefusal::NotCompleted);
        };
        if line.known || !line.was_fed || !self.schema.plain_input_token(token_id) {
            return Err(CallRefusal::BadBinding);
        }
        let Some(n) = from.step() else {
            return Err(CallRefusal::BadBinding);
        };
        if !line.numbered {
            return Err(CallRefusal::BadBinding);
        }
        proof {
            Lineage::lemma_schema_parts(self.schema);
            lemma_parent_known(
                self.step_graph@,
                self.schema,
                was.step->0,
                was.nums.parents->0,
                input as int,
            );
        }
        let follows = match self.slots.parent(t.slot, input) {
            Some(p) => p == n,
            None => false,
        };
        if !follows {
            return Err(CallRefusal::BadBinding);
        }
        let history = token_ids.then(token_id);
        proof {
            self.lemma_input_edge_at();
            assert(self.may_learn(
                *t,
                *before,
                record::input_token_at(self.schema(), token_id@, 0),
            ));
        }
        self.write_learned(t, Ghost(*before), token_id, history);
        Ok(())
    }

    /// Writes the learned tokens into the step's line and into the record.
    fn write_learned(
        &mut self,
        t: &StepHandle,
        Ghost(before): Ghost<StepHandle>,
        bytes: &[u8],
        history: History,
    )
        requires
            old(self).inv(),
            bytes@.len() == old(self).schema().input_form.width && old(self).may_learn(
                *t,
                before,
                record::input_token_at(old(self).schema(), bytes@, 0),
            ),
            history.wf() && history.seq() == old(self).fact_of(before).token_ids->0 + bytes@,
            plain_token_ids(old(self).schema(), bytes@),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema() && final(self).step_graph() == old(
                self,
            ).step_graph() && final(self).learned() == old(self).learned(),
            final(self).next_req() == old(self).next_req() && final(self).requests() == old(
                self,
            ).requests() && final(self).step_in_unit() == old(self).step_in_unit(),
            final(self).is_later_lineage_of(*old(self)) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            // A name that named no live step names none now.
            forall|u: StepHandle| #[trigger]
                final(self).fact(u) is Some ==> old(self).fact(u) is Some,
            forall|u: StepHandle| #[trigger]
                old(self).fact(u) is Some && u.place() != t.place() ==> final(self).keeps(
                    *old(self),
                    u,
                ),
            ({
                let (f, w) = (
                    old(self).fact_of(*t),
                    old(self).fact_of(before).token_ids->0 + bytes@,
                );
                &&& final(self).known_requests() == with_took(
                    old(self).known_requests(),
                    f.step->0,
                    input_tokens_of(old(self).schema(), w),
                )
                &&& final(self).fact(*t) == Some(
                    StepFact { token_ids: Some(w), fed: Some(bytes@), ..f },
                )
                &&& !final(self).is_claimed(*t)
            }),
    {
        let k = t.slot;
        let ghost s = self.fact_of(*t).step->0;
        let ghost tokens = input_tokens_of(self.schema, history.seq());
        let ghost token_id = bytes@;
        let ghost was = self.slots@[k as int].step->0;
        let ghost step = LiveStep { history: Some(history.seq()), fed: Some(token_id), ..was };
        self.slots.learn(k, bytes, history);
        self.known_requests = Ghost(with_took(self.known_requests@, s, tokens));
        proof {
            assert(self.slots@ =~= old(self).slots@.update(
                k as int,
                Slot { generation: t.generation, step: Some(step) },
            ));
            old(self).lemma_known_lines();
            old(self).lemma_step_in_run(*t);
            lemma_with_took(old(self).known_requests@, s, tokens);
            old(self).lemma_learned_inv(*self, *t, before, token_id, step);
            old(self).lemma_went_on_learned(*self, *t, before, token_id, tokens);
        }
    }

    /// The run goes on when `t` learns the tokens of its chain: a record that knew them already
    /// knew the same ones, and `t` stays the free name of the same step.
    proof fn lemma_went_on_learned(
        self,
        new: Lineage,
        t: StepHandle,
        before: StepHandle,
        token_id: Seq<u8>,
        tokens: Seq<TensorDataV>,
    )
        requires
            self.inv(),
            token_id.len() == self.schema().input_form.width && self.may_learn(
                t,
                before,
                record::input_token_at(self.schema(), token_id, 0),
            ),
            tokens == input_tokens_of(self.schema(), self.fact_of(before).token_ids->0 + token_id),
            new.name() == self.name() && new.schema() == self.schema() && new.step_graph()
                == self.step_graph(),
            new.known_requests() == with_took(
                self.known_requests(),
                self.fact_of(t).step->0,
                tokens,
            ),
            new.claimed@ == self.claimed@ && new.fact(t) is Some && new.fact(t)->0.step
                == self.fact(t)->0.step,
            new.slots@ == self.slots@.update(t.slot as int, new.slots@[t.slot as int])
                && new.slots@[t.slot as int].generation == self.slots@[t.slot as int].generation,
        ensures
            new.is_later_lineage_of(self),
            new.no_old_step_unclaimed(self),
    {
        let (l, s) = (schema_links(self.schema()), self.fact_of(t).step->0);
        let (q, q2) = (self.known_requests(), new.known_requests());
        self.lemma_may_learn(t, before, token_id);
        self.lemma_kept();
        self.lemma_seen_requests();
        self.lemma_step_in_run(t);
        self.lemma_known_lines();
        lemma_steps_kept_parts(self.seen(), self.schema(), q, self.next_req);
        lemma_rows_known(self.seen(), l, q, s, self.fact_of(before).step->0);
        lemma_with_took(q, s, tokens);
        assert forall|n: int| 0 <= n < q.steps.len() implies line_filled_in(
            #[trigger] q.steps[n],
            q2.steps[n],
        ) by {
            let x = StepId(n as nat);
            assert(line(q2.steps, x) == q2.steps[n] && line(q.steps, x) == q.steps[n]);
        }
        reveal(Lineage::is_later_lineage_of);
        let n = self.step_graph().steps.len();
        self.lemma_freed_itself();
        assert(new.unchanged_except_handle(self, t)) by {
            reveal(Lineage::unchanged_except_handle);
        }
        Lineage::lemma_freed_beside(self, self, new, t, n);
    }

    /// What the record says of `t` and `before`, and that their tokens are those that
    /// `lemma_rows_known` gives.
    proof fn lemma_may_learn(&self, t: StepHandle, before: StepHandle, token_id: Seq<u8>)
        requires
            self.inv(),
            token_id.len() == self.schema().input_form.width && self.may_learn(
                t,
                before,
                record::input_token_at(self.schema(), token_id, 0),
            ),
        ensures
            ({
                let (g, l, s, p) = (
                    self.schema(),
                    schema_links(self.schema()),
                    self.fact_of(t).step->0,
                    self.fact_of(before).step->0,
                );
                let w = self.fact_of(before).token_ids->0 + token_id;
                &&& rows_come(self.seen(), l, self.known_requests(), s, p)
                &&& input_tokens_from_parent(self.known_requests(), s, p) == input_tokens_of(g, w)
                &&& (w.len() as int) % (g.input_form.width as int) == 0
            }),
    {
        let (g, l) = (self.schema(), schema_links(self.schema()));
        self.lemma_kept();
        self.lemma_input_not_feed();
        Lineage::lemma_schema_parts(g);
        assert(self.slots@[t.slot as int].step is Some
            && self.slots@[before.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[t.slot as int].step->0) && self.live_step_ok(
            self.slots@[before.slot as int].step->0,
        ));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            before.slot as int,
        );
        lemma_seen(self.step_graph(), l, self.learned());
        lemma_token_rows(g, self.fact_of(before).token_ids->0, token_id);
    }

    /// The session with the tokens learned keeps its invariant.
    proof fn lemma_learned_inv(
        &self,
        new: Lineage,
        t: StepHandle,
        before: StepHandle,
        token_id: Seq<u8>,
        step: LiveStep,
    )
        requires
            self.inv(),
            plain_token_ids(self.schema(), token_id),
            new.valued == self.valued && new.known == self.known && new.aux_inputs
                == self.aux_inputs,
            token_id.len() == self.schema().input_form.width && self.may_learn(
                t,
                before,
                record::input_token_at(self.schema(), token_id, 0),
            ),
            ({
                let (s, w) = (
                    self.fact_of(t).step->0,
                    self.fact_of(before).token_ids->0 + token_id,
                );
                let was = self.slots@[t.slot as int].step->0;
                &&& step == (LiveStep { history: Some(w), fed: Some(token_id), ..was })
                &&& new.slots@ == self.slots@.update(
                    t.slot as int,
                    Slot { generation: t.generation, step: Some(step) },
                )
                &&& new.known_requests@ == with_took(
                    self.known_requests@,
                    s,
                    input_tokens_of(self.schema(), w),
                )
            }),
            new.slots.form() == self.slots.form(),
            new.number == self.number && new.schema == self.schema && new.next_req == self.next_req
                && new.claimed == self.claimed,
            new.input_complete == self.input_complete && new.free == self.free && new.step_graph
                == self.step_graph && new.steps == self.steps && new.inputs == self.inputs,
            new.table == self.table && new.learned == self.learned && new.given == self.given,
        ensures
            new.inv(),
    {
        let (g, l, k) = (self.schema(), schema_links(self.schema()), t.slot as int);
        let (s, w) = (self.fact_of(t).step->0, self.fact_of(before).token_ids->0 + token_id);
        let (q, q2, tokens) = (self.known_requests(), new.known_requests(), input_tokens_of(g, w));
        let was = self.slots@[k].step->0;
        let slot = Slot { generation: t.generation, step: Some(step) };
        assert(self.slots@[k].step is Some && self.live_step_ok(was));
        self.lemma_may_learn(t, before, token_id);
        self.lemma_kept();
        self.lemma_seen_requests();
        self.lemma_known_lines();
        self.lemma_input_edge_at();
        lemma_rows_known(self.seen(), l, q, s, self.fact_of(before).step->0);
        lemma_with_took(q, s, tokens);
        // The record: right for the seen graph, so for the run's, which has the same parents on the
        // input edge.
        lemma_seen(self.step_graph(), l, self.learned());
        lemma_requests_same(q2, self.seen(), self.step_graph(), l.input_edge);
        lemma_record_at(self.slots@, q, self.step_graph(), g, k);
        assert(in_form(line(q2.steps, s), g)) by {
            reveal(lines_in_form);
            assert(in_form(q.steps[s.0 as int], g));
        }
        lemma_learned_lines(self.step_graph(), q, q2, g, s);
        lemma_learned_slots(self.slots@, q, q2, self.step_graph(), g, s, k);
        assert(live_step_tied(step, q2, g));
        assert(record_ok(new.slots@, q2, self.step_graph(), g)) by {
            reveal(record_ok);
        }
        lemma_steps_learned(self.seen(), new.seen(), g, q, q2, self.next_req, s);
        lemma_like_learned(self.given@, q.steps, q2.steps, self.learned(), self.learned(), s);
        assert(!keys::valued(g.links(), keys::token_id_in(line(q2.steps, s).token->0))) by {
            reveal(plain_token_ids);
            vstd::arithmetic::div_mod::lemma_div_by_self(g.input_form.width as int);
            keys::lemma_plain_none(Seq::empty(), 0);
            if g.values@.len() == 0 {
                keys::lemma_plain_none(g.links(), keys::token_id_in(line(q2.steps, s).token->0));
            } else {
                assert(!keys::valued(
                    g.links(),
                    keys::token_id_in(record::input_token_at(g, token_id, 0)),
                ));
            }
        }
        self.lemma_learned_values(q2, s);
        // The slots.
        lemma_inputs_at(self.slots@, self.inputs@, self.next_req, g.input_form.width, k);
        lemma_inputs_set(self.slots@, self.inputs@, self.next_req, g.input_form.width, k, slot);
        lemma_ends_set(self.slots@, self.input_complete@, q, k, slot, self.input_complete@[k]);
        lemma_name_stays(self.slots@, k, slot);
        assert(self.input_complete@.update(k, self.input_complete@[k]) =~= self.input_complete@);
        lemma_ends_same(new.slots@, new.input_complete@, q, q2);
        assert(new.live_step_ok(step));
        assert forall|i: int| 0 <= i < new.slots@.len() implies ((
        #[trigger] new.slots@[i]).step matches Some(r) ==> new.live_step_ok(r)) by {
            if i != k {
                assert(new.slots@[i] == self.slots@[i]);
                assert(self.slots@[i].step matches Some(r) ==> self.live_step_ok(r));
            }
        }
        assert(new.table_ok()) by {
            assert forall|x: nat| #[trigger] new.table@@.contains_key(x) == new.in_table(x) by {
                assert(self.table@@.contains_key(x) == self.in_table(x));
            }
        }
        assert(new.free_ok()) by {
            assert forall|i: int| 0 <= i < new.free@.len() implies #[trigger] new.free@[i]
                < new.slots@.len() && new.slots@[new.free@[i] as int].step is None by {
                assert(self.slots@[self.free@[i] as int].step is None);
            }
        }
    }
}

} // verus!
