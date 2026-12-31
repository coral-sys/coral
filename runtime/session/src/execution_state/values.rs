//! **A record that computes values goes out** (`ExecutionState::values_go`): one step, for an
//! auxiliary input of a request whose value no unit holds, by the plan of its kind. The call does
//! not wait for the record. Every record after it may link its batched requests to this step,
//! whichever request brought the same bytes. The unit is a number of the record itself, like the
//! place of a copied page.
//!
//! **Any unit may be named.** A record before this one reads what the units held when it went,
//! since the device runs both in their order. A record after it is linked to what they hold then,
//! or is refused where a value that its batch tokens read is in no unit. So the choice of the unit
//! decides how often a value is computed again, and nothing about whose value a batch token reads.
//!
//! **No request waits for ever** (`ExecutionState::values_for`). The caller says, in the order in
//! which it serves them, which tokens of its prompt each request computes next. A unit is given to
//! a value that those tokens read, and is taken from one that no token of an earlier piece or of
//! the same piece reads. So the first request gets all that its piece reads, if the piece reads no
//! more values than there are units (`ExecutionState::piece_end`). Then the piece runs, and after
//! the last token of a value nobody holds its unit any more.
use super::*;
#[cfg(verus_keep_ghost)]
use super::clauses::*;
use super::record_kinds::Noted;
use super::runs::stopped_by;
#[cfg(verus_keep_ghost)]
use super::steps::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use super::steps::value::values_judged;
use super::steps::value::ValuesSent;
#[cfg(verus_keep_ghost)]
use super::steps::value_go::{
    env_of_value, aux_input_record_valid, lemma_aux_input_record_valid, lemma_value_asks,
    lemma_value_built, lemma_value_refused, lemma_value_went, step_of_value,
};
use super::submit::block::why_of;
use super::value_words::reads_aux_input;
#[cfg(verus_keep_ghost)]
use super::value_words::{lemma_value_found, lemma_value_numbered, value_env};
use coral_collections::ragged::{Ragged, RaggedRef};
use coral_runtime_execution::session::control::deliver::StepNote;
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
use coral_runtime_execution::session::startup::VerifiedStartup;
use coral_runtime_execution::session::path::build::StepInvocationInputs;
use coral_runtime_execution::session::path::calls::TokenInvocationTarget;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::submit_asks;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{request_table::table_next, steps_took::took_next};
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::step::block_belongs_to_side;
use coral_runtime_table_checks::staged_facts::{
    kept_block::rows::RequestInputWords, owned_rows::OwnedStores,
    record_group::CheckedStepInvocations, record_keys::InvocationKeys,
    record_states::UnitWordsByStore, rows_most::BatchNumbers,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{names_one, record_below, requests::HeldValue};
use coral_runtime_session_tables::lineage::ValueHolder;
use coral_runtime_session_tables::numbers::IntegerElements;
use coral_graph_ir::data::{NodeData, PickData};
use coral_plan_ir::data::AssertData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::links::Links;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepGraph;
use coral_spec::serving::request::ReqId;
use coral_runtime_plugin::plugin::aux_inputs::of_form;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;
pub use refused::ValuesRefused;

mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why a session of a rule that takes auxiliary inputs is not opened. `kind`: which, by its place
/// in the rule's links.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValuesRefused {
    /// The kind is one value for the whole request, and has no place in its prompt. Its number
    /// would have to stand in the key of every prompt token, which has 32 bits.
    WholeRequest {
        /// The kind.
        kind: usize,
    },
    /// A cache in the host's memory was asked for together with the kind, but a request that
    /// comes back is found by its tokens alone. The serving loop relies on this refusal too: it
    /// waits for a value's record as the oldest one in flight, and with such a cache the oldest
    /// could be a copy (`values_over` of coral-server-worker).
    HostCachePages {
        /// The kind.
        kind: usize,
    },
    /// No plan computes a value of the kind.
    NoPlan {
        /// The kind.
        kind: usize,
    },
    /// The tokens of one value of the kind are computed together, and no plan takes so many in
    /// one record.
    TooWide {
        /// The kind.
        kind: usize,
        /// How many prompt tokens a value has.
        tokens: u64,
        /// The most batch tokens of a plan.
        most: u64,
    },
    /// The tokens of one value of the kind are computed together, and are more than a window of
    /// the graph through which such tokens are read. A kernel begins such a read at the window
    /// of the token's own position, so it would leave out the first of them.
    WiderThanWindow {
        /// The kind.
        kind: usize,
        /// How many prompt tokens a value has.
        tokens: u64,
        /// How many positions the window has.
        window: u64,
    },
}

} // verus!
}

verus! {

/// **Whether the session can serve the kinds of value of its rule `l`.** `has_host_cache`: a cache
/// in the host's memory was asked for. If the rule has no kind, nothing is looked at. No proof
/// relies on it: a session that was opened all the same would refuse each request with a value, and
/// give no other a wrong answer.
pub(super) fn check_values<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>, l: &Links, has_host_cache: bool) -> (r: Result<
    (),
    ValuesRefused,
>) {
    if l.aux_input_kinds.is_empty() {
        return Ok(());
    }
    o.facts();
    let d = o.deployment().data();
    proof {
        assert(o.spec_opened_plans().spec_plans().len() == d.plans@.len()) by {
            reveal(coral_runtime_execution::session::opened_plans::plans_opened);
        }
    }
    let mut kind: usize = 0;
    while kind < l.aux_input_kinds.len()
        invariant
            *d == o.served().raw() && o.spec_opened_plans().spec_plans().len() == d.plans@.len(),
        decreases l.aux_input_kinds@.len() - kind,
    {
        let b = &l.aux_input_kinds[kind];
        let Some(places) = &b.places else {
            return Err(ValuesRefused::WholeRequest { kind });
        };
        if has_host_cache {
            return Err(ValuesRefused::HostCachePages { kind });
        }
        let (mut made, mut most) = (false, 0u64);
        let mut q: usize = 0;
        while q < d.plans.len()
            invariant
                *d == o.served().raw() && o.spec_opened_plans().spec_plans().len()
                    == d.plans@.len(),
            decreases d.plans@.len() - q,
        {
            let po = o.plans().plan(q);
            match po.plan_invocation_kind() {
                InvocationKind::TakesValue => made = made || entry_facts_name_leaf(
                    &d.plans[q].entry,
                    b.leaf.0,
                ),
                InvocationKind::Tokens => {
                    if let Some(ps) = po.params() {
                        let ranges = &d.plans[q].frame.params;
                        if ps.names.steps < ranges.len() as u64 {
                            let tokens = ranges[ps.names.steps as usize].1;
                            if tokens > 0 && tokens as u64 > most {
                                most = tokens as u64;
                            }
                        }
                    }
                },
                _ => {},
            }
            q += 1;
        }
        if !made {
            return Err(ValuesRefused::NoPlan { kind });
        }
        if places.together && places.rows > most {
            return Err(ValuesRefused::TooWide { kind, tokens: places.rows, most });
        }
        if places.together {
            if let Some(window) = window_below(&d.reference_graph.nodes, places.rows) {
                return Err(ValuesRefused::WiderThanWindow { kind, tokens: places.rows, window });
            }
        }
        kind += 1;
    }
    Ok(())
}

/// A window through which a node reads the steps of its reader's group, and which has fewer than
/// `tokens` steps.
fn window_below(nodes: &[NodeData], tokens: u64) -> (r: Option<u64>) {
    let mut n: usize = 0;
    while n < nodes.len()
        decreases nodes@.len() - n,
    {
        let inputs = &nodes[n].inputs;
        let mut i: usize = 0;
        while i < inputs.len()
            decreases inputs@.len() - i,
        {
            if let (PickData::Group, Some(hi)) = (&inputs[i].pick, inputs[i].hi) {
                if hi < tokens {
                    return Some(hi);
                }
            }
            i += 1;
        }
        n += 1;
    }
    None
}

/// Some entry fact is about node `leaf`: the plan takes in its value.
fn entry_facts_name_leaf(entry: &[AssertData], leaf: u64) -> (b: bool) {
    let mut x: usize = 0;
    while x < entry.len()
        decreases entry@.len() - x,
    {
        if let AssertData::Stores { target, .. } = &entry[x] {
            if target.node.base.0 == leaf {
                return true;
            }
        }
        x += 1;
    }
    false
}

/// A value to compute: the `at`-th auxiliary input of request `req`, in the order of its prompt,
/// and the unit that it goes to.
#[derive(Clone, Copy)]
pub struct NextValue {
    /// The request's number.
    pub req: u64,
    /// Which of its values.
    pub at: usize,
    /// The unit, of the store of the value's kind.
    pub unit: u32,
}

/// The tokens of its prompt that request `req` computes next: from `from` on, before `to`.
#[derive(Clone, Copy)]
pub struct PieceNext {
    /// The request's number.
    pub req: u64,
    /// Its first token that has not run.
    pub from: usize,
    /// One past the last token of the piece.
    pub to: usize,
}

/// **A unit of kind `kind`, one of `units`, that a value of piece `i` may go to**: one that holds
/// nothing, else one that no piece reads, else one that only a piece after `i` reads; among
/// several, the one whose value was computed first. `reads[p]`: the numbers of the values that
/// piece `p` reads. `None`: pieces up to this one read what each unit holds.
fn free_unit(
    held: &[ValueHolder],
    kind: usize,
    units: u32,
    reads: RaggedRef<'_, u32>,
    i: usize,
) -> (u: Option<u32>) {
    let mut u: u32 = 0;
    while u < units
        decreases units - u,
    {
        let mut x: usize = 0;
        while x < held.len() && !(held[x].kind == kind && held[x].unit == u)
            invariant
                x <= held@.len(),
            decreases held@.len() - x,
        {
            x += 1;
        }
        if x == held.len() {
            return Some(u);
        }
        u += 1;
    }
    // Those that no piece reads come first, then those that only a later one does.
    match unread_unit(held, kind, units, reads, reads.rows()) {
        Some(u) => Some(u),
        None => unread_unit(held, kind, units, reads, i.saturating_add(1)),
    }
}

/// The unit whose value was computed first of those that none of the first `n` pieces reads.
fn unread_unit(
    held: &[ValueHolder],
    kind: usize,
    units: u32,
    reads: RaggedRef<'_, u32>,
    n: usize,
) -> (u: Option<u32>) {
    let mut x: usize = 0;
    while x < held.len()
        decreases held@.len() - x,
    {
        if held[x].kind == kind && held[x].unit < units && !read_by(reads, n, held[x].number) {
            return Some(held[x].unit);
        }
        x += 1;
    }
    None
}

/// One of the first `n` pieces reads the value of number `number`.
fn read_by(reads: RaggedRef<'_, u32>, n: usize, number: u32) -> (b: bool) {
    let mut p: usize = 0;
    while p < n && p < reads.rows()
        decreases reads@.len() - p,
    {
        let row = reads.row(p);
        let mut x: usize = 0;
        while x < row.len()
            decreases row@.len() - x,
        {
            if row[x] == number {
                return true;
            }
            x += 1;
        }
        p += 1;
    }
    false
}

/// The value that a record is to compute, as the session has it: its batch entry, the leaf that
/// takes it in, its elements where the request has them, and what the step holds.
pub(super) struct ValueGoes {
    /// Its batch entry, of one step.
    pub(super) request: BatchEntry,
    /// The leaf that takes it in.
    pub(super) leaf: NodeIx,
    /// Its elements, where the request has them.
    pub(super) words: IntegerElements,
    /// The kind.
    pub(super) kind: usize,
    /// The number of the value.
    pub(super) number: u32,
    /// The bytes that the number names.
    pub(super) data: Ghost<TensorDataV>,
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// Plan `plan` computes values of kind `kind`: the unit of a record is noted as one of that
    /// kind. Refused: no such plan, one that computes no value, and one of another kind of them.
    fn check_aux_input_plan(&self, plan: u32, kind: usize) -> (r: Result<usize, CallRefusal>)
        requires
            self.holds(),
        ensures
            r matches Ok(q) ==> q == plan && q < self.path.view().opened.0.spec_plans().len()
                && self.path.view().opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is TakesValue
                && self.path.view().opened.0.spec_plans()[q as int].spec_computed_value_kind()
                == Some(kind as u64),
    {
        proof {
            self.lemma_plans();
            reveal(coral_runtime_execution::session::startup::step_facts::StepFacts::right);
        }
        let q = plan as usize;
        if q >= self.path.startup_ref().step_facts().plan_count() {
            return Err(CallRefusal::OutOfRange);
        }
        let po = self.path.startup_ref().plans().plan(q);
        match (po.plan_invocation_kind(), po.computed_value_kind()) {
            (InvocationKind::TakesValue, Some(made)) if made == kind as u64 => Ok(q),
            _ => Err(CallRefusal::BadBinding),
        }
    }

    /// The pieces that a caller names. Those of another session's requests are left out.
    pub(super) fn pieces_of(&self, next: &[(super::names::ReqName, u32, u32)]) -> (ps: Vec<
        PieceNext,
    >) {
        let mut out: Vec<PieceNext> = Vec::with_capacity(next.len());
        let mut i: usize = 0;
        while i < next.len()
            decreases next@.len() - i,
        {
            if next[i].0.session == self.session_num {
                out.push(
                    PieceNext {
                        req: next[i].0.number,
                        from: next[i].1 as usize,
                        to: next[i].2 as usize,
                    },
                );
            }
            i += 1;
        }
        out
    }

    /// The values of kind `kind` that piece `p` reads, in the order of the prompt, each by its
    /// place among all auxiliary inputs of the request. One that the prompt has twice is listed
    /// twice.
    fn aux_inputs_read_by(&self, p: PieceNext, kind: usize) -> (at: Vec<usize>)
        requires
            self.handle.inv(),
    {
        let mut out: Vec<usize> = Vec::new();
        let kinds = &self.delivery.links_ref().aux_input_kinds;
        let Some(vs) = self.handle.aux_inputs_of(ReqId(p.req)) else {
            return out;
        };
        let rows = if kind < kinds.len() {
            match &kinds[kind].places {
                Some(x) => x.rows,
                None => return out,
            }
        } else {
            return out;
        };
        let mut i: usize = 0;
        while i < vs.len()
            decreases vs@.len() - i,
        {
            // Its tokens are `token_index .. token_index + rows`.
            if vs[i].kind == kind && vs[i].token_index < p.to && (vs[i].token_index >= p.from || ((
            p.from - vs[i].token_index) as u64) < rows) {
                out.push(i);
            }
            i += 1;
        }
        out
    }

    /// Every value of kind `kind` that piece `p` reads has a unit now.
    pub(super) fn aux_inputs_ready(&self, p: PieceNext, kind: usize) -> (b: bool)
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        let at = self.aux_inputs_read_by(p, kind);
        let Some(vs) = self.handle.aux_inputs_of(ReqId(p.req)) else {
            // The request has text alone.
            return true;
        };
        let mut i: usize = 0;
        while i < at.len()
            invariant
                self.handle.inv(),
            decreases at@.len() - i,
        {
            if at[i] < vs.len() && self.handle.value_unit(
                kind,
                vs[at[i]].value.number(),
            ).is_none() {
                return false;
            }
            i += 1;
        }
        true
    }

    /// **How far a piece of a prompt goes if it may read no more than `units` values of kind
    /// `kind`**: `p.to`, or the first token of the value that is one too many. A session that has
    /// as many units as a longer piece reads takes the whole piece.
    pub(super) fn piece_end(&self, p: PieceNext, kind: usize, units: u32) -> (to: usize)
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        let at = self.aux_inputs_read_by(p, kind);
        let Some(vs) = self.handle.aux_inputs_of(ReqId(p.req)) else {
            return p.to;
        };
        let mut seen: Vec<u32> = Vec::new();
        let mut i: usize = 0;
        while i < at.len()
            decreases at@.len() - i,
        {
            if at[i] < vs.len() {
                let (token_index, number) = (vs[at[i]].token_index, vs[at[i]].value.number());
                let mut x: usize = 0;
                while x < seen.len() && seen[x] != number
                    decreases seen@.len() - x,
                {
                    x += 1;
                }
                if x >= seen.len() {
                    if seen.len() as u64 >= units as u64 {
                        return token_index;
                    }
                    seen.push(number);
                }
            }
            i += 1;
        }
        p.to
    }

    /// The auxiliary inputs of requests that are over are let go. What the units hold stays, for
    /// the next request that has the same.
    fn values_over(&mut self)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            final(self).fault == old(self).fault && final(self).next_record() == old(
                self,
            ).next_record() && final(self).in_flight() == old(self).in_flight(),
    {
        let ghost start = *self;
        proof {
            super::grown::lemma_grew_same(*self);
            self.lemma_engine_inv();
        }
        let kept = self.handle.requests_with_aux_inputs();
        let mut i: usize = 0;
        while i < kept.len()
            invariant
                self.holds() && self.grew(&start) && self.same_clients(&start),
                self.fault == start.fault && self.next_record() == start.next_record()
                    && self.in_flight() == start.in_flight(),
            decreases kept@.len() - i,
        {
            let q = ReqId(kept[i].0);
            // They stand under the client's number, and all runs of the request read them: until
            // the client is over.
            if !self.delivery.emit_ref().is_live(&q) {
                let ghost old = *self;
                proof {
                    old.lemma_unchanged_session();
                    old.lemma_engine_inv();
                }
                self.handle.let_go(q);
                proof {
                    self.lemma_engine_transition(old);
                    super::grown::lemma_grew_trans(start, old, *self);
                    assert forall|x: ReqId| #[trigger] self.live(x) == start.live(x) by {
                        assert(old.live(x) == start.live(x));
                    }
                }
            }
            i += 1;
        }
    }

    /// **A record computes the next value that the pieces `next` read and that no unit holds**: of
    /// kind `kind`, by plan `plan`, which leaves it in one of the `units` units of the store.
    /// `next`: which tokens the requests compute next, in the order in which they are served.
    /// `None`: every value that they read has a unit, or no unit is free for the first value that
    /// has none; then the pieces before it run first.
    ///
    /// # Errors
    /// As [`Self::values_go`].
    pub(super) fn values_for(
        &mut self,
        plan: u32,
        kind: usize,
        units: u32,
        next: &[PieceNext],
    ) -> (r: Result<Option<super::names::InvocationId>, CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            r matches Ok(Some(k)) ==> k.0 == old(self).next_record() && final(self).next_record()
                == k.0 + 1,
            r matches Ok(None) ==> final(self).next_record() == old(self).next_record(),
            final(self).fault is None ==> old(self).fault is None,
    {
        let ghost start = *self;
        self.values_over();
        let ghost mid = *self;
        proof {
            super::grown::lemma_grew_same(*self);
        }
        match self.value_next(kind, units, next) {
            None => Ok(None),
            Some(a) => {
                let r = self.values_go(plan, a);
                proof {
                    super::grown::lemma_grew_trans(start, mid, *self);
                }
                match r {
                    Ok(k) => Ok(Some(super::names::InvocationId(k))),
                    Err(e) => Err(e),
                }
            },
        }
    }

    /// The value to compute next, and its unit: the first that a piece reads and no unit holds.
    fn value_next(&self, kind: usize, units: u32, next: &[PieceNext]) -> (a: Option<NextValue>)
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        // The numbers that each piece reads, and the first of them that no unit holds.
        let mut reads: Ragged<u32> = Ragged::with_capacity(next.len(), next.len());
        let mut lacks: Option<(usize, usize)> = None;
        let mut i: usize = 0;
        while i < next.len()
            invariant
                self.handle.inv(),
                lacks matches Some(x) ==> x.0 < next@.len(),
            decreases next@.len() - i,
        {
            let at = self.aux_inputs_read_by(next[i], kind);
            reads.open_row();
            if let Some(vs) = self.handle.aux_inputs_of(ReqId(next[i].req)) {
                let mut j: usize = 0;
                while j < at.len()
                    invariant
                        self.handle.inv() && i < next@.len() && reads@.len() > 0,
                        lacks matches Some(x) ==> x.0 < next@.len(),
                    decreases at@.len() - j,
                {
                    if at[j] < vs.len() {
                        let number = vs[at[j]].value.number();
                        if lacks.is_none() && self.handle.value_unit(kind, number).is_none() {
                            lacks = Some((i, at[j]));
                        }
                        reads.push_item(number);
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        let (i, at) = lacks?;
        let unit = free_unit(self.handle.values_held(), kind, units, reads.as_ref(), i)?;
        Some(NextValue { req: next[i].req, at, unit })
    }

    /// The batch entry of the record that computes `a`, and what its leaf takes in. `n0`: how many
    /// steps the run has. Refused: a request that is over or has fewer auxiliary inputs, a value
    /// that a unit holds already, one of another form than its kind, and one that is no list of
    /// integers.
    fn value_asked(&self, a: NextValue, n0: usize) -> (r: Result<ValueGoes, CallRefusal>)
        requires
            self.holds(),
        ensures
            r matches Ok(x) ==> aux_input_record_valid(*self, x, n0 as nat),
    {
        proof {
            self.lemma_engine_inv();
        }
        let kinds = &self.delivery.links_ref().aux_input_kinds;
        let Some(vs) = self.handle.aux_inputs_of(ReqId(a.req)) else {
            return Err(CallRefusal::NotLive);
        };
        if a.at >= vs.len() {
            return Err(CallRefusal::OutOfRange);
        }
        let v = &vs[a.at];
        let (kind, number) = (v.kind, v.value.number());
        if kind >= kinds.len() || self.handle.value_unit(kind, number).is_some() {
            return Err(CallRefusal::BadBinding);
        }
        if !of_form(&v.value.data().as_ref(), &kinds[kind]) {
            return Err(CallRefusal::BadBinding);
        }
        let Some(words) = v.value.integer_elements() else {
            return Err(CallRefusal::BadBinding);
        };
        let x = ValueGoes {
            request: BatchEntry {
                first: n0,
                count: 1,
                old: 0,
                gives: OutputSteps::none(),
                way: None,
                chain: Ghost(Seq::empty().push(StepId(n0 as nat))),
            },
            leaf: kinds[kind].leaf,
            words,
            kind,
            number,
            data: Ghost(v.value.spec_data()),
        };
        proof {
            lemma_value_found(*self, *v, kinds@[kind as int], x, n0);
        }
        Ok(x)
    }

    /// **One record of plan `plan` computes the value `a`**, in its unit. The answer is its number.
    ///
    /// # Errors
    /// Refused: the plan computes no value, as many records as may be are in flight, or what
    /// `value_asked` and the plan's facts refuse. Nothing changed then. After any other error the
    /// session has stopped.
    #[allow(clippy::match_single_binding, clippy::vec_init_then_push, reason = "Verus reads a plain match, and a push and not the vec macro")]
    pub(super) fn values_go(&mut self, plan: u32, a: NextValue) -> (r: Result<u64, CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).same_clients(
                &*old(self),
            ),
            final(self).fault is None ==> old(self).fault is None,
            r is Ok ==> final(self).fault is None,
            r matches Ok(k) ==> k == old(self).next_record() && final(self).next_record() == k + 1
                && final(self).in_flight() == old(self).in_flight() + 1,
            r matches Err(CallErr::Refused(_)) ==> *final(self) == (ExecutionState {
                path: final(self).path,
                ..*old(self)
            }) && final(self).path.view() == old(self).path.view(),
    {
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        proof {
            super::grown::lemma_grew_same(*self);
            self.lemma_engine_inv();
        }
        self.check_runs()?;
        if self.path.step_submissions_in_flight() >= self.path.depth() || self.path.next_record()
            >= u64::MAX - 1 {
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        let n0 = match self.handle.steps_made() {
            Some(n) => n,
            None => return Err(CallErr::Refused(CallRefusal::Full)),
        };
        if n0 == usize::MAX || n0 as u64 == u64::MAX {
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        let x = match self.value_asked(a, n0) {
            Ok(x) => x,
            Err(why) => return Err(CallErr::Refused(why)),
        };
        let q = match self.check_aux_input_plan(plan, x.kind) {
            Ok(q) => q,
            Err(why) => return Err(CallErr::Refused(why)),
        };
        let ran = n0 as u64 + 1;
        let ghost x0 = x;
        let (row, leaf, words, kind, number, data) = match x {
            ValueGoes { request, leaf, words, kind, number, data } => (
                request,
                leaf,
                words,
                kind,
                number,
                data,
            ),
        };
        // The plan takes this value in and nothing else, whole and in the value's own number
        // format.
        let run = RequestInputWords::Value(words.bytes(), words.kind());
        let Some(to) = self.path.inputs(q) else {
            return Err(CallErr::Refused(CallRefusal::BadBinding))
        };
        if !reads_aux_input(to, leaf, &run) {
            return Err(CallErr::Refused(CallRefusal::BadBinding));
        }
        let ghost inputs = (to.0@, to.1);
        let mut requests: Vec<BatchEntry> = Vec::with_capacity(1);
        requests.push(row);
        let mut runs: Vec<RequestInputWords<'_>> = Vec::with_capacity(1);
        runs.push(run);
        let batch = Batch {
            requests,
            load: Ghost(StepId(0)),
            held: Ghost(Map::empty().insert((kind as nat, a.unit as nat), StepId(n0 as nat))),
        };
        let keys = InvocationKeys::Tokens(&batch);
        let none = UnitWordsByStore::new();
        let step = StepInvocationInputs {
            keys: &keys,
            pages: &[],
            runs: runs.as_slice(),
            late: &[],
            values: &[],
            // What the leaf holds: the value itself.
            env: Ghost(value_env(n0 as nat, leaf, data@)),
            fed: &[],
            links: Ghost(Seq::empty()),
            buffer_part: a.unit,
            feed: None,
            words: &none,
            // Its batch entry reads no value: it makes one.
            aux_inputs: &[],
            owned: OwnedStores { pages: &[], units: 0 },
            // One batch entry of one step, which gives no output.
            batch_limits: BatchNumbers {
                requests: 1,
                steps: 1,
                outputs: 0,
                count: 1,
                least: 1,
                end: 1,
            },
        };
        proof {
            assert(batch.requests@ =~= seq![x0.request] && step.runs@ =~= seq![run]);
            lemma_aux_input_record_valid(old, x0, n0 as nat);
            assert(step_of_value(step, (x0, a.unit, batch), n0 as nat)) by {
                reveal(step_of_value);
            }
            old.lemma_value_places_match(q as int, x0.kind as int, batch, step.env@);
            lemma_value_numbered(
                old.path.view().kept_sides(),
                q as int,
                step,
                (x0, batch, inputs, run),
                n0 as nat,
            );
            lemma_value_asks(old, q, step, (x0, a.unit, batch));
        }
        let c = match self.path.build(&step, q) {
            Ok(c) => c,
            Err(f) => {
                proof {
                    lemma_value_refused(*self, old, w);
                }
                return Err(CallErr::Refused(why_of(&f)));
            },
        };
        let ghost s0 = lemma_value_built(old, *self, q, step, (x0, a.unit, batch), ran, c);
        self.value_sent(c, (q, ran), (kind, number, a.unit), Ghost(old), Ghost(w), Ghost(s0))
    }

    /// **The record `c` that was built for a value goes out**: of plan `at.0`, after which the run
    /// has `at.1` steps; `of`: the kind, the number of the value and its unit. `was`: the session
    /// before the call; `w`: its run; `s0`: the record as it was built.
    fn value_sent(
        &mut self,
        c: CheckedStepInvocations,
        at: (usize, u64),
        of: (usize, u32, u32),
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
        Ghost(s0): Ghost<ValuesSent>,
    ) -> (r: Result<u64, CallErr>)
        requires
            was.holds() && was.is_run(w) && was.fault is None && was.path.view().next < u64::MAX,
            *old(self) == (ExecutionState { path: old(self).path, ..was }) && old(self).path.view()
                == was.path.view() && old(self).path.table() == was.path.table() && old(
                self,
            ).path.startup() == was.path.startup() && old(self).path.inv(),
            values_judged(was, s0) && s0.c == c && s0.plan == at.0 && s0.ran == at.1 && at.1
                == was.handle.steps().step_graph().steps.len() + 1 && s0.tables.0
                == was.path.table(),
            s0.value == (HeldValue { kind: of.0 as nat, number: of.1 as nat, data: s0.value.data })
                && s0.unit == of.2 as nat,
            env_of_value(
                s0,
                was.links(),
                was.path.startup().served().pe().codecs,
                was.handle.steps().step_graph().steps.len(),
            ),
            block_belongs_to_side(c.record(), old(self).path.view().fixed) && submit_asks(
                old(self).path.view(),
                old(self).path.table(),
                c,
            ),
            was.own.right() && readouts_holds(was.reads) && was.reads.next_record()
                == was.path.view().next,
            was.handle.inv() && names_one(was.handle.steps().names(), of.1 as nat, s0.value.data),
        ensures
            final(self).holds() && final(self).grew(&was) && final(self).same_clients(&was),
            r is Ok ==> final(self).fault is None,
            r matches Ok(k) ==> k == was.next_record() && final(self).next_record() == k + 1
                && final(self).in_flight() == was.in_flight() + 1,
            r matches Err(CallErr::Refused(_)) ==> *final(self) == (ExecutionState {
                path: final(self).path,
                ..was
            }) && final(self).path.view() == was.path.view(),
    {
        let ghost old = was;
        let k = self.path.next_record();
        // The device waits for the record, and nothing of it reads the link. But the link comes
        // first here, since its refusal would come too late after the launch. `value_asked` looked
        // for all that the link refuses.
        if let Err(why) = self.handle.link_value(of.0, of.1, of.2, Ghost(s0.value.data)) {
            self.path.give_back(c);
            proof {
                lemma_value_refused(*self, old, w);
            }
            return Err(CallErr::Refused(why));
        }
        let ghost linked = self.handle;
        let sent = self.path.submit(
            c,
            TokenInvocationTarget { plan: at.0, steps: Ghost(s0.at().steps@) },
        );
        self.own.skip(Ghost(1nat));
        let ghost listed = self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1;
        self.kinds.note(
            Ghost(
                if listed {
                    old.kinds@.push(s0.kind())
                } else {
                    old.kinds@
                },
            ),
            Noted::Other,
        );
        let ghost (n, steps, l) = (self.ran(), self.handle.steps(), old.links());
        self.table = Ghost(
            table_next(
                w.m,
                record_below(steps.requests(), n),
                StepGraph { steps: steps.step_graph().steps.take(n as int), ..steps.step_graph() },
                l,
            ),
        );
        self.took = Ghost(
            took_next(steps, w, l, leaf_value_rules::<L::Ops, R>(old.handle.rule()), n),
        );
        if let Err(ended) = sent {
            let why = stopped_by(ended);
            self.stop(why);
            proof {
                lemma_value_went(
                    SessionTransition { old, new: *self, w, w2: w },
                    ValuesSent { tables: (old.path.table(), self.path.table()), r: sent, ..s0 },
                    s0,
                    linked,
                );
            }
            return Err(CallErr::Stopped(why));
        }
        let nobody: Vec<(StepNote, u32)> = Vec::new();
        self.reads.note(Some(at.0), at.1, nobody);
        proof {
            lemma_value_went(
                SessionTransition { old, new: *self, w, w2: w },
                ValuesSent { tables: (old.path.table(), self.path.table()), r: sent, ..s0 },
                s0,
                linked,
            );
        }
        Ok(k)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn ragged(rows: &[&[u32]]) -> Ragged<u32> {
        let mut all = Ragged::new();
        for r in rows {
            all.push_row(r);
        }
        all
    }

    /// A device with units, and the pieces that wait for it: each piece reads some values, and once
    /// units hold all of them it runs. It returns how many values were computed, and fails where no
    /// piece can go on.
    fn served(units: u32, requests: &[&[&[u32]]]) -> usize {
        let mut held: Vec<ValueHolder> = Vec::new();
        let mut at: Vec<usize> = vec![0; requests.len()];
        let mut made = 0;
        loop {
            let open: Vec<usize> = (0..requests.len())
                .filter(|r| at[*r] < requests[*r].len())
                .collect();
            if open.is_empty() {
                return made;
            }
            let reads = ragged(
                &open
                    .iter()
                    .map(|r| requests[*r][at[*r]])
                    .collect::<Vec<_>>(),
            );
            let lies = |held: &[ValueHolder], n: u32| held.iter().any(|v| v.number == n);
            let lacks = (0..reads.rows()).find_map(|p| {
                reads
                    .row(p)
                    .iter()
                    .find(|n| !lies(&held, **n))
                    .map(|n| (p, *n))
            });
            let unit = lacks
                .and_then(|(p, n)| free_unit(&held, 0, units, reads.as_ref(), p).map(|u| (n, u)));
            if let Some((number, unit)) = unit {
                held.retain(|v| v.unit != unit);
                held.push(ValueHolder {
                    kind: 0,
                    number,
                    step: made,
                    unit,
                });
                made += 1;
                assert!(made < 100, "values are computed again and again");
                continue;
            }
            // No value can be computed: a piece that has all that it reads must be there to run, or
            // everything waits for ever.
            let ready = (0..reads.rows()).find(|p| reads.row(*p).iter().all(|n| lies(&held, *n)));
            at[open[ready.expect("a request goes on")]] += 1;
        }
    }

    #[test]
    fn a_request_with_more_values_than_units_gets_them_all() {
        assert_eq!(served(2, &[&[&[1], &[2], &[3]]]), 3);
        // Two in one piece, and one after them.
        assert_eq!(served(2, &[&[&[1, 2], &[3]]]), 3);
    }

    #[test]
    fn two_requests_that_need_both_units_end_one_after_the_other() {
        // Each piece reads two values, so neither could run beside the other.
        assert_eq!(served(2, &[&[&[1, 2]], &[&[3, 4]]]), 4);
        assert_eq!(served(2, &[&[&[1], &[2]], &[&[3], &[4]]]), 4);
        // The second needs both units while the first still reads one: it gets its second value
        // only once the first ran, and does not push out its own first one.
        assert_eq!(served(2, &[&[&[1]], &[&[2, 3]]]), 3);
        // A third one reads what the first read.
        assert_eq!(served(2, &[&[&[1, 2]], &[&[3, 4]], &[&[1, 2]]]), 6);
    }

    #[test]
    fn a_value_that_a_later_piece_reads_stays_while_another_unit_can_go() {
        let v = |number, unit| ValueHolder {
            kind: 0,
            number,
            step: 0,
            unit,
        };
        let held = [v(1, 0), v(2, 1)];
        // Nobody reads 2 any more, and the second piece reads 1.
        assert_eq!(
            free_unit(&held, 0, 2, ragged(&[&[3], &[1]]).as_ref(), 0),
            Some(1)
        );
        // Both are read later: a value of the first piece still gets a unit. For the second piece
        // none is left.
        assert_eq!(
            free_unit(&held, 0, 2, ragged(&[&[3], &[1, 2]]).as_ref(), 0),
            Some(0)
        );
        assert_eq!(
            free_unit(&held, 0, 2, ragged(&[&[1, 2], &[3]]).as_ref(), 1),
            None
        );
        // The first piece reads 1 beside the value that it lacks: 1 stays, though it was computed
        // first, and the later piece's 2 goes.
        assert_eq!(
            free_unit(&held, 0, 2, ragged(&[&[1, 3], &[2]]).as_ref(), 0),
            Some(1)
        );
        // It reads both, and the one that it lacks: no unit is left for it.
        assert_eq!(
            free_unit(&held, 0, 2, ragged(&[&[1, 2, 3]]).as_ref(), 0),
            None
        );
        // A unit that holds nothing goes first.
        assert_eq!(
            free_unit(&held, 0, 3, ragged(&[&[1, 2], &[3]]).as_ref(), 1),
            Some(2)
        );
    }
}
