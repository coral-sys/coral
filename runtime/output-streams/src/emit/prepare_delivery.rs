//! Preparing a delivery: the facts a caller proves about candidates (`candidates_ok`) and a first
//! output (`first_ok`), the rule's `commit`, the gate and the rule's `cut` (`prepare`), and the
//! engine's half of the entry it makes (`lemma_judged`).
use coral_runtime_plugin::plugin::step_rule::Few;
use super::gate::through;
#[cfg(verus_keep_ghost)]
use super::history::{has_delivery, lemma_push};
use super::RequestDeliveryState;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::End;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::request::Served;

verus! {

/// **The candidates' facts** that the caller (the record's handle) proves: they are well formed and
/// as many as the rule takes; the values put into their steps, if any, passed the rule's check
/// (`feed_ok`); they were linked as the rule's links say; they ran in `record`, which emitted their
/// outputs at the links' output node; and each is one of its request's own steps. Opaque: emit's
/// steps pass it along, and the caller reveals it to prove it.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the caller proves each clause from its own tables
pub open spec fn candidates_ok<O: OpList, R: StepRule<O>>(
    rule: &R,
    w: Served,
    h: Deliveries<R::ReqState>,
    record: nat,
    c: GhostCandidates,
) -> bool {
    let l = R::links(rule.words());
    &&& c.wf()
    &&& 1 <= c.len() <= rule.width()
    &&& c.fed matches Some(f) ==> rule.feed_ok(c.last, c.up, f)
    &&& linked(w.r.step_graph, l, h, c)
    &&& fed_ok(w.sem, w.r, l, c)
    &&& w.m.contains_key(c.req)
    &&& forall|j: int|
        0 <= j < c.len() ==> in_invocation(w.r, record as int, #[trigger] c.steps[j]) && emitted_at(
            w.sem,
            w.r,
            record,
            c.steps[j],
            l.output,
            c.outs[j],
        ) && w.m[c.req].own.contains(c.steps[j])
}

/// The first output's facts that the caller proves: `step` is the request's first output step, of
/// the links' first stage, one of its own steps, and ran in `record`, which emitted `out` there.
/// Opaque, as `candidates_ok`.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the caller proves each clause from its own tables
pub open spec fn first_ok<O: OpList, R: StepRule<O>>(
    rule: &R,
    w: Served,
    record: nat,
    q: ReqId,
    step: StepId,
    out: TensorDataV,
) -> bool {
    let l = R::links(rule.words());
    &&& out.wf()
    &&& w.m.contains_key(q)
    &&& step == StepId(w.m[q].first_out)
    &&& w.r.step_graph.steps[w.m[q].first_out as int].stage == l.first_stage
    &&& w.m[q].own.contains(step)
    &&& in_invocation(w.r, record as int, step)
    &&& emitted_at(w.sem, w.r, record, step, l.output, out)
}

/// The shape the engine reads of `rule`.
// verus-lint: allow(no-new-open-spec): one line, the shape `delivered` takes
pub open spec fn shape_of<O: OpList, R: StepRule<O>>(rule: &R) -> RuleShape {
    RuleShape { links: R::links(rule.words()), valid: rule.valid_set() }
}

/// A delivery of candidates as `deliver` prepared it: the record, the candidates, the rule's
/// decision, what the gate left, the commit, the cut, and the rule's state before and after.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost data, read only by specifications"))]
pub ghost struct Prepared<S> {
    /// The record that ran the candidates.
    pub record: nat,
    /// The candidates.
    pub candidates: GhostCandidates,
    /// The rule's decision.
    pub advance: GhostAdvance,
    /// What the gate left of the kept steps.
    pub gated_steps: Seq<u32>,
    /// The commit of those steps.
    pub commit: GhostCommit,
    /// The rule's cut.
    pub cut: GhostCut,
    /// The rule's state before.
    pub before: S,
    /// The rule's state after.
    pub after: S,
}

impl<S> Prepared<S> {
    /// The history entry that this delivery makes.
    // verus-lint: allow(no-new-open-spec): a record literal, read field by field by emit's steps
    pub open spec fn entry(self) -> Delivered<S> {
        let j = Judged { c: self.candidates, advance: self.advance, through: self.gated_steps };
        Delivered {
            req: self.candidates.req,
            record: self.record,
            judged: Some(j),
            commit: self.commit,
            cut: self.cut,
            before: self.before,
            after: self.after,
        }
    }
}

/// What `prepare` hands on to the delivery.
pub(super) struct Ready<'a> {
    /// The rule's decision, for the proof.
    pub(super) a: Ghost<GhostAdvance>,
    /// Where the request goes on from.
    pub(super) next: Few<Branch>,
    /// What the gate left of the kept steps.
    pub(super) g: Few<u32>,
    /// The commit of those steps.
    pub(super) x: Commit<'a>,
    /// The rule's cut.
    pub(super) cut: CommitOutput,
    /// The gate took a step out.
    pub(super) gate_removed_step: bool,
}

/// **Prepares a delivery** of candidates `c` for the request whose delivery state is
/// `delivery_state`: the rule's `commit` (which advances the delivery state's rule state), the
/// gate, the commit of what came through, and the rule's `cut`. `None`: the request's step count
/// would overflow.
pub(super) fn prepare<'a, O: OpList, R: StepRule<O>>(
    rule: &R,
    c: &Candidates<'a>,
    delivery_state: &mut Box<RequestDeliveryState<R::ReqState>>,
    Ghost(w): Ghost<Served>,
    Ghost(h): Ghost<Deliveries<R::ReqState>>,
    Ghost(record): Ghost<nat>,
) -> (r: Option<Ready<'a>>)
    requires
        candidates_ok(rule, w, h, record, c@),
        rule.admits_ok(old(delivery_state).request.den()),
        old(delivery_state).read matches Some(x) ==> rule.read_ok(
            old(delivery_state).request.den(),
            x,
        ),
    ensures
        final(delivery_state).request == old(delivery_state).request,
        final(delivery_state).read == old(delivery_state).read,
        final(delivery_state).kept == old(delivery_state).kept,
        final(delivery_state).most == old(delivery_state).most,
        final(delivery_state).seed == old(delivery_state).seed,
        final(delivery_state).delivered_steps == old(delivery_state).delivered_steps,
        final(delivery_state).started == old(delivery_state).started,
        final(delivery_state).held == old(delivery_state).held,
        final(delivery_state).place == old(delivery_state).place,
        match r {
            Some(Ready { a, next, g, x, cut, gate_removed_step: stopped }) => {
                &&& selection_ok(c@, a@)
                &&& rule.commit_ok(
                    c@,
                    a@,
                    old(delivery_state).decode_state,
                    final(delivery_state).decode_state,
                )
                &&& a@.next == next@
                &&& gated(c@, rule.valid_set(), a@.kept, g@)
                &&& forall|i: int| 0 <= i < g@.len() ==> #[trigger] g@[i] < c@.len()
                &&& x@ == (GhostCommit {
                    req: c@.req,
                    outs: picked(c@.outs, g@),
                    steps: picked(c@.steps, g@),
                })
                &&& g@.len() == 0 ==> cut@.chunk is None && !cut@.ending.ends()
                &&& g@.len() > 0 ==> rule.cut_ok(
                    x@,
                    old(delivery_state).request.den(),
                    old(delivery_state).delivered_steps as nat,
                    cut@,
                )
                &&& stopped == (g@ != a@.kept)
                &&& old(delivery_state).delivered_steps + g@.len() <= u64::MAX
            },
            None => true,
        },
{
    reveal(selection_ok);
    reveal(candidates_ok);
    let decided = rule.commit(c, &mut delivery_state.decode_state);
    let a = Ghost(decided@);
    let (kept, next, commit) = (decided.kept, decided.next, decided.commit);
    let (g, stopped) = through(rule, c, kept);
    // The rule's own commit is that of all it kept.
    let x = if stopped {
        c.keep(g.as_slice())
    } else {
        commit
    };
    let n = g.as_slice().len();
    proof {
        super::gate::lemma_gated_valid(c@, rule.valid_set(), a@.kept, g@);
    }
    if n == 0 {
        return Some(
            Ready {
                a,
                next,
                g,
                x,
                cut: CommitOutput { chunk: None, ending: Ending::GoesOn },
                gate_removed_step: stopped,
            },
        );
    }
    if delivery_state.delivered_steps > u64::MAX - n as u64 {
        return None;
    }
    let cut = rule.cut_read(
        &x,
        &delivery_state.request,
        &delivery_state.read,
        delivery_state.delivered_steps,
    );
    Some(Ready { a, next, g, x, cut, gate_removed_step: stopped })
}

/// How a stream ends for a cut's ending: a request that the rule gave up reads a fault, never a
/// finished answer.
pub fn end_for(e: Ending) -> (r: Option<End>)
    ensures
        r is Some == e.ends(),
        (r matches Some(x) && x is Done) == e.done(),
        r matches Some(x) ==> x is Done || x is Fault,
{
    match e {
        Ending::GoesOn => None,
        Ending::Done => Some(End::Done),
        Ending::Failed => Some(End::Fault),
    }
}

/// The engine's half of a delivery of candidates: `delivered` holds for the entry `deliver` builds
/// from `p`.
pub proof fn lemma_deliver_entry<O: OpList, R: StepRule<O>>(
    rule: &R,
    w: Served,
    h: Deliveries<R::ReqState>,
    p: Prepared<R::ReqState>,
)
    requires
        candidates_ok(rule, w, h, p.record, p.candidates),
        selection_ok(p.candidates, p.advance),
        gated(p.candidates, rule.valid_set(), p.advance.kept, p.gated_steps),
        forall|i: int|
            0 <= i < p.gated_steps.len() ==> #[trigger] p.gated_steps[i] < p.candidates.len(),
        p.commit == (GhostCommit {
            req: p.candidates.req,
            outs: picked(p.candidates.outs, p.gated_steps),
            steps: picked(p.candidates.steps, p.gated_steps),
        }),
        p.gated_steps.len() == 0 ==> p.cut.chunk is None && !p.cut.ending.ends(),
        w.m.contains_key(p.candidates.req) && !ended(h, p.candidates.req),
        state_after(h, p.candidates.req) == Some(p.before),
    ensures
        delivered(shape_of(rule), w, h, p.entry()),
{
    reveal(delivered::<()>);
    reveal(commit_ran::<()>);
    reveal(entry_owned::<()>);
    reveal(candidates_ok);
    let s = p.entry();
    let c = p.candidates;
    let g = p.gated_steps;
    super::gate::lemma_gated_valid(c, rule.valid_set(), p.advance.kept, g);
    assert forall|k: int| 0 <= k < s.commit.steps.len() implies w.m[s.req].own.contains(
        #[trigger] s.commit.steps[k],
    ) by {
        assert(g[k] < c.len());
        assert(s.commit.steps[k] == c.steps[g[k] as int]);
    }
    assert forall|i: int|
        #![trigger s.commit.steps[i]]
        0 <= i < s.commit.steps.len() implies in_invocation(w.r, s.record as int, s.commit.steps[i])
        && emitted_at(
        w.sem,
        w.r,
        s.record,
        s.commit.steps[i],
        shape_of(rule).links.output,
        s.commit.outs[i],
    ) by {
        assert(g[i] < c.len());
        assert(s.commit.steps[i] == c.steps[g[i] as int]);
        assert(s.commit.outs[i] == c.outs[g[i] as int]);
    }
}

/// A delivery of candidates `p` keeps the rule's `log_ok` and `steps_owned`, and changes its own
/// request's facts only.
pub proof fn lemma_judged<O: OpList, R: StepRule<O>>(
    rule: &R,
    w: Served,
    h: Deliveries<R::ReqState>,
    p: Prepared<R::ReqState>,
)
    requires
        candidates_ok(rule, w, h, p.record, p.candidates),
        selection_ok(p.candidates, p.advance),
        rule.commit_ok(p.candidates, p.advance, p.before, p.after),
        gated(p.candidates, rule.valid_set(), p.advance.kept, p.gated_steps),
        forall|i: int|
            0 <= i < p.gated_steps.len() ==> #[trigger] p.gated_steps[i] < p.candidates.len(),
        p.commit == (GhostCommit {
            req: p.candidates.req,
            outs: picked(p.candidates.outs, p.gated_steps),
            steps: picked(p.candidates.steps, p.gated_steps),
        }),
        p.gated_steps.len() == 0 ==> p.cut.chunk is None && !p.cut.ending.ends(),
        p.gated_steps.len() > 0 ==> rule.cut_ok(
            p.commit,
            w.m[p.candidates.req].input,
            delivered_steps(h, p.candidates.req),
            p.cut,
        ),
        w.m.contains_key(p.candidates.req) && !ended(h, p.candidates.req),
        state_after(h, p.candidates.req) == Some(p.before),
        rule.admits_ok(w.m[p.candidates.req].input),
        rule.log_ok(w, h),
        steps_owned(w.m, h),
    ensures
        delivered(shape_of(rule), w, h, p.entry()),
        rule.log_ok(w, h.push(p.entry())),
        steps_owned(w.m, h.push(p.entry())),
        delivered_steps(h.push(p.entry()), p.candidates.req) == delivered_steps(h, p.candidates.req)
            + p.gated_steps.len(),
        has_delivery(h.push(p.entry()), p.candidates.req),
        state_after(h.push(p.entry()), p.candidates.req) == Some(p.after),
        ended(h.push(p.entry()), p.candidates.req) == (p.cut.ending.ends() || p.gated_steps
            != p.advance.kept),
        log_of(sent(h.push(p.entry())), p.candidates.req) == if p.cut.chunk is Some {
            log_of(sent(h), p.candidates.req).push(p.cut.chunk->Some_0)
        } else {
            log_of(sent(h), p.candidates.req)
        },
{
    reveal(candidates_ok);
    let s = p.entry();
    lemma_deliver_entry(rule, w, h, p);
    rule.lemma_append(w, h, s);
    lemma_owned_push(shape_of(rule), w, h, s);
    lemma_log_push(h, s, p.candidates.req);
    lemma_push(h, s, p.candidates.req);
}

} // verus!
