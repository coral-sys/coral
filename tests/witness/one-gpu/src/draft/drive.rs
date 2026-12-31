//! **The calls of the real session with a draft token, for two clients** (`runs`): `told` says
//! which token is drafted.
//!
//! | Record | Its rows | What is handed over |
//! |---|---|---|
//! | 1 | A's prompt, B's prompt | a token to each |
//! | 2 | A's last token and the draft token, in one row | both outputs to A, of which the session keeps the first |
//! | 3 | A goes on from the kept step, B from its own | a word to each |
//!
//! One record at a time is on its way, and right after its submission one outbox is free: the one
//! that it does not have. A look then says the number, the step before, the word and the request of
//! each step, and of each output its step and its bytes.
use super::told::words_of;
use super::linked::{OneLinked, OneRule};
use super::outbox::boxes_match;
use super::plan_numbers::TOKEN_PLAN;
use super::reached::{check_last_state, is_plan, is_token, is_u32_tensor, One, OneExecution, Seen};
use super::replayed::slice_matches;
use super::told::{hears, compute_step_token, DRAFT_TOKEN};
use coral_runtime_execution::session::control::{intake::SubmissionSender, Stream, PageReusePolicy};
use coral_runtime_session::execution_state::built_of::shown::ShownStep;
use coral_runtime_session::execution_state::names::{
    InvocationId, NamedBatchedRequest, InputSource, PendingOutputName, HostOutputName, ReqName,
    StepName,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::steps_let_go;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::ExecutionState;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_plugin::plugin::Request;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::stream::{names_of, TokenReader};
#[cfg(verus_keep_ghost)]
use {
    super::{
        args::{slots_known, three_here},
        chain::{
            before_is, leaf_row, lemma_links_here, looks_right, seen_step, step_right, step_seen,
        },
        chunks::read_chunks,
        data::one_words,
        deploy::*,
        emits::token_bytes,
        fit::rows_like,
        kinds::{batch_outputs_match, batches_outputs_match, row_len, row_outputs_match},
        opens::Opens,
        outbox::sent_seen,
        reached::{
            all_seen, both_slots, claim_holds, goes_on, shows_last_state, lemma_goes_on,
            lemma_goes_on_on, lemma_last_known, lemma_plans_reached, lemma_rows_reached,
            lemma_slots_of, looks_seen, startup_seen, table_loaded, output_seen, output_waits,
        },
        replayed::plan_replays,
        run::*,
        told::*,
        together::parts_hold,
        world::*,
    },
    coral_runtime_execution::session::names::SubmittedAs,
    coral_runtime_session::execution_state::{
        built_of::{
            lemma_parts_of,
            outbox_seen::lemma_went_out,
            parts_of,
            shown::lemma_asked_kept,
            state_seen::{lemma_later_on, lemma_startup_seen},
        },
        session_gate::{claim_right, released_only_to, read_right},
        look::shows,
        names::{last_record_matches_submission, AddedSteps},
    },
    coral_runtime_plugin::plugin::checkpoint::nats,
    coral_spec::execution::memory::*,
    coral_spec::serving::request::ReqId,
};
use vstd::prelude::*;
// The `@` of a list: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- One record
/// The states of one record.
pub ghost struct States<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// Before its submission.
    pub old: One<'a, P, F, B>,
    /// After it.
    pub sent: One<'a, P, F, B>,
    /// Once both its outputs have names.
    pub back: One<'a, P, F, B>,
    /// After the deliveries.
    pub new: One<'a, P, F, B>,
}

/// The submission of record `k` told the outputs of its rows.
pub open spec fn outputs_named_for(kinds: Seq<SubmittedAs>, k: nat) -> bool {
    kinds.len() == k + 1 && row_outputs_match(kinds[k as int], k)
}

/// **Record `k` went through these states**: submitted, both its outputs named, `n.0` and `n.1`,
/// then delivered.
pub open spec fn record_went<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
    k: nat,
    n: (u64, u64),
) -> bool {
    &&& t.sent.grew(&t.old) && t.back.grew(&t.sent) && t.new.grew(&t.back)
    &&& t.old.holds() && t.sent.holds() && t.back.holds() && t.new.holds()
    &&& sent_seen(parts_of(t.sent), k) && outputs_named_for(parts_of(t.sent).kinds, k)
    &&& output_waits(t.back, step_at(k, 0), n.0) && output_waits(t.back, step_at(k, 1), n.1)
}

/// What a record left: the session, the steps of its two token rows and the names of their outputs.
struct RanTwo<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    o: OneExecution<'a, P, F, B>,
    steps: (StepName, StepName),
    outs: (HostOutputName, HostOutputName),
    /// Of record 1: the two requests, once the settings of each were looked at. A request may be
    /// over with this record, so the look comes before the words go out.
    asked: (u64, u64),
    states: Ghost<States<'a, P, F, B>>,
}

/// The rows of record `k`, as they are handed in: each at its batched request's place in the table.
spec fn rows_asked(k: nat, requests: Seq<NamedBatchedRequest>) -> bool {
    requests.len() == n_batch(k) && forall|r: int|
        0 <= r < n_batch(k) ==> (#[trigger] requests[r]).batch_index == r
}

/// What the answer of the submission says of the rows is what the run has.
proof fn lemma_outputs_named_here<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    k: nat,
    requests: Seq<NamedBatchedRequest>,
    x: Seq<AddedSteps>,
)
    requires
        1 <= k < n_records() && rows_asked(k, requests),
        s.holds() && !parts_of(s).stopped && parts_of(s).path.next == k + 1,
        last_record_matches_submission(parts_of(s).kinds, requests, x),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] x[r]).reads@.len() == row_len(k),
    ensures
        outputs_named_for(parts_of(s).kinds, k),
{
    let y = parts_of(s);
    lemma_parts_of(s);
    y.lemma_read_lens();
    y.lemma_next_all();
    reveal(last_record_matches_submission);
    assert(y.kinds.last() == y.kinds[k as int]);
    if let SubmittedAs::Tokens(b) = y.kinds[k as int] {
        let n = n_batch(k) as int;
        assert(requests[n - 1].batch_index == n - 1);
        assert forall|r: int| 0 <= r < n implies (#[trigger] b.requests@[r]).emit_count()
            == row_len(k) by {
            assert(requests[r].batch_index == r && x[r].reads@.len() == row_len(k));
        }
        assert(batch_outputs_match(b, k));
    }
}

/// The session after a record went out, the names of its two steps, and the names of their two
/// outputs.
type GoesOut<'a, P, F, B> = (
    OneExecution<'a, P, F, B>,
    (StepName, StepName),
    (PendingOutputName, PendingOutputName),
);

/// **A record goes out**: its rows are submitted, and one outbox is free then, the one that it does
/// not have. The names of its two steps and of their outputs.
fn goes_out<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: OneExecution<'a, P, F, B>,
    k: u64,
    requests: &[NamedBatchedRequest],
) -> (r: Option<GoesOut<'a, P, F, B>>)
    requires
        1 <= k < n_records() && rows_asked(k as nat, requests@),
    ensures
        r matches Some(x) ==> Gate::same_server(&x.0.gate(), &o.gate())
            && x.0.execution_state().grew(&o.execution_state()) && o.execution_state().holds()
            && x.0.execution_state().holds(),
        r matches Some(x) ==> sent_seen(parts_of(x.0.execution_state()), k as nat)
            && outputs_named_for(parts_of(x.0.execution_state()).kinds, k as nat),
{
    let ghost s0 = o.execution_state();
    o.facts();
    proof {
        reveal(shows);
    }
    // One row of two steps, or two rows of one.
    let alone = k == 2;
    let (o, sent) = o.submit_plan(
        1,
        requests,
        if alone {
            &[0]
        } else {
            &[0, 1]
        },
    );
    let sent = sent.ok()?;
    let ghost s1 = o.execution_state();
    proof {
        lemma_went_out(s1, s0, 1, requests@, sent);
    }
    let many = if alone {
        sent.steps.len() == 1 && sent.steps[0].reads.as_slice().len() == 2
            && sent.steps[0].steps.as_slice().len() == 2
    } else {
        sent.steps.len() == 2 && sent.steps[0].reads.as_slice().len() == 1
            && sent.steps[1].reads.as_slice().len() == 1 && sent.steps[0].steps.as_slice().len()
            == 1 && sent.steps[1].steps.as_slice().len() == 1
    };
    let w = o.look();
    if !many || w.next != k + 1 || !boxes_match(w.homes.as_slice()) {
        return None;
    }
    let free = o.look_free_outboxes(0)?;
    let other: u64 = if alone {
        8704
    } else {
        8960
    };
    if o.look_free_outboxes(1).is_some() || free.len() != 1 || free[0].base_addr() != other {
        return None;
    }
    proof {
        lemma_outputs_named_here(s1, k as nat, requests@, sent.steps@);
        reveal(ExecutionState::submit_plan_right);
    }
    let (steps, reads) = if alone {
        (
            (sent.steps[0].steps.as_slice()[0], sent.steps[0].steps.as_slice()[1]),
            (sent.steps[0].reads.as_slice()[0], sent.steps[0].reads.as_slice()[1]),
        )
    } else {
        (
            (sent.steps[0].steps.as_slice()[0], sent.steps[1].steps.as_slice()[0]),
            (sent.steps[0].reads.as_slice()[0], sent.steps[1].reads.as_slice()[0]),
        )
    };
    Some((o, steps, reads))
}

/// The session after a record came back, the names under which its two outputs wait, and, of record
/// 1, the numbers of its two requests (else zeros).
type ComesBack<'a, P, F, B> = (
    OneExecution<'a, P, F, B>,
    (HostOutputName, HostOutputName),
    (u64, u64),
);

/// **It comes back**: the host waits for it and reads both its outputs, which wait under the names
/// given. Of record 1 the two requests' settings are looked at too: a request may be over with this
/// record, so the look comes before the words go out.
fn take_record_back<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: OneExecution<'a, P, F, B>,
    k: u64,
    steps: (StepName, StepName),
    reads: (PendingOutputName, PendingOutputName),
) -> (r: Option<ComesBack<'a, P, F, B>>)
    requires
        1 <= k < n_records() && o.execution_state().startup().step_rule().words() == one_words(),
    ensures
        r matches Some(x) ==> Gate::same_server(&x.0.gate(), &o.gate())
            && x.0.execution_state().grew(&o.execution_state()) && x.0.execution_state().holds(),
        r matches Some(x) ==> output_waits(
            x.0.execution_state(),
            step_at(k as nat, 0),
            x.1.0.number,
        ) && output_waits(x.0.execution_state(), step_at(k as nat, 1), x.1.1.number),
        r matches Some(x) ==> k == 1 ==> asked_here(x.0.execution_state(), x.2.0, 0) && asked_here(
            x.0.execution_state(),
            x.2.1,
            1,
        ),
{
    let ghost s1 = o.execution_state();
    o.facts();
    proof {
        reveal(shows);
    }
    let (o, seen) = o.wait_for(InvocationId(k));
    seen.ok()?;
    let ghost s2 = o.execution_state();
    let (o, a) = o.readback(reads.0);
    let a = a.ok()?;
    let ghost s3 = o.execution_state();
    let (o, b) = o.readback(reads.1);
    let b = b.ok()?;
    let ghost s4 = o.execution_state();
    let v = o.look();
    if !v.quiet || v.collected != k + 1 || v.next != k + 1 {
        return None;
    }
    if !waits_for(&o, a, k, 2 * k - 1) || !waits_for(&o, b, k, 2 * k) {
        return None;
    }
    proof {
        reveal(ExecutionState::collect_records_ensures);
        reveal(ExecutionState::readback_right);
        lemma_later_on(s1, s2, s3);
        lemma_later_on(s1, s3, s4);
        s4.lemma_grew(&s1);
        lemma_startup_seen(s4);
    }
    let asked = if k == 1 {
        (settings_seen(&o, steps.0, 0)?, settings_seen(&o, steps.1, 1)?)
    } else {
        (0, 0)
    };
    Some((o, (a, b), asked))
}

/// **One record**: the plan runs the rows, the host waits for it and reads both outputs, and hands
/// them over: to `q.0` and `q.1`, or, of record 2, both to `q.0`.
fn one_record<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: OneExecution<'a, P, F, B>,
    k: u64,
    q: (ReqName, ReqName),
    requests: &[NamedBatchedRequest],
) -> (r: Option<RanTwo<'a, P, F, B>>)
    requires
        1 <= k < n_records() && rows_asked(k as nat, requests@)
            && o.execution_state().startup().step_rule().words() == one_words(),
    ensures
        r matches Some(x) ==> Gate::same_server(&x.o.gate(), &o.gate()),
        r matches Some(x) ==> record_went(x.states@, k as nat, (x.outs.0.number, x.outs.1.number))
            && x.states@.old == o.execution_state() && x.states@.new == x.o.execution_state(),
        r matches Some(x) ==> k == 1 ==> asked_here(x.states@.back, x.asked.0, 0) && asked_here(
            x.states@.back,
            x.asked.1,
            1,
        ),
{
    let ghost s0 = o.execution_state();
    o.facts();
    let (o, steps, reads) = goes_out(o, k, requests)?;
    let ghost s1 = o.execution_state();
    proof {
        s1.lemma_grew(&s0);
    }
    let alone = k == 2;
    let (o, (a, b), asked) = take_record_back(o, k, steps, reads)?;
    let ghost s4 = o.execution_state();
    let (o, handed) = if alone {
        let ids: Vec<HostOutputName> = vec![a, b];
        o.deliver(q.0, ids.as_slice())
    } else {
        let ids: Vec<HostOutputName> = vec![a];
        o.deliver(q.0, ids.as_slice())
    };
    handed.ok()?;
    let ghost s5 = o.execution_state();
    let ghost t = States { old: s0, sent: s1, back: s4, new: s5 };
    proof {
        reveal(ExecutionState::deliver_right);
        reveal(released_only_to);
    }
    if alone {
        // The session keeps the first word of the two, so the request slot stands behind that step.
        let (o, _stays) = o.update_request_slot(0, RequestSlotUpdate::Stays(1));
        let ghost t = States { new: o.execution_state(), ..t };
        proof {
            reveal(steps_let_go);
            lemma_later_on(s4, s5, t.new);
        }
        return Some(RanTwo { o, steps, outs: (a, b), asked, states: Ghost(t) });
    }
    let ids: Vec<HostOutputName> = vec![b];
    let (o, handed) = o.deliver(q.1, ids.as_slice());
    handed.ok()?;
    let ghost s6 = o.execution_state();
    // Each request slot hears that its step stays, so that a later word that is taken back is
    // counted from here.
    let (o, _first) = o.update_request_slot(0, RequestSlotUpdate::Stays(1));
    let ghost s7 = o.execution_state();
    let (o, _second) = o.update_request_slot(1, RequestSlotUpdate::Stays(1));
    let ghost t = States { new: o.execution_state(), ..t };
    proof {
        reveal(ExecutionState::deliver_right);
        reveal(released_only_to);
        reveal(steps_let_go);
        lemma_later_on(s4, s5, s6);
        lemma_later_on(s4, s6, s7);
        lemma_later_on(s4, s7, t.new);
    }
    Some(RanTwo { o, steps, outs: (a, b), asked, states: Ghost(t) })
}

/// Whether the output `n` waits: that of step `s`, which record `k` ran.
fn waits_for<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: &OneExecution<'a, P, F, B>,
    n: HostOutputName,
    k: u64,
    s: u64,
) -> (b: bool)
    requires
        1 <= s < n_steps() && step_record(s as nat) == k,
        !parts_of(o.execution_state()).stopped && parts_of(
            o.execution_state(),
        ).own.ghost_readouts().collected <= parts_of(o.execution_state()).path.next <= n_records(),
    ensures
        b ==> output_waits(o.execution_state(), s as nat, n.number),
{
    o.facts();
    let (Some((record, value)), Some(at)) = (o.look_output(n), o.waiting_output_step(n)) else {
        return false;
    };
    let same = is_token(value.bytes.as_slice(), compute_step_token(s), Ghost(s as nat));
    record == k && at == s && same
}

// ---------------------------------------------------------------- What it leaves
/// The states of the records, from record 1 on, and the numbers of their outputs.
pub ghost struct Track<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// The states of each record.
    pub t: Seq<States<'a, P, F, B>>,
    /// The numbers that its two outputs waited under.
    pub n: Seq<(u64, u64)>,
}

/// Record `k` went, from where the one before it ended.
pub open spec fn went_at<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    k: nat,
) -> bool {
    record_went(t.t[k - 1], k, t.n[k - 1]) && (k >= 2 ==> t.t[k - 1].old == t.t[k - 2].new)
}

/// All records went, one from where the other ended, up to the state `s`.
pub open spec fn went_to<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    s: One<'a, P, F, B>,
) -> bool {
    &&& t.t.len() == n_records() - 1 && t.n.len() == n_records() - 1 && t.t.last().new == s
    &&& forall|k: nat| 1 <= k < n_records() ==> #[trigger] went_at(t, k)
}

/// They did, up to the last state of `z`.
pub open spec fn trace_right<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    z: Seen<'a, P, F, B>,
) -> bool {
    went_to(t, z.last)
}

/// **How the records of state `s` were sent**: each after the host had read the one before and
/// handed its tokens over.
pub open spec fn sent_so<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    exists|t: Track<'a, P, F, B>| #[trigger] went_to(t, s)
}

/// The state after record `k` goes on to the last one, and it is it or an earlier one.
proof fn lemma_new_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    s: One<'a, P, F, B>,
    k: nat,
)
    requires
        went_to(t, s) && 1 <= k < n_records(),
    ensures
        s == t.t[k - 1].new || s.grew(&t.t[k - 1].new),
    decreases n_records() - k,
{
    if k + 1 < n_records() {
        lemma_new_goes(t, s, k + 1);
        assert(went_at(t, k + 1));
        let x = t.t[k as int];
        lemma_later_on(x.old, x.sent, x.back);
        lemma_later_on(x.old, x.back, x.new);
        if s != x.new {
            lemma_later_on(x.old, x.new, s);
        }
    }
}

/// The states of record `k` right after its submission, and once its outputs waited, go on to the
/// last.
proof fn lemma_record_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    s: One<'a, P, F, B>,
    k: nat,
)
    requires
        went_to(t, s) && 1 <= k < n_records(),
    ensures
        s.grew(&t.t[k - 1].sent) && s.grew(&t.t[k - 1].back),
        goes_on(t.t[k - 1].sent, s) && goes_on(t.t[k - 1].back, s),
{
    assert(went_at(t, k));
    let x = t.t[k - 1];
    lemma_new_goes(t, s, k);
    if s != x.new {
        lemma_later_on(x.back, x.new, s);
    }
    lemma_later_on(x.sent, x.back, s);
    lemma_goes_on(x.back, s);
    lemma_goes_on(x.sent, s);
}

/// **Each record has the run's staging slot and outbox**: only one home is as long as a block, and
/// the outbox is the one that was not free.
pub(crate) proof fn lemma_slots_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    t: Track<'a, P, F, B>,
)
    requires
        all_seen(z, o) && trace_right(t, z),
    ensures
        both_slots(z.last) && sent_so(z.last),
{
    hide(one_d);
    lemma_rows_reached(z, o);
    lemma_last_known(z, o);
    // Of the plans one fact is used: the block keeps the rest of what that lemma says out of this
    // proof.
    assert(three_here(parts_of(z.last).path)) by {
        lemma_plans_reached(z, o);
    }
    assert forall|k: nat| 1 <= k < n_records() implies slots_known(
        #[trigger] parts_of(z.last).path.lists.2[k as int].args,
        k,
    ) by {
        assert(went_at(t, k));
        lemma_record_goes(t, z.last, k);
        reveal(goes_on);
        lemma_slots_of(t.t[k - 1].sent, z.last, k);
    }
}

// ---------------------------------------------------------------- The steps
/// The number of the step before step `s`, if there is one.
fn compute_step_before(s: u64) -> (r: Option<usize>)
    requires
        1 <= s < n_steps(),
    ensures
        before_is(r, step_before(s as nat)),
{
    if s == 3 {
        Some(1)
    } else if s == 4 || s == 5 {
        Some(3)
    } else if s == 6 {
        Some(2)
    } else {
        None
    }
}

/// Whether the look `p` is of step `s`, for request `q`.
fn is_step(p: &ShownStep, s: u64, q: u64) -> (b: bool)
    requires
        1 <= s < n_steps(),
    ensures
        b ==> p.number == s && before_is(p.before, step_before(s as nat)) && p.stage == 0
            && p.input_token@ == leaf_row(s as nat) && p.request == q,
{
    let before = match (p.before, compute_step_before(s)) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    let (none, word): ([u64; 0], [u8; 4]) = ([], [1 - compute_step_token(s), 0, 0, 0]);
    let b = p.number as u64 == s && before && p.stage == 0 && p.request == q && is_u32_tensor(
        &p.input_token,
        &none,
        &word,
    );
    proof {
        assert(nats(none@) =~= Seq::<nat>::empty());
        assert(word@ =~= leaf_row(s as nat).bytes);
    }
    b
}

/// What the client `c` asked for, as a look showed it while its first step was there and its
/// request went on.
spec fn asked_here<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    q: u64,
    c: nat,
) -> bool {
    parts_of(s).asked_shown(ReqId(q), node(2), settings_row(1 + c))
}

/// The settings that the rule gives the request of step `n`, the first of client `c`: `None` if
/// they are others. The number of its request.
fn settings_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: &OneExecution<'a, P, F, B>,
    n: StepName,
    c: u8,
) -> (r: Option<u64>)
    requires
        c < 2 && parts_of(o.execution_state()).startup.rule.words() == one_words(),
    ensures
        r matches Some(q) ==> asked_here(o.execution_state(), q, c as nat),
{
    proof {
        lemma_links_here(parts_of(o.execution_state()));
        lemma_node_two();
    }
    let (asker, set) = o.shown_asked(n, NodeIx(2))?;
    let (seven, zeros): ([u64; 1], [u8; 28]) = (
        [7],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    if !is_u32_tensor(&set, &seven, &zeros) {
        return None;
    }
    proof {
        assert(nats(seven@) =~= seq![7nat]);
        assert(step_request((1 + c) as nat) == c);
        assert(zeros@ =~= settings_row((1 + c) as nat).bytes);
    }
    Some(asker)
}

/// The words of the plan's node 2, as the look names it.
proof fn lemma_node_two()
    ensures
        coral_graph_ir::data::reference_node_id(2) == node(2),
{
}

/// The settings of a step are those of its client's first one.
proof fn lemma_same_settings(s: nat)
    requires
        1 <= s < n_steps(),
    ensures
        settings_row(s) == settings_row(1 + step_request(s)),
{
    assert(step_request(1 + step_request(s)) == step_request(s));
}

// ---------------------------------------------------------------- All records
/// A row of batched request `at`: it goes on from step `last` on the edge `edge`.
fn row_of(at: u32, edge: u64, last: StepName, take: InputSource, draft: Option<u32>) -> (r:
    NamedBatchedRequest)
    ensures
        r.batch_index == at,
{
    let parents: Vec<(u64, StepName)> = vec![(edge, last)];
    let (proposed_tokens, marks): (Vec<u32>, Vec<u32>) = match draft {
        Some(g) => (vec![g], vec![0]),
        None => (Vec::new(), Vec::new()),
    };
    NamedBatchedRequest { batch_index: at, parents, take, proposed_tokens, marks }
}

/// A session after its records, with what was seen of them.
type Ended<'a, P, F, B> = (
    OneExecution<'a, P, F, B>,
    Ghost<(Seen<'a, P, F, B>, Track<'a, P, F, B>)>,
);

/// The records of a session, the last state's looks still to come: the names of the steps from step
/// 1 on, and the trace.
struct Sent<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    o: OneExecution<'a, P, F, B>,
    names: Vec<StepName>,
    /// The two clients' requests, and what they asked for.
    q: (u64, u64),
    t: Ghost<Track<'a, P, F, B>>,
}

/// **The records of a session that let two requests in**: `roots` are the first steps' parents, A's
/// and B's.
fn all_records<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: OneExecution<'a, P, F, B>,
    roots: (StepName, StepName),
) -> (r: Option<Sent<'a, P, F, B>>)
    requires
        s.execution_state().startup().step_rule().words() == one_words(),
    ensures
        r matches Some(x) ==> {
            &&& went_to(x.t@, x.o.execution_state()) && x.names@.len() == n_steps() - 1
                && x.o.execution_state().startup() == s.execution_state().startup()
            &&& asked_here(x.o.execution_state(), x.q.0, 0) && asked_here(
                x.o.execution_state(),
                x.q.1,
                1,
            ) && Gate::same_server(&x.o.gate(), &s.gate())
        },
{
    let ghost s0 = s.execution_state();
    let (Some(g), Some(qa), Some(qb)) = (
        s.shape(),
        s.request_of(roots.0),
        s.request_of(roots.1),
    ) else {
        return None;
    };
    if g.chain >= g.edges.len() as u64 {
        return None;
    }
    let (edge, q) = (g.edges[g.chain as usize], (qa, qb));
    // Record 1: both prompts.
    let requests: Vec<NamedBatchedRequest> =
        vec![
        row_of(0, edge, roots.0, InputSource::Input { root: roots.0, lo: 0, hi: 1 }, None),
        row_of(1, edge, roots.1, InputSource::Input { root: roots.1, lo: 0, hi: 1 }, None),
    ];
    let one = one_record(s, 1, q, requests.as_slice())?;
    let ghost (t1, n1) = (one.states@, (one.outs.0.number, one.outs.1.number));
    proof {
        lemma_startup_goes(t1);
        lemma_asked_kept(t1.back, t1.new, ReqId(one.asked.0), node(2), settings_row(1));
        lemma_asked_kept(t1.back, t1.new, ReqId(one.asked.1), node(2), settings_row(2));
    }
    let (a, b) = one.asked;
    // Record 2: A's token, and the draft token behind it.
    let requests: Vec<NamedBatchedRequest> =
        vec![row_of(0, edge, one.steps.0, InputSource::Fed { readout: one.outs.0, lo: 0, hi: 1 }, Some(DRAFT_TOKEN))];
    let two = one_record(one.o, 2, q, requests.as_slice())?;
    let ghost (t2, n2) = (two.states@, (two.outs.0.number, two.outs.1.number));
    proof {
        lemma_startup_goes(t2);
        lemma_asked_goes(t2, a, 0);
        lemma_asked_goes(t2, b, 1);
    }
    let mut names: Vec<StepName> = vec![one.steps.0, one.steps.1, two.steps.0, two.steps.1];
    // Record 3: A goes on from the kept step, after the refused one; B from its own.
    let requests: Vec<NamedBatchedRequest> =
        vec![
        row_of(0, edge, two.steps.0, InputSource::Fed { readout: two.outs.0, lo: 0, hi: 1 }, None),
        row_of(1, edge, one.steps.1, InputSource::Fed { readout: one.outs.1, lo: 0, hi: 1 }, None),
    ];
    let three = one_record(two.o, 3, q, requests.as_slice())?;
    let ghost (t3, n3) = (three.states@, (three.outs.0.number, three.outs.1.number));
    names.push(three.steps.0);
    names.push(three.steps.1);
    let ghost t = Track { t: seq![t1, t2, t3], n: seq![n1, n2, n3] };
    proof {
        lemma_startup_goes(t3);
        lemma_asked_goes(t3, a, 0);
        lemma_asked_goes(t3, b, 1);
        assert forall|k: nat| 1 <= k < n_records() implies #[trigger] went_at(t, k) by {
            assert(k == 1 || k == 2 || k == 3);
        }
    }
    Some(Sent { o: three.o, names, q: (a, b), t: Ghost(t) })
}

/// A record leaves verified startup as it was.
proof fn lemma_startup_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
)
    requires
        t.sent.grew(&t.old) && t.back.grew(&t.sent) && t.new.grew(&t.back),
    ensures
        t.new.startup() == t.old.startup(),
{
    t.sent.lemma_grew(&t.old);
    t.back.lemma_grew(&t.sent);
    t.new.lemma_grew(&t.back);
}

/// So it leaves what a client asked for.
proof fn lemma_asked_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
    q: u64,
    c: nat,
)
    requires
        t.sent.grew(&t.old) && t.back.grew(&t.sent) && t.new.grew(&t.back),
        asked_here(t.old, q, c),
    ensures
        asked_here(t.new, q, c),
{
    let v = settings_row(1 + c);
    lemma_asked_kept(t.old, t.sent, ReqId(q), node(2), v);
    lemma_asked_kept(t.sent, t.back, ReqId(q), node(2), v);
    lemma_asked_kept(t.back, t.new, ReqId(q), node(2), v);
}

/// The steps that the looks showed, from step 1 to `n`.
spec fn steps_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    ss: Seq<ShownStep>,
    q: (u64, u64),
    n: nat,
) -> bool {
    ss.len() == n && forall|k: nat|
        1 <= k <= n ==> step_right(
            parts_of(s),
            #[trigger] seen_step(ss, k),
            k,
            if step_request(k) == 0 {
                q.0
            } else {
                q.1
            },
        )
}

/// **Looks at every step of the run**, while the session has them all: `None` if one is another
/// than the run's.
fn all_steps<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: &OneExecution<'a, P, F, B>,
    names: &[StepName],
    q: (u64, u64),
) -> (r: Option<Ghost<Seq<ShownStep>>>)
    requires
        names@.len() == n_steps() - 1,
        asked_here(o.execution_state(), q.0, 0) && asked_here(o.execution_state(), q.1, 1),
        !parts_of(o.execution_state()).stopped,
    ensures
        r matches Some(ss) ==> steps_seen(o.execution_state(), ss@, q, (n_steps() - 1) as nat),
{
    o.facts();
    let ghost mut ss: Seq<ShownStep> = Seq::empty();
    let mut i: usize = 0;
    while i < names.len()
        invariant
            i <= names@.len() == n_steps() - 1,
            o.execution_state().holds() && !parts_of(o.execution_state()).stopped,
            asked_here(o.execution_state(), q.0, 0) && asked_here(o.execution_state(), q.1, 1),
            steps_seen(o.execution_state(), ss, q, i as nat),
        decreases names@.len() - i,
    {
        let s = i as u64 + 1;
        let words = words_of(s);
        let p = o.shown_step(names[i], words.as_slice())?;
        let b = s == 2 || s == 6;
        let asker = if b {
            q.1
        } else {
            q.0
        };
        if !is_step(&p, s, asker) {
            return None;
        }
        proof {
            let (x, was) = (parts_of(o.execution_state()), ss);
            lemma_parts_of(o.execution_state());
            assert(step_seen(x, p));
            lemma_same_settings(s as nat);
            ss = ss.push(p);
            assert forall|k: nat| 1 <= k <= s implies step_right(
                x,
                #[trigger] seen_step(ss, k),
                k,
                if step_request(k) == 0 {
                    q.0
                } else {
                    q.1
                },
            ) by {
                if k < s {
                    assert(seen_step(ss, k) == seen_step(was, k));
                }
            }
        }
        i += 1;
    }
    Some(Ghost(ss))
}

/// **The records of the session and all looks at its last state.**
fn records_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: OneExecution<'a, P, F, B>,
    roots: (StepName, StepName),
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
) -> (r: Option<Ended<'a, P, F, B>>)
    requires
        s.execution_state().startup().step_rule().words() == one_words()
            && s.execution_state().startup().served().raw().plans@.len() == 2,
        table_loaded(
            s.execution_state().startup().spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
    ensures
        r matches Some((e, x)) ==> {
            &&& looks_seen(x@.0) && trace_right(x@.1, x@.0) && claim_holds(x@.0.last)
                && x@.0.last.startup() == s.execution_state().startup()
            &&& startup_seen(s.execution_state().startup(), files) && B::copy_code() == code(0xc0)
            &&& e.execution_state() == x@.0.last && Gate::same_server(&e.gate(), &s.gate())
        },
{
    let x = all_records(s, roots)?;
    let (s, q) = (x.o, x.q);
    let ghost (t, last) = (x.t@, s.execution_state());
    let v = s.look();
    let o = s.look_startup();
    let runs = s.look_runs(TOKEN_PLAN)?;
    if !check_last_state(&v) || !is_plan(o, Ghost(files)) || !slice_matches(&runs) {
        return None;
    }
    proof {
        reveal(shows);
    }
    let _ss = all_steps(&s, x.names.as_slice(), q)?;
    let ghost z = Seen {
        looked: last,
        steps: _ss@,
        clients: seq![q.0, q.1],
        backs: Seq::new((n_steps() - 1) as nat, |i: int| t.t[step_record((i + 1) as nat) - 1].back),
        n: Seq::new((n_steps() - 1) as nat, |i: int| output_number(t, (i + 1) as nat)),
        last,
        v,
    };
    s.facts();
    proof {
        lemma_looks(t, z, q);
    }
    // What the session shows of the state it reached.
    s.serves();
    Some((s, Ghost((z, t))))
}

/// The number that the output of step `s` waited under.
spec fn output_number<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    s: nat,
) -> u64 {
    let n = t.n[step_record(s) - 1];
    if step_row(s) == 0 {
        n.0
    } else {
        n.1
    }
}

/// The last state's records were told of when each went out.
proof fn lemma_batches_outputs_match<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    s: One<'a, P, F, B>,
)
    requires
        went_to(t, s),
    ensures
        batches_outputs_match(parts_of(s).kinds),
{
    assert forall|k: int|
        1 <= k < n_records() && k < parts_of(s).kinds.len() implies row_outputs_match(
        #[trigger] parts_of(s).kinds[k],
        k as nat,
    ) by {
        assert(went_at(t, k as nat));
        lemma_record_goes(t, s, k as nat);
        reveal(goes_on);
        let x = t.t[k - 1].sent;
        assert(parts_of(x).kinds[k] == parts_of(s).kinds[k]);
    }
}

/// The output of step `s` waited, and the last state goes on from there.
proof fn lemma_output_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    z: Seen<'a, P, F, B>,
    s: nat,
)
    requires
        trace_right(t, z) && 1 <= s < n_steps(),
        z.backs == Seq::new(
            (n_steps() - 1) as nat,
            |i: int| t.t[step_record((i + 1) as nat) - 1].back,
        ),
        z.n == Seq::new((n_steps() - 1) as nat, |i: int| output_number(t, (i + 1) as nat)),
    ensures
        output_seen(z, s),
{
    let k = step_record(s);
    lemma_step_of(s);
    assert(1 <= k < n_records() && step_at(k, step_row(s)) == s && (s - 1 + 1) as nat == s);
    assert(went_at(t, k));
    lemma_record_goes(t, z.last, k);
    assert(z.backs[s - 1] == t.t[k - 1].back && z.n[s - 1] == output_number(t, s));
}

/// **What the looks showed is what the proofs about the reached state ask for.**
proof fn lemma_looks<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    z: Seen<'a, P, F, B>,
    q: (u64, u64),
)
    requires
        trace_right(t, z) && z.looked == z.last && z.last.holds(),
        shows(parts_of(z.last), z.v) && shows_last_state(z.v) && plan_replays(
            parts_of(z.last).path,
        ),
        steps_seen(z.last, z.steps, q, (n_steps() - 1) as nat) && z.clients == seq![q.0, q.1],
        z.backs == Seq::new(
            (n_steps() - 1) as nat,
            |i: int| t.t[step_record((i + 1) as nat) - 1].back,
        ),
        z.n == Seq::new((n_steps() - 1) as nat, |i: int| output_number(t, (i + 1) as nat)),
    ensures
        looks_seen(z),
{
    let x = parts_of(z.last);
    lemma_parts_of(z.last);
    assert(!x.stopped && x.own.ghost_readouts().collected == n_records()
        && x.own.ghost_readouts().flights.len() == 0) by {
        reveal(shows);
    }
    x.lemma_read_lens();
    assert(looks_right(x, z.steps, z.clients)) by {
        assert forall|s: nat| 1 <= s < n_steps() implies step_right(
            x,
            #[trigger] seen_step(z.steps, s),
            s,
            z.clients[step_request(s) as int],
        ) by {
            assert(step_request(s) == 0 || step_request(s) == 1);
        }
    }
    lemma_goes_on(z.last, z.last);
    lemma_batches_outputs_match(t, z.last);
    assert forall|s: nat| 1 <= s < n_steps() implies #[trigger] output_seen(z, s) by {
        lemma_output_seen(t, z, s);
    }
}

// ---------------------------------------------------------------- The clients
/// What this example asks: A's request, then B's.
pub(crate) type Asks = (Request, Request);

/// What the two clients read, by their streams.
pub(crate) type Heard = (Stream<u64>, Stream<u64>);

/// **What client `c` read from stream `x`, and that the session's trace tells it so**: its chunks
/// and the end, from the gate `g` of the state `s`.
pub open spec fn heard_one<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
    x: Stream<u64>,
    c: nat,
) -> bool {
    &&& (TokenReader::gate(&x), TokenReader::asks(&x)) == names_of(&g) && claim_right(&g, s)
        && read_right(&x, &g, s)
    &&& read_chunks(TokenReader::read(&x), run_chunks(c))
}

/// Both did.
pub open spec fn heard<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
    h: Heard,
) -> bool {
    heard_one(s, g, h.0, 0) && heard_one(s, g, h.1, 1)
}

/// Whether client `c` reads that.
fn client_hears<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: &OneExecution<'a, P, F, B>,
    stream: &mut Stream<u64>,
    c: u64,
) -> (b: bool)
    requires
        c < 2 && (TokenReader::gate(old(stream)), TokenReader::asks(old(stream))) == names_of(
            &s.gate(),
        ) && TokenReader::read(old(stream)).len() == 0,
    ensures
        b ==> heard_one(s.execution_state(), s.gate(), *final(stream), c as nat),
{
    if !hears(stream, c) {
        return false;
    }
    let _seen = s.claim_for_stream(stream);
    true
}

/// A session that went through its run, with what was seen of it and what was heard.
pub(crate) type Went<'a, P, F, B> = (
    OneExecution<'a, P, F, B>,
    Ghost<(Seen<'a, P, F, B>, Track<'a, P, F, B>)>,
    Heard,
);

/// **The whole run of an open session**: both clients ask, the session lets them in at once, the
/// records go out, and each client reads its answer to the end.
pub(crate) fn runs<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: OneExecution<'a, P, F, B>,
    front: SubmissionSender<u64>,
    ask: Asks,
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
) -> (r: Option<Went<'a, P, F, B>>)
    requires
        front.gate() == names_of(&s.gate()),
        s.execution_state().startup().step_rule().words() == one_words()
            && s.execution_state().startup().served().raw().plans@.len() == 2,
        table_loaded(
            s.execution_state().startup().spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
    ensures
        r matches Some((e, x, h)) ==> {
            &&& looks_seen(x@.0) && trace_right(x@.1, x@.0) && claim_holds(x@.0.last)
                && x@.0.last.startup() == s.execution_state().startup()
            &&& startup_seen(s.execution_state().startup(), files) && B::copy_code() == code(0xc0)
            &&& e.execution_state() == x@.0.last && Gate::same_server(&e.gate(), &s.gate())
                && heard(e.execution_state(), e.gate(), h)
        },
{
    let ghost s0 = s.execution_state();
    let mut first = front.ask(ask.0, 0);
    let mut second = front.ask(ask.1, 0);
    let (s, let_in) = s.admit_waiting();
    let (Some(Ok(mut a)), Some(Ok(mut b))) = (first.take(), second.take()) else {
        return None;
    };
    if let_in.requests.len() != 2 {
        return None;
    }
    let ghost s1 = s.execution_state();
    // A request slot for each, before their first record.
    let (s, _first) = s.update_request_slot(0, RequestSlotUpdate::Claim);
    let ghost s2 = s.execution_state();
    let (s, _second) = s.update_request_slot(1, RequestSlotUpdate::Claim);
    proof {
        reveal(ExecutionState::admit_waiting_right);
        reveal(steps_let_go);
        s1.lemma_grew(&s0);
        s2.lemma_grew(&s1);
        s.execution_state().lemma_grew(&s2);
    }
    let (s, went) = records_seen(
        s,
        (let_in.requests[0].root, let_in.requests[1].root),
        Ghost(files),
    )?;
    if !client_hears(&s, &mut a, 0) || !client_hears(&s, &mut b, 1) {
        return None;
    }
    Some((s, went, (a, b)))
}

/// **How the session of state `s` came about and ended**: its records went one after the other
/// (`sent_so`), and each of its two clients read its own chunks and the end, as the session's trace
/// tells them.
pub open spec fn ended_so<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    sent_so(s) && exists|g: Gate, h: Heard| #[trigger] heard(s, g, h)
}

/// It did.
pub(crate) proof fn lemma_ended<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    g: Gate,
    h: Heard,
)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o)
            && sent_so(s),
        Gate::opened(&g) == o.says(Gate::opened(&g).pins) && heard(s, g, h),
    ensures
        ended_so(s),
{
}

} // verus!
