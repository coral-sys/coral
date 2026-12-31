//! **The calls of the token example's real session** (`two_records`): record 1 takes the prompt in,
//! the host waits for it and hands its token over, and record 2 takes that word in. So one record
//! at a time is on its way, and right after its submission one outbox is free: the one that it does
//! not have.
use super::claimed::reads_two;
use super::linked::{OneLinked, OneRule};
use super::outbox::boxes_match;
use super::plan_numbers::TOKEN_PLAN;
use super::reached::{check_last_state, is_plan, is_token, is_u32_tensor, One, OneExecution, Seen};
use super::replayed::slice_matches;
use super::run::OUTBOXES;
use coral_runtime_execution::session::control::{intake::SubmissionSender, Stream, PageReusePolicy};
use coral_runtime_session::execution_state::{built_of::shown::ShownStep, look::SessionShown};
use coral_runtime_session::execution_state::names::{
    InvocationId, NamedBatchedRequest, InputSource, HostOutputName, ReqName, StepName,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::steps_let_go;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::ExecutionState;
use coral_graph_ir::ids::NodeIx;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_plugin::plugin::Request;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::stream::{names_of, TokenReader};
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use {
    super::{
        answered::{client_answered, the_client_is_answered},
        args::{slots_known, three_here},
        chain::{
            leaf_row, lemma_links_here, looks_right, seen_step, step_right, step_seen,
            zero_settings,
        },
        claimed::{claim_reached, read_two},
        data::one_words,
        deploy::*,
        emits::token_bytes,
        fit::rows_like,
        is_run::OneParts,
        opens::Opens,
        outbox::sent_seen,
        reached::{
            all_seen, both_slots, claim_holds, goes_on, shows_last_state, lemma_goes_on,
            lemma_goes_on_on, lemma_last_known, lemma_plans_reached, lemma_rows_reached,
            lemma_slots_of, looks_seen, startup_seen, table_loaded, output_seen, output_waits,
        },
        replayed::plan_replays,
        run::*,
        together::parts_hold,
        told::*,
        world::*,
    },
    coral_runtime_session::execution_state::{
        built_of::{
            lemma_parts_of, outbox_seen::lemma_went_out, parts_of, shown::lemma_asked_kept,
            state_seen::lemma_startup_seen,
        },
        session_gate::{claim_right, released_only_to, read_right},
        look::shows,
    },
    coral_runtime_plugin::plugin::checkpoint::nats,
    coral_spec::execution::memory::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;
// The `@` of a list: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// Records 0 to `k` were collected, nothing is on its way, and an output of record `k` waits: token
/// `k - 1`.
pub open spec fn came_back<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    k: nat,
    n: u64,
) -> bool {
    let r = x.own.ghost_readouts();
    let i = r.places[n] as int;
    &&& !x.stopped && r.flights.len() == 0 && r.collected == k + 1 && x.path.next == k + 1
    &&& r.places.contains_key(n) && 0 <= i < r.ready.len() && r.ready[i].record == k
        && r.ready[i].note.step == k
    &&& r.ready[i].out.bytes == token_bytes(k)
}

// ---------------------------------------------------------------- One record
/// What a record left: the session, the step it ran and the name of its output.
struct Ran<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    o: OneExecution<'a, P, F, B>,
    step: StepName,
    out: HostOutputName,
    states: Ghost<States<'a, P, F, B>>,
}

/// The states of one record.
pub ghost struct States<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// Before its submission.
    pub old: One<'a, P, F, B>,
    /// After it.
    pub sent: One<'a, P, F, B>,
    /// Once it was seen finished.
    pub seen: One<'a, P, F, B>,
    /// Once its output has a name.
    pub back: One<'a, P, F, B>,
    /// After the delivery.
    pub new: One<'a, P, F, B>,
}

/// **Record `k` went through these states**: submitted, seen finished, its output `n` named, then
/// delivered.
pub open spec fn record_went<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
    k: nat,
    n: u64,
) -> bool {
    &&& t.sent.grew(&t.old) && t.seen.grew(&t.sent) && t.back.grew(&t.seen) && t.new.grew(&t.back)
    &&& t.old.holds() && t.sent.holds() && t.seen.holds() && t.back.holds() && t.new.holds()
    &&& sent_seen(parts_of(t.sent), k) && came_back(parts_of(t.back), k, n)
}

/// **One record**: request `q` takes in one row after step `last`, the host waits for it and reads
/// its output, and hands it over.
fn one_record<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: OneExecution<'a, P, F, B>,
    k: u8,
    q: ReqName,
    parent: (u64, StepName),
    take: InputSource,
) -> (r: Option<Ran<'a, P, F, B>>)
    requires
        k == 1 || k == 2,
    ensures
        r matches Some(x) ==> Gate::same_server(&x.o.gate(), &o.gate()),
        r matches Some(x) ==> record_went(x.states@, k as nat, x.out.number) && x.states@.old
            == o.execution_state() && x.states@.new == x.o.execution_state(),
{
    let ghost s0 = o.execution_state();
    o.facts();
    proof {
        reveal(shows);
    }
    let parents: Vec<(u64, StepName)> = vec![parent];
    let request = NamedBatchedRequest {
        batch_index: 0,
        parents,
        take,
        proposed_tokens: Vec::new(),
        marks: Vec::new(),
    };
    let requests: Vec<NamedBatchedRequest> = vec![request];
    let (o, sent) = o.submit_plan(TOKEN_PLAN as u32, requests.as_slice(), &[0]);
    let sent = sent.ok()?;
    let ghost s1 = o.execution_state();
    proof {
        lemma_went_out(s1, s0, TOKEN_PLAN as u32, requests@, sent);
    }
    let w = o.look();
    if w.next != k as u64 + 1 || !boxes_match(w.homes.as_slice()) {
        return None;
    }
    let free = o.look_free_outboxes(0)?;
    let other: u64 = if k == 1 {
        OUTBOXES.1
    } else {
        OUTBOXES.0
    };
    if o.look_free_outboxes(1).is_some() || free.len() != 1 || free[0].base_addr() != other
        || sent.steps.len() != 1 || sent.steps[0].steps.as_slice().len() != 1
        || sent.steps[0].reads.as_slice().len() != 1 {
        return None;
    }
    let (o, seen) = o.wait_for(InvocationId(k as u64));
    seen.ok()?;
    let ghost s2 = o.execution_state();
    let (o, out) = o.readback(sent.steps[0].reads.as_slice()[0]);
    let out = out.ok()?;
    let ghost s3 = o.execution_state();
    let (record, value) = o.look_output(out)?;
    let at = o.waiting_output_step(out)?;
    let v = o.look();
    let same = is_token(value.bytes.as_slice(), k - 1, Ghost(k as nat));
    if !v.quiet || v.collected != k as u64 + 1 || v.next != k as u64 + 1 || record != k as u64 || at
        != k as u64 || !same {
        return None;
    }
    let ids: Vec<HostOutputName> = vec![out];
    let (o, handed) = o.deliver(q, ids.as_slice());
    handed.ok()?;
    let step = sent.steps[0].steps.as_slice()[0];
    let ghost t = States { old: s0, sent: s1, seen: s2, back: s3, new: o.execution_state() };
    proof {
        reveal(ExecutionState::submit_plan_right);
        reveal(ExecutionState::collect_records_ensures);
        reveal(ExecutionState::readback_right);
        reveal(ExecutionState::deliver_right);
        reveal(released_only_to);
    }
    Some(Ran { o, step, out, states: Ghost(t) })
}

// ---------------------------------------------------------------- What it leaves
/// The states of the two records, and the numbers of their outputs.
pub ghost struct Track<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// The states of record 1, and those of record 2.
    pub t: (States<'a, P, F, B>, States<'a, P, F, B>),
    /// The number that each one's output waited under.
    pub n: (u64, u64),
}

/// Both records went, the second from where the first ended, up to the last state of `z`.
pub open spec fn trace_right<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    z: Seen<'a, P, F, B>,
) -> bool {
    record_went(t.t.0, 1, t.n.0) && record_went(t.t.1, 2, t.n.1) && t.t.1.old == t.t.0.new
        && t.t.1.new == z.last
}

/// **How the records of state `s` were sent**: record 2 after the host had read record 1 and handed
/// its token over.
pub open spec fn sent_so<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    exists|t: Track<'a, P, F, B>|
        #![trigger record_went(t.t.0, 1, t.n.0)]
        record_went(t.t.0, 1, t.n.0) && record_went(t.t.1, 2, t.n.1) && t.t.1.old == t.t.0.new
            && t.t.1.new == s
}

/// The states after a record's submission go on to the one after its delivery.
proof fn lemma_record_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
    k: nat,
    n: u64,
)
    requires
        record_went(t, k, n),
    ensures
        goes_on(t.old, t.new) && goes_on(t.sent, t.new) && goes_on(t.back, t.new),
{
    lemma_goes_on(t.old, t.sent);
    lemma_goes_on(t.sent, t.seen);
    lemma_goes_on(t.seen, t.back);
    lemma_goes_on(t.back, t.new);
    lemma_goes_on_on(t.seen, t.back, t.new);
    lemma_goes_on_on(t.sent, t.seen, t.new);
    lemma_goes_on_on(t.old, t.sent, t.new);
}

/// The two states in which an output waited, and those right after the submissions, go on to the
/// last.
proof fn lemma_backs<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(t: Track<'a, P, F, B>)
    requires
        record_went(t.t.0, 1, t.n.0) && record_went(t.t.1, 2, t.n.1) && t.t.1.old == t.t.0.new,
    ensures
        output_waits(t.t.0.back, 1, t.n.0) && goes_on(t.t.0.back, t.t.1.new) && goes_on(
            t.t.0.sent,
            t.t.1.new,
        ),
        output_waits(t.t.1.back, 2, t.n.1) && goes_on(t.t.1.back, t.t.1.new) && goes_on(
            t.t.1.sent,
            t.t.1.new,
        ),
{
    let (a, b) = t.t;
    lemma_record_goes(a, 1, t.n.0);
    lemma_record_goes(b, 2, t.n.1);
    lemma_goes_on_on(a.back, a.new, b.new);
    lemma_goes_on_on(a.sent, a.new, b.new);
}

/// The state right after record `k` went out, and that the last one goes on from it.
proof fn lemma_sent_known<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    t: Track<'a, P, F, B>,
    k: nat,
) -> (sent: One<'a, P, F, B>)
    requires
        trace_right(t, z),
        k == 1 || k == 2,
    ensures
        sent.holds() && sent_seen(parts_of(sent), k) && sent.startup() == z.last.startup(),
        parts_of(sent).path.lists.0.is_prefix_of(parts_of(z.last).path.lists.0),
{
    lemma_backs(t);
    reveal(goes_on);
    if k == 1 {
        t.t.0.sent
    } else {
        t.t.1.sent
    }
}

/// **Both records have the example's staging slot and outbox**: only one home is as long as a
/// block, and the outbox is the one that was not free.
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
    let first = lemma_sent_known(z, t, 1);
    lemma_slots_of(first, z.last, 1);
    let second = lemma_sent_known(z, t, 2);
    lemma_slots_of(second, z.last, 2);
    assert forall|k: nat| 1 <= k < n_records() implies slots_known(
        #[trigger] parts_of(z.last).path.lists.2[k as int].args,
        k,
    ) by {
        assert(k == 1 || k == 2);
    }
}

// ---------------------------------------------------------------- The calls
/// A session after its two records, with what was seen of them.
pub(crate) type Ended<'a, P, F, B> = (
    OneExecution<'a, P, F, B>,
    Ghost<(Seen<'a, P, F, B>, Track<'a, P, F, B>)>,
);

/// Both records of a session, the looks at its last state still to come.
struct RanBoth<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    o: OneExecution<'a, P, F, B>,
    /// The names of the two steps.
    steps: (StepName, StepName),
    /// The number of the request.
    asker: u64,
    t: Ghost<Track<'a, P, F, B>>,
}

/// Record 1, a look at what the request asked for while it is served, and record 2 after it. `root`
/// is the first step's parent.
fn both_records<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: OneExecution<'a, P, F, B>,
    root: StepName,
) -> (r: Option<RanBoth<'a, P, F, B>>)
    requires
        s.execution_state().startup().step_rule().words() == one_words(),
    ensures
        r matches Some(x) ==> {
            let t = x.t@;
            &&& record_went(t.t.0, 1, t.n.0) && record_went(t.t.1, 2, t.n.1) && t.t.1.old
                == t.t.0.new && t.t.1.new == x.o.execution_state()
            &&& x.o.execution_state().startup() == s.execution_state().startup()
                && Gate::same_server(&x.o.gate(), &s.gate())
            &&& parts_of(x.o.execution_state()).asked_shown(
                ReqId(x.asker),
                node(2),
                zero_settings(),
            )
        },
{
    let (Some(g), Some(q)) = (s.shape(), s.request_of(root)) else {
        return None;
    };
    if g.chain >= g.edges.len() as u64 {
        return None;
    }
    let edge = g.edges[g.chain as usize];
    let a = one_record(s, 1, q, (edge, root), InputSource::Input { root, lo: 0, hi: 1 })?;
    let ghost (t1, n1) = (a.states@, a.out.number);
    let first = a.step;
    proof {
        lemma_startup_goes(t1);
        lemma_startup_seen(t1.new);
        lemma_links_here(parts_of(t1.new));
        lemma_reference_node_id();
    }
    // The settings of the request, while it is served: the rule gives them, and a later state says
    // the same.
    let (asker, set) = a.o.shown_asked(first, NodeIx(2))?;
    let (seven, zeros): ([u64; 1], [u8; 28]) = ([7], [0;28]);
    if !is_u32_tensor(&set, &seven, &zeros) {
        return None;
    }
    let two = one_record(
        a.o,
        2,
        q,
        (edge, first),
        InputSource::Fed { readout: a.out, lo: 0, hi: 1 },
    )?;
    let ghost (t2, n2) = (two.states@, two.out.number);
    proof {
        assert(zeros@ =~= zero_settings().bytes && nats(seven@) =~= seq![7nat]);
        lemma_startup_goes(t2);
        lemma_settings_kept(t2, ReqId(asker), set@);
    }
    Some(
        RanBoth {
            o: two.o,
            steps: (first, two.step),
            asker,
            t: Ghost(Track { t: (t1, t2), n: (n1, n2) }),
        },
    )
}

/// **The looks at the two steps**, which are live still, since nobody dropped one: `None` if one is
/// not the run's, of request `asker`.
fn both_steps<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: &OneExecution<'a, P, F, B>,
    steps: (StepName, StepName),
    asker: u64,
) -> (r: Option<Ghost<(ShownStep, ShownStep)>>)
    requires
        parts_of(s.execution_state()).asked_shown(ReqId(asker), node(2), zero_settings()),
    ensures
        r matches Some(p) ==> looks_right(
            parts_of(s.execution_state()),
            seq![p@.0, p@.1],
            seq![p@.0.request],
        ),
{
    let (one, both): ([u8; 4], [u8; 8]) = ([1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]);
    let (zero, row): ([u8; 4], [u64; 0]) = ([0;4], []);
    let p1 = s.shown_step(steps.0, &one)?;
    let p2 = s.shown_step(steps.1, &both)?;
    if p1.number != 1 || p1.before.is_some() || p1.stage != 0 || !is_u32_tensor(
        &p1.input_token,
        &row,
        &one,
    ) {
        return None;
    }
    if p2.number != 2 || p2.before != Some(1usize) || p2.stage != 0 || !is_u32_tensor(
        &p2.input_token,
        &row,
        &zero,
    ) || p2.request != p1.request || asker != p1.request {
        return None;
    }
    proof {
        assert(step_seen(parts_of(s.execution_state()), p1) && step_seen(
            parts_of(s.execution_state()),
            p2,
        ));
        assert(one@ =~= leaf_row(1).bytes && zero@ =~= leaf_row(2).bytes);
        assert(nats(row@) =~= Seq::<nat>::empty());
        lemma_two_right(parts_of(s.execution_state()), p1, p2);
    }
    Some(Ghost((p1, p2)))
}

/// Two steps that are the run's, one by one, are all of its steps.
proof fn lemma_two_right<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    b: ShownStep,
)
    requires
        a.number == 1 && a.before is None && a.stage == 0 && a.input_token@ == leaf_row(1),
        b.number == 2 && b.before == Some(1usize) && b.stage == 0 && b.input_token@ == leaf_row(2)
            && b.request == a.request,
        step_seen(x, a) && step_seen(x, b) && x.asked_shown(
            ReqId(a.request),
            node(2),
            zero_settings(),
        ),
    ensures
        looks_right(x, seq![a, b], seq![a.request]),
{
    let (ss, qs) = (seq![a, b], seq![a.request]);
    assert forall|s: nat| 1 <= s < n_steps() implies step_right(
        x,
        #[trigger] seen_step(ss, s),
        s,
        qs[step_request(s) as int],
    ) by {
        assert(s == 1 || s == 2);
        assert(settings_row(s) == zero_settings());
    }
}

/// **The looks at the last state itself**: what it shows of its memory and its plans.
fn end_seen<'a, 'b, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: &'b OneExecution<'a, P, F, B>,
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
) -> (r: Option<Ghost<SessionShown<'b>>>)
    requires
        s.execution_state().startup().served().raw().plans@.len() == 2 && table_loaded(
            s.execution_state().startup().spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
    ensures
        r matches Some(v) ==> {
            &&& shows(parts_of(s.execution_state()), v@) && shows_last_state(v@) && plan_replays(
                parts_of(s.execution_state()).path,
            )
            &&& startup_seen(s.execution_state().startup(), files) && B::copy_code() == code(0xc0)
        },
{
    let v = s.look();
    let o = s.look_startup();
    let runs = s.look_runs(TOKEN_PLAN)?;
    if !check_last_state(&v) || !is_plan(o, Ghost(files)) || !slice_matches(&runs) {
        return None;
    }
    Some(Ghost(v))
}

/// What the session shows after both records, all of it at one state: the two steps, the look at
/// the end and the startup.
fn both_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: &OneExecution<'a, P, F, B>,
    steps: (StepName, StepName),
    asker: u64,
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
    Ghost(t): Ghost<Track<'a, P, F, B>>,
) -> (r: Option<Ghost<Seen<'a, P, F, B>>>)
    requires
        parts_of(s.execution_state()).asked_shown(ReqId(asker), node(2), zero_settings()),
        s.execution_state().startup().served().raw().plans@.len() == 2 && table_loaded(
            s.execution_state().startup().spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
        record_went(t.t.0, 1, t.n.0) && record_went(t.t.1, 2, t.n.1) && t.t.1.old == t.t.0.new
            && t.t.1.new == s.execution_state(),
    ensures
        r matches Some(z) ==> {
            &&& looks_seen(z@) && trace_right(t, z@) && z@.last == s.execution_state()
            &&& startup_seen(s.execution_state().startup(), files) && B::copy_code() == code(0xc0)
        },
{
    let _p = both_steps(s, steps, asker)?;
    let _v = end_seen(s, Ghost(files))?;
    let ghost z = Seen {
        looked: t.t.1.new,
        steps: seq![_p@.0, _p@.1],
        clients: seq![_p@.0.request],
        backs: seq![t.t.0.back, t.t.1.back],
        n: seq![t.n.0, t.n.1],
        last: t.t.1.new,
        v: _v@,
    };
    proof {
        lemma_looks(t, z);
    }
    Some(Ghost(z))
}

/// The claim holds of the session that went through both records: the session shows it of its state
/// (`serves`).
fn claim_shown<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: &OneExecution<'a, P, F, B>,
)
    ensures
        claim_holds(s.execution_state()),
{
    s.serves();
}

/// **The two records of a session that let one request in**: `root` is its first step's parent.
/// What the looks showed of all its states.
pub(crate) fn two_records<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: OneExecution<'a, P, F, B>,
    root: StepName,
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
    let x = both_records(s, root)?;
    let (s, steps, asker) = (x.o, x.steps, x.asker);
    let ghost t = x.t@;
    let _z = both_seen(&s, steps, asker, Ghost(files), Ghost(t))?;
    claim_shown(&s);
    Some((s, Ghost((_z@, t))))
}

/// **What the looks showed is what the proofs about the reached state ask for.**
proof fn lemma_looks<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: Track<'a, P, F, B>,
    z: Seen<'a, P, F, B>,
)
    requires
        trace_right(t, z) && z.looked == z.last && z.backs == seq![t.t.0.back, t.t.1.back] && z.n
            == seq![t.n.0, t.n.1],
        shows(parts_of(z.last), z.v) && shows_last_state(z.v) && plan_replays(
            parts_of(z.last).path,
        ),
        z.steps.len() == 2 && z.steps == seq![z.steps[0], z.steps[1]] && z.clients == seq![
            z.steps[0].request,
        ],
        looks_right(parts_of(z.last), z.steps, z.clients),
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
    lemma_goes_on(z.last, z.last);
    lemma_backs(t);
    assert forall|k: nat| 1 <= k < n_steps() implies #[trigger] output_seen(z, k) by {
        assert(k == 1 || k == 2);
    }
}

// ---------------------------------------------------------------- The client
/// **What the client of stream `x` read, and that the session's trace tells it so**: two words and
/// the end, from the gate `g` of the state `s`.
pub open spec fn heard<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
    x: Stream<u64>,
) -> bool {
    &&& (TokenReader::gate(&x), TokenReader::asks(&x)) == names_of(&g) && claim_right(&g, s)
        && read_right(&x, &g, s)
    &&& read_two(TokenReader::read(&x))
}

/// Whether the client reads that.
pub(crate) fn client_hears<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: &OneExecution<'a, P, F, B>,
    stream: &mut Stream<u64>,
) -> (b: bool)
    requires
        (TokenReader::gate(old(stream)), TokenReader::asks(old(stream))) == names_of(&s.gate())
            && TokenReader::read(old(stream)).len() == 0,
    ensures
        b ==> heard(s.execution_state(), s.gate(), *final(stream)),
{
    if !reads_two(stream) {
        return false;
    }
    let _seen = s.claim_for_stream(stream);
    true
}

/// **How the session of state `s` came about and ended**: its records went one after the other
/// (`sent_so`), and its client's answer is explained and the release claim of what the session did
/// is reached, by the published files that a gate names.
pub open spec fn ended_so<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    &&& sent_so(s)
    &&& exists|g: Gate, x: Stream<u64>| #[trigger]
        client_answered(s, g, x) && claim_reached(s.trace(Gate::opened(&g).pins))
}

/// What this example asks: the one request.
pub(crate) type Asks = Request;

/// What its client read, by the stream.
pub(crate) type Heard = Stream<u64>;

/// A session that went through its run, with what was seen of it and what was heard.
pub(crate) type Went<'a, P, F, B> = (
    OneExecution<'a, P, F, B>,
    Ghost<(Seen<'a, P, F, B>, Track<'a, P, F, B>)>,
    Heard,
);

/// **The whole run of an open session**: the client asks, the session lets it in, both records go
/// out, and the client reads its answer to the end.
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
    let mut answer = front.ask(ask, 0);
    let (s, let_in) = s.admit_waiting();
    let Some(Ok(mut stream)) = answer.take() else {
        return None;
    };
    if let_in.requests.len() != 1 {
        return None;
    }
    let ghost s1 = s.execution_state();
    // Its request slot, before its first record.
    let (s, _sits) = s.update_request_slot(0, RequestSlotUpdate::Claim);
    proof {
        reveal(ExecutionState::admit_waiting_right);
        reveal(steps_let_go);
        s1.lemma_grew(&s0);
        s.execution_state().lemma_grew(&s1);
    }
    let (s, went) = two_records(s, let_in.requests[0].root, Ghost(files))?;
    if !client_hears(&s, &mut stream) {
        return None;
    }
    Some((s, went, stream))
}

/// **A session whose records went out so and whose client heard its answer ended so** (`ended_so`).
pub(crate) proof fn lemma_ended<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    g: Gate,
    x: Stream<u64>,
)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o)
            && sent_so(s),
        Gate::opened(&g) == o.says(Gate::opened(&g).pins) && heard(s, g, x),
    ensures
        ended_so(s),
{
    hide(one_d);
    the_client_is_answered(s, o, g, x);
}

/// The words of the plan's node 2, as the look names it.
proof fn lemma_reference_node_id()
    ensures
        coral_graph_ir::data::reference_node_id(2) == node(2),
{
}

/// A record leaves verified startup as it was.
proof fn lemma_startup_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
)
    requires
        t.sent.grew(&t.old) && t.seen.grew(&t.sent) && t.back.grew(&t.seen) && t.new.grew(&t.back),
    ensures
        t.new.startup() == t.old.startup(),
{
    t.sent.lemma_grew(&t.old);
    t.seen.lemma_grew(&t.sent);
    t.back.lemma_grew(&t.seen);
    t.new.lemma_grew(&t.back);
}

/// A record also leaves what the request asked for as it was.
proof fn lemma_settings_kept<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: States<'a, P, F, B>,
    q: ReqId,
    v: TensorDataV,
)
    requires
        t.sent.grew(&t.old) && t.seen.grew(&t.sent) && t.back.grew(&t.seen) && t.new.grew(&t.back),
        parts_of(t.old).asked_shown(q, node(2), v),
    ensures
        parts_of(t.new).asked_shown(q, node(2), v),
{
    lemma_asked_kept(t.old, t.sent, q, node(2), v);
    lemma_asked_kept(t.sent, t.seen, q, node(2), v);
    lemma_asked_kept(t.seen, t.back, q, node(2), v);
    lemma_asked_kept(t.back, t.new, q, node(2), v);
}

} // verus!
