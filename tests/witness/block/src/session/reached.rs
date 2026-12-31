//! **A real session serves a block diffusion request, and reaches a state of which `parts_hold`
//! holds** (`block_reaches`). `together` says of every session state with `parts_hold` that all the
//! claim's assumptions hold of one run of it. Here such a state is made: checked code opens the
//! deployment, then drives the session's own calls (the load, the record that takes in the prompt,
//! two rounds), and compares what the session shows between the calls with the example's values.
//! `true` says that the state it reached is one.
//!
//! Where a comparison fails, or a call refuses, the answer is `false`, which says nothing. That the
//! answer is `true` is no theorem: a test runs the function on the CPU backend and sees it.
//!
//! | What it keeps | Of which state |
//! |---|---|
//! | the free outboxes: the round on its way has the other one | after each round's submission |
//! | the output's record and bytes, before its delivery | after each look at what finished (`came_back`) |
//! | the three live steps: their numbers, the step before each, the round before | the last (`chain::looks_right`) |
//! | the homes, the names' numbers, the rows, four records collected | the last (`check_last_state`) |
use super::args::homes_match;
use super::data::{deployment, model};
use super::linked::{OneLinked, OneRule};
#[cfg(verus_keep_ghost)]
use super::linked::OneOps;
use super::opens::{opened, Opens};
use super::outbox::boxes_match;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_execution::session::opened::CheckedLoadPlan;
use coral_runtime_session::execution_state::built_of::shown::{ShownRound, ShownStep};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::look::SessionShown;
use coral_runtime_session::execution_state::names::{
    InvocationId, NamedBatchedRequest, InputSource, HostOutputName, ReqName, StepName,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::steps_let_go;
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_session::execution_state::ExecutionState;
use coral_kernel_host::fill::FillKernel;
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::open::{AtDevice, BackendOpener, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, Request};
#[cfg(verus_keep_ghost)]
use {
    super::{
        args::{four_here, homes_here, lemma_args_are, lemma_outbox_row},
        blocks::{lemma_ints_are, lemma_records_like, one_part, weight_bytes},
        chain::{lemma_took_in, looks_right, prompt_bytes, prompt_row, rows_at},
        conditions::opened_by,
        deploy::*,
        emits::{
            self, block_out, both_first, lemma_first_output, lemma_seen_output, lemma_two_outputs,
            lemma_words, read_bytes_of, tells,
        },
        fit::{self, read_like, rows_like, state_like},
        fits::lemma_runs_on,
        host::{lemma_range, range_of},
        is_run::OneParts,
        kinds::{self, lemma_kinds_and_steps},
        opens::startup_is,
        outbox::{lemma_later, lemma_outbox_at, lemma_sent_later, sent_seen},
        path_run::{run_subs, submitted},
        plans::*,
        ran::{logs_values, words_like},
        reads::lemma_reads_here,
        run::*,
        together::parts_hold,
        world::*,
    },
    crate::model::block_words,
    coral_runtime_execution::session::{
        names::SubmittedAs,
        opened_ok::opened_ok,
        opened_plans::plans_opened,
        path::{groups::path_state, look::lemma_rows_seen},
        pinned_ingress::{lemma_load_fix, loaded_weights},
    },
    coral_runtime_session::execution_state::{
        built_of::{
            lemma_parts_of,
            outbox_seen::lemma_went_out,
            parts_of,
            reads_back::lemma_grew_emitted,
            state_seen::{lemma_grew_seen, lemma_later_on, lemma_startup_seen},
        },
        calls::open_right,
        look::shows,
    },
    coral_runtime_table_checks::staged_facts::record_check::InboxPart,
    coral_runtime_plugin::plugin::{checkpoint::nats, step_rule::StepRule},
    coral_spec::execution::plan_verifier::is_host,
    coral_spec::optimization::rewrite::*,
    coral_spec::execution::memory::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Served, ReqId};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
use vstd::prelude::*;
// The `@` of a list: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// A session of this deployment, and its owner.
pub(crate) type One<'a, P, F, B> = ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, u64>;

/// The same, with every call.
pub(crate) type OneExecution<'a, P, F, B> = CheckedExecution<
    'a,
    P,
    OneLinked,
    OneRule,
    F,
    B,
    FillKernel,
    u64,
>;

/// Where the contracts come from, and the files with their digests: what the caller of
/// `block_reaches` has beside the request.
pub struct BlockGiven<'x, F: CheckpointFormat> {
    /// Of each contract the declaration that it comes from.
    pub origins: &'x [Option<OriginData>],
    /// The checkpoint and its digests.
    pub files: (Vec<CheckpointFile<F>>, &'x [[u8; 32]]),
}

// ---------------------------------------------------------------- What is compared
/// Records 0 to `k` were collected, and nothing is on its way.
pub open spec fn at_rest<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, k: nat) -> bool {
    let r = x.own.ghost_readouts();
    !x.stopped && r.flights.len() == 0 && r.collected == k + 1 && x.path.next == k + 1
}

/// That, and the output of record `k`, a round, waits under the number `n`: its block.
pub open spec fn came_back<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    k: nat,
    n: u64,
) -> bool {
    let r = x.own.ghost_readouts();
    let i = r.places[n] as int;
    at_rest(x, k) && r.places.contains_key(n) && 0 <= i < r.ready.len() && r.ready[i].record == k
        && r.ready[i].out.codec == TensorCodec::Int(WordKindData::U32) && r.ready[i].out.bytes
        == block_out(k)
}

/// What a look at the last state has to show: four records, all collected; the rows; and the names'
/// numbers, with room for two.
pub open spec fn shows_last_state(v: SessionShown<'_>) -> bool {
    &&& v.quiet && v.collected == 4 && v.next == 4
    &&& v.devices_and_hosts.0@ == seq![1u64] && v.devices_and_hosts.1@ == seq![0u64, 2u64]
    &&& homes_here(v.homes@, v.plan_homes@, (v.names.0 as int, v.names.1 as int))
}

/// Whether it does.
fn check_last_state(v: &SessionShown<'_>) -> (b: bool)
    ensures
        b ==> shows_last_state(*v),
{
    let r = v.quiet && v.collected == 4 && v.next == 4 && v.devices_and_hosts.0.len() == 1
        && v.devices_and_hosts.0[0] == 1 && v.devices_and_hosts.1.len() == 2
        && v.devices_and_hosts.1[0] == 0 && v.devices_and_hosts.1[1] == 2 && homes_match(v);
    proof {
        if r {
            assert(v.devices_and_hosts.0@ =~= seq![1u64]);
            assert(v.devices_and_hosts.1@ =~= seq![0u64, 2u64]);
        }
    }
    r
}

/// Whether `v` is a tensor of `u32` words of shape `shape` with these bytes.
fn is_u32_tensor(v: &TensorData, shape: &[u64], bytes: &[u8]) -> (r: bool)
    ensures
        r ==> v@ == (TensorDataV {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: nats(shape@),
            bytes: bytes@,
        }),
{
    let r = matches!(v.codec, TensorCodec::Int(WordKindData::U32)) && same_u64s(
        v.shape.as_slice(),
        shape,
    ) && same_bytes(v.bytes.as_slice(), bytes);
    r
}

/// Whether two lists are one.
fn same_u64s(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// The same of bytes.
fn same_bytes(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether `b` are the bytes of round `k`'s block: a mask and token 1, then tokens 0 and 1.
fn is_block(b: &[u8], k: u8) -> (r: bool)
    requires
        k == 2 || k == 3,
    ensures
        r ==> b@ == block_out(k as nat),
{
    let first: [u8; 8] = [2, 0, 0, 0, 1, 0, 0, 0];
    let second: [u8; 8] = [0, 0, 0, 0, 1, 0, 0, 0];
    let r = if k == 2 {
        same_bytes(b, &first)
    } else {
        same_bytes(b, &second)
    };
    proof {
        assert(first@ =~= block_out(2) && second@ =~= block_out(3));
    }
    r
}

/// The load's one fact over `files` is the weight: the bytes of `weight_bytes` in host buffer 3.
pub open spec fn weight_loaded<F: CheckpointFormat>(
    w: CheckedLoadPlan,
    files: Seq<CheckpointFile<F>>,
) -> bool {
    loaded_weights(w, files).facts == seq![(BufferId(3), weight_bytes())]
}

/// Whether it is.
fn is_weight<F: CheckpointFormat>(
    w: &CheckedLoadPlan,
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
) -> (r: bool)
    ensures
        r ==> weight_loaded(*w, files@),
{
    if w.images() != 1 {
        return false;
    }
    let Some((b, t)) = w.image(files, pins, 0) else {
        return false;
    };
    // The numbers 1, 0, 0, 0, 2, 0 as `f32`.
    let weight: [u8; 24] = [
        0,
        0,
        0x80,
        0x3f,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0x40,
        0,
        0,
        0,
        0,
    ];
    let held = t.pinned().bytes().to_vec();
    if b != 3 || !same_bytes(held.as_slice(), &weight) {
        return false;
    }
    proof {
        lemma_load_fix(*w, files@);
        assert(weight@ =~= weight_bytes());
        assert(loaded_weights(*w, files@).facts =~= seq![(BufferId(3), weight_bytes())]);
    }
    true
}

/// The two of verified startup's facts that `is_plan` reads. `VerifiedStartup::facts` says many
/// more, which stay here.
fn three_plans<'a, F: CheckpointFormat, B: Backend>(o: &Opens<'a, F, B>)
    requires
        o.served().raw().plans@.len() == 3,
    ensures
        o.spec_opened_plans().spec_plans().len() == 3
            && o.spec_opened_plans().spec_checked_checkpoint().plan() == o.opened_from().load_plan,
{
    o.facts();
    proof {
        reveal(plans_opened);
        reveal(CheckedLoadPlan::checked);
    }
}

/// Whether a startup has the input plan's one inbox part and none for a round, the round's read on
/// row 2; and whether the backend's copy code is the plans'. That the load's one fact is the weight
/// was seen before the session took the files.
fn is_plan<'a, F: CheckpointFormat, B: Backend>(
    o: &Opens<'a, F, B>,
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
) -> (r: bool)
    requires
        o.served().raw().plans@.len() == 3 && weight_loaded(
            o.spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
    ensures
        r ==> startup_seen(*o, files) && B::copy_code() == code(0xc0),
{
    three_plans(o);
    let plans = o.plans();
    let (p, q) = (plans.plan(0), plans.plan(1));
    let (parts, none, rows, hosts) = (
        &p.table_places().parts,
        &q.table_places().parts,
        q.read_rows(),
        plans.hosts(),
    );
    let reads = rows.len();
    if parts.len() != 1 || parts[0].buffer.0 != 3 || parts[0].start != 0 || parts[0].end != 4
        || !none.is_empty() || reads == 0 || rows[0] >= hosts.len() || hosts[rows[0]] != 2 {
        return false;
    }
    proof {
        assert(parts@ =~= one_part());
        assert(none@ =~= Seq::<InboxPart>::empty());
    }
    let copy: [u8; 32] = [0xc0;32];
    let c = B::copy_digest();
    let r = same_bytes(c.as_slice(), &copy);
    proof {
        assert(copy@ =~= code(0xc0)) by {
            reveal(crate::plans::repeated);
        }
    }
    r
}

/// What `is_plan` saw.
pub open spec fn plan_seen<'a, F: CheckpointFormat, B: Backend>(
    o: Opens<'a, F, B>,
    files: Seq<CheckpointFile<F>>,
) -> bool {
    let (p, q) = (o.spec_opened_plans().spec_plans()[0], o.spec_opened_plans().spec_plans()[1]);
    &&& o.spec_opened_plans().spec_plans().len() == 3 && p.spec_table_places().parts@ == one_part()
        && q.spec_table_places().parts@ == Seq::<InboxPart>::empty()
    &&& q.spec_read_hosts().len() > 0
        && o.spec_opened_plans().spec_hosts()[q.spec_read_hosts()[0] as int] == 2
    &&& weight_loaded(o.spec_opened_plans().spec_checked_checkpoint(), files)
}

/// What the look at the session's startup showed: its own checks (`VerifiedStartup::facts`), and
/// `is_plan`'s comparisons.
pub open spec fn startup_seen<'a, F: CheckpointFormat, B: Backend>(
    o: Opens<'a, F, B>,
    files: Seq<CheckpointFile<F>>,
) -> bool {
    plan_seen(o, files) && o.spec_opened_plans().spec_checked_checkpoint().plan()
        == o.opened_from().load_plan
}

// ---------------------------------------------------------------- One record
/// The edges of the step graph: that of the prompt, and that between two rounds.
#[derive(Clone, Copy)]
struct On {
    prompt: u64,
    round: u64,
}

/// The states of the record that takes in the prompt.
pub ghost struct InputStates<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// Before its submission.
    pub old: One<'a, P, F, B>,
    /// After it.
    pub sent: One<'a, P, F, B>,
    /// Once it was seen finished.
    pub new: One<'a, P, F, B>,
}

/// The states of a round.
pub ghost struct RoundStates<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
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

/// **Record 1 went through these states**: submitted, then seen finished. It gives no output.
pub open spec fn input_went<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: InputStates<'a, P, F, B>,
) -> bool {
    &&& t.sent.grew(&t.old) && t.new.grew(&t.sent)
    &&& t.old.holds() && t.sent.holds() && t.new.holds() && at_rest(parts_of(t.new), 1)
}

/// **Round `k` went through these states**: submitted, seen finished, its output `n` named, then
/// delivered.
pub open spec fn round_went<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: RoundStates<'a, P, F, B>,
    k: nat,
    n: u64,
) -> bool {
    &&& t.sent.grew(&t.old) && t.seen.grew(&t.sent) && t.back.grew(&t.seen) && t.new.grew(&t.back)
    &&& t.old.holds() && t.sent.holds() && t.seen.holds() && t.back.holds() && t.new.holds()
    &&& sent_seen(parts_of(t.sent), k) && came_back(parts_of(t.back), k, n)
}

/// What the record of the prompt left: the session, and the step it ran.
struct RanInput<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    o: OneExecution<'a, P, F, B>,
    step: StepName,
    states: Ghost<InputStates<'a, P, F, B>>,
}

/// What a round left: the session, the step it ran and the name of its output.
struct Ran<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    o: OneExecution<'a, P, F, B>,
    step: StepName,
    out: HostOutputName,
    states: Ghost<RoundStates<'a, P, F, B>>,
}

/// One row of a record: it follows `prompt` on the prompt's edge and `round` on the edge between
/// rounds.
fn row_of_one(on: On, prompt: StepName, round: StepName, take: InputSource) -> Vec<
    NamedBatchedRequest,
> {
    let parents: Vec<(u64, StepName)> = vec![(on.prompt, prompt), (on.round, round)];
    let request = NamedBatchedRequest {
        batch_index: 0,
        parents,
        take,
        proposed_tokens: Vec::new(),
        marks: Vec::new(),
    };
    vec![request]
}

/// **Record 1**: the request whose first step's parent is `root` takes in its prompt, one token,
/// and the host waits for it.
fn input_record<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: OneExecution<'a, P, F, B>,
    on: On,
    root: StepName,
) -> (r: Option<RanInput<'a, P, F, B>>)
    ensures
        r matches Some(x) ==> input_went(x.states@) && x.states@.old == o.execution_state()
            && x.states@.new == x.o.execution_state(),
{
    let ghost s0 = o.execution_state();
    o.facts();
    let requests = row_of_one(on, root, root, InputSource::Input { root, lo: 0, hi: 1 });
    let (o, sent) = o.submit_plan(0, requests.as_slice(), &[0]);
    let sent = sent.ok()?;
    let ghost s1 = o.execution_state();
    if sent.steps.len() != 1 || sent.steps[0].steps.as_slice().len() != 1
        || !sent.steps[0].reads.as_slice().is_empty() {
        return None;
    }
    let (o, seen) = o.wait_for(InvocationId(1));
    seen.ok()?;
    let v = o.look();
    if !v.quiet || v.collected != 2 || v.next != 2 {
        return None;
    }
    let step = sent.steps[0].steps.as_slice()[0];
    let ghost t = InputStates { old: s0, sent: s1, new: o.execution_state() };
    proof {
        reveal(shows);
        reveal(ExecutionState::submit_plan_right);
        reveal(ExecutionState::collect_records_ensures);
    }
    Some(RanInput { o, step, states: Ghost(t) })
}

/// **Round `k`**, record 2 or 3: request `q` runs one step after its prompt's step `prompt` and the
/// round `last`, the host waits for it and reads its block, and hands it over.
fn round_record<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    o: OneExecution<'a, P, F, B>,
    k: u8,
    q: ReqName,
    on: On,
    prompt: StepName,
    last: StepName,
) -> (r: Option<Ran<'a, P, F, B>>)
    requires
        k == 2 || k == 3,
    ensures
        r matches Some(x) ==> round_went(x.states@, k as nat, x.out.number) && x.states@.old
            == o.execution_state() && x.states@.new == x.o.execution_state(),
        // The second round is the last: its delivery ended the request.
        k == 3 ==> (r matches Some(x) ==> x.o.execution_state().end_of(ReqId(q.number)) == Some(
            End::Done,
        )),
{
    let ghost s0 = o.execution_state();
    o.facts();
    proof {
        reveal(shows);
    }
    // Each round goes on from the prompt's step: that one stays, and of the round before none does.
    let (o, _stands) = o.update_request_slot(
        0,
        RequestSlotUpdate::Stays(
            if k == 2 {
                1
            } else {
                0
            },
        ),
    );
    let ghost at = o.execution_state();
    let requests = row_of_one(on, prompt, last, InputSource::Parent);
    let (o, sent) = o.submit_plan(1, requests.as_slice(), &[0]);
    let sent = sent.ok()?;
    let ghost s1 = o.execution_state();
    proof {
        lemma_went_out(s1, at, 1, requests@, sent);
        reveal(steps_let_go);
        reveal(ExecutionState::submit_plan_right);
        lemma_later_on(s0, at, s1);
    }
    let w = o.look();
    if w.next != k as u64 + 1 || !boxes_match(w.homes.as_slice()) {
        return None;
    }
    let free = o.look_free_outboxes(0)?;
    let other: u64 = if k == 2 {
        8704
    } else {
        8448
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
    let v = o.look();
    let same = matches!(value.codec, TensorCodec::Int(WordKindData::U32)) && is_block(
        value.bytes.as_slice(),
        k,
    );
    if !v.quiet || v.collected != k as u64 + 1 || v.next != k as u64 + 1 || record != k as u64
        || !same {
        return None;
    }
    let ids: Vec<HostOutputName> = vec![out];
    let (o, handed) = o.deliver(q, ids.as_slice());
    let handed = handed.ok()?;
    if k == 3 && !matches!(handed.ended, Some(End::Done)) {
        return None;
    }
    let step = sent.steps[0].steps.as_slice()[0];
    let ghost t = RoundStates { old: s0, sent: s1, seen: s2, back: s3, new: o.execution_state() };
    proof {
        reveal(ExecutionState::submit_plan_right);
        reveal(ExecutionState::collect_records_ensures);
        reveal(ExecutionState::readback_right);
        reveal(ExecutionState::deliver_right);
    }
    Some(Ran { o, step, out, states: Ghost(t) })
}

// ---------------------------------------------------------------- What the last state says
/// What was seen of a whole run: the states of its three records, and the looks at the last one.
pub ghost struct BlockSeen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// The states of record 1.
    pub first: InputStates<'a, P, F, B>,
    /// The states of the two rounds.
    pub t: (RoundStates<'a, P, F, B>, RoundStates<'a, P, F, B>),
    /// The names of their outputs.
    pub n: (u64, u64),
    /// The last state's homes and numbers.
    pub v: SessionShown<'static>,
    /// Step 1, and the two rounds.
    pub steps: (ShownStep, ShownRound, ShownRound),
}

/// What the looks at the states showed.
pub open spec fn runs_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
) -> bool {
    let x = parts_of(z.t.1.new);
    &&& input_went(z.first) && round_went(z.t.0, 2, z.n.0) && round_went(z.t.1, 3, z.n.1)
    &&& z.t.0.old == z.first.new && z.t.1.old == z.t.0.new
    &&& shows(x, z.v) && shows_last_state(z.v) && looks_right(x, z.steps.0, z.steps.1, z.steps.2)
}

/// **The comparisons all passed.** Opaque: many lemmas here only hand it on.
#[verifier::opaque]
pub open spec fn all_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> bool {
    let x = parts_of(z.t.1.new);
    &&& runs_seen(z) && opened_by(x, o) && B::copy_code() == code(0xc0)
    &&& plan_seen(z.t.1.new.startup(), o.opened_from().files)
    &&& x.path.opened.0 == z.t.1.new.startup().spec_opened_plans()
    &&& x.path.load == loaded_weights(
        z.t.1.new.startup().spec_opened_plans().spec_checked_checkpoint(),
        o.opened_from().files,
    )
}

/// The session's rows are the example's.
proof fn lemma_rows_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        rows_like(parts_of(z.t.1.new).path.sides),
{
    reveal(all_seen);
    reveal(shows);
    let x = parts_of(z.t.1.new);
    let (p, d) = (x.path, one_d());
    lemma_parts_of(z.t.1.new);
    x.lemma_state_seen();
    lemma_rows_seen(p, d);
    lemma_runs_on();
    assert(z.v.devices_and_hosts.0@[0] == 1 && z.v.devices_and_hosts.1@[0] == 0
        && z.v.devices_and_hosts.1@[1] == 2);
    let g = p.sides.devices()[0];
    assert(is_host(d.devices, g.view().host));
    let q = p.opened.0.spec_plans()[1].spec_read_hosts()[0];
    assert(DeviceId(p.opened.0.spec_hosts()[q as int] as nat) != g.view().host);
}

/// Round 2 has its own outbox: the one that was not free while it was on its way.
proof fn lemma_outbox_two<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
        parts_of(z.t.1.new).path.lists.2.len() == 4 && parts_of(z.t.1.new).path.lists.2[2].plan
            == 1,
        four_here(parts_of(z.t.1.new).path),
    ensures
        parts_of(z.t.1.new).path.lists.2[2].args.base[BufferId(3)] == slot_addr(outbox_of(2)),
{
    reveal(all_seen);
    reveal(shows);
    let (t1, t2, last) = (z.t.0, z.t.1, z.t.1.new);
    lemma_rows_reached(z, o);
    lemma_sent_later(t2.sent, t2.seen, t2.back, last);
    lemma_startup_seen(last);
    lemma_outbox_row(parts_of(last).path, 2);
    lemma_sent_later(t1.sent, t1.seen, t1.back, t1.new);
    lemma_later(t1.new, t2.sent);
    lemma_startup_seen(t1.sent);
    lemma_outbox_at(t1.sent, last, 2);
}

/// Round 3 has its own outbox: the one that was not free while it was on its way.
proof fn lemma_outbox_three<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
        parts_of(z.t.1.new).path.lists.2.len() == 4 && parts_of(z.t.1.new).path.lists.2[3].plan
            == 1,
        four_here(parts_of(z.t.1.new).path),
    ensures
        parts_of(z.t.1.new).path.lists.2[3].args.base[BufferId(3)] == slot_addr(outbox_of(3)),
{
    reveal(all_seen);
    reveal(shows);
    let (t1, t2, last) = (z.t.0, z.t.1, z.t.1.new);
    lemma_rows_reached(z, o);
    lemma_sent_later(t2.sent, t2.seen, t2.back, last);
    lemma_startup_seen(last);
    lemma_outbox_row(parts_of(last).path, 3);
    lemma_startup_seen(t2.sent);
    lemma_outbox_at(t2.sent, last, 3);
}

/// **The arguments of the four records**: every buffer at its home, its name, its slot or its
/// outbox, and the integers that its rows count.
proof fn lemma_args_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
        parts_of(z.t.1.new).path.lists.2.len() == 4 && parts_of(z.t.1.new).kinds.len() == 4,
        forall|k: nat|
            k < 4 ==> {
                let s = #[trigger] parts_of(z.t.1.new).path.lists.2[k as int];
                kinds::record_like(s.plan, s.steps, parts_of(z.t.1.new).kinds[k as int], k)
            },
    ensures
        forall|k: nat|
            k < 4 ==> (#[trigger] parts_of(z.t.1.new).path.lists.2[k as int]).args == run_args(k),
{
    reveal(all_seen);
    reveal(shows);
    let x = parts_of(z.t.1.new);
    let c = x.path.opened.1;
    lemma_parts_of(z.t.1.new);
    x.lemma_state_seen();
    x.lemma_holds();
    assert(z.v.devices_and_hosts.0@[0] == 1);
    assert forall|k: int| 0 <= k < 4 implies (#[trigger] x.path.lists.2[k]).plan == plan_of(
        k as nat,
    ) by {
        let s = x.path.lists.2[(k as nat) as int];
        assert(kinds::record_like(s.plan, s.steps, x.kinds[k], k as nat));
    }
    assert(four_here(x.path));
    lemma_outbox_two(z, o);
    lemma_outbox_three(z, o);
    assert forall|k: nat| k < 4 implies (#[trigger] x.path.lists.2[k as int]).args == run_args(
        k,
    ) by {
        lemma_ints_are(x, c, k);
        lemma_args_are(x.path, k);
    }
}

/// The four records are the example's.
proof fn lemma_records_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        parts_of(z.t.1.new).path.lists.2 == run_subs() && parts_of(z.t.1.new).path.lists.0.len()
            == 4,
        parts_of(z.t.1.new).kinds.len() == 4,
        forall|k: nat|
            k < 4 ==> {
                let s = #[trigger] parts_of(z.t.1.new).path.lists.2[k as int];
                kinds::record_like(s.plan, s.steps, parts_of(z.t.1.new).kinds[k as int], k)
            },
{
    reveal(all_seen);
    reveal(shows);
    let x = parts_of(z.t.1.new);
    let l = x.path.lists.2;
    let (a, b, c) = z.steps;
    lemma_parts_of(z.t.1.new);
    lemma_kinds_and_steps(x, a, b, c);
    lemma_args_reached(z, o);
    assert forall|k: int| 0 <= k < 4 implies #[trigger] l[k] == submitted(k as nat) by {
        let s = l[(k as nat) as int];
        assert(kinds::record_like(s.plan, s.steps, x.kinds[k], k as nat) && s.args == run_args(
            k as nat,
        ));
        assert(run_invocation(k as nat).steps == s.steps);
    }
    assert(l =~= run_subs());
}

/// Each host read of an earlier state returned eight bytes, as the last state's list has it.
proof fn lemma_tells<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    s: One<'a, P, F, B>,
    w: Served,
)
    requires
        all_seen(z, o),
        s.holds() && !parts_of(s).stopped && parts_of(s).is_run(w),
        s.startup() == z.t.1.new.startup(),
        parts_of(s).own.ghost_readouts().collected <= parts_of(s).path.next && parts_of(s).path.next
            <= 4,
        parts_of(s).kinds.is_prefix_of(parts_of(z.t.1.new).kinds) && parts_of(
            s,
        ).path.lists.1.is_prefix_of(parts_of(z.t.1.new).path.lists.1) && parts_of(
            s,
        ).path.lists.2.is_prefix_of(parts_of(z.t.1.new).path.lists.2),
    ensures
        tells(parts_of(s), w),
{
    reveal(all_seen);
    reveal(shows);
    let (x, y) = (parts_of(z.t.1.new), parts_of(s));
    lemma_parts_of(s);
    lemma_parts_of(z.t.1.new);
    lemma_records_reached(z, o);
    lemma_rows_reached(z, o);
    lemma_reads_here(x);
    lemma_startup_seen(s);
    lemma_startup_seen(z.t.1.new);
    y.lemma_state_seen();
    y.lemma_read_lens();
    assert forall|k: nat| k < y.own.ghost_readouts().collected implies {
        let s = #[trigger] y.path.lists.2[k as int];
        kinds::record_like(s.plan, s.steps, y.kinds[k as int], k)
    } by {
        assert(y.path.lists.2[k as int] == x.path.lists.2[k as int] && y.kinds[k as int]
            == x.kinds[k as int]);
    }
    assert forall|q: int| 0 <= q < y.path.lists.1.len() implies read_bytes_of(
        y,
        #[trigger] y.path.lists.1[q],
    ).len() == 8 by {
        assert(y.path.lists.1[q] == x.path.lists.1[q]);
        y.lemma_read_whole(q);
        lemma_range(outbox_of((q + 2) as nat));
    }
}

/// `new` is of the same startup as `old`, and has its records, reads and outputs first.
#[verifier::opaque]
spec fn goes_on<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    old: One<'a, P, F, B>,
    new: One<'a, P, F, B>,
) -> bool {
    let (y, x) = (parts_of(old), parts_of(new));
    &&& old.startup() == new.startup() && y.own.ghost_readouts().emitted.is_prefix_of(
        x.own.ghost_readouts().emitted,
    )
    &&& y.kinds.is_prefix_of(x.kinds) && y.path.lists.1.is_prefix_of(x.path.lists.1)
        && y.path.lists.2.is_prefix_of(x.path.lists.2)
}

/// A later state does.
proof fn lemma_goes_on<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    old: One<'a, P, F, B>,
    new: One<'a, P, F, B>,
)
    requires
        new.grew(&old) || new == old,
    ensures
        goes_on(old, new),
{
    lemma_kept(old, new);
    reveal(goes_on);
}

/// And so does a state after that one.
proof fn lemma_goes_on_on<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    a: One<'a, P, F, B>,
    b: One<'a, P, F, B>,
    c: One<'a, P, F, B>,
)
    requires
        goes_on(a, b) && goes_on(b, c),
    ensures
        goes_on(a, c),
{
    reveal(goes_on);
}

/// The state in which the first output waited came before the last one.
proof fn lemma_first_kept<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        goes_on(z.t.0.back, z.t.1.new),
{
    reveal(all_seen);
    let (t1, t2, last) = (z.t.0, z.t.1, z.t.1.new);
    lemma_goes_on(t1.back, t1.new);
    lemma_goes_on(t1.new, t2.sent);
    lemma_goes_on(t2.sent, t2.seen);
    lemma_goes_on(t2.seen, t2.back);
    lemma_goes_on(t2.back, last);
    lemma_goes_on_on(t1.back, t1.new, t2.sent);
    lemma_goes_on_on(t1.back, t2.sent, t2.seen);
    lemma_goes_on_on(t1.back, t2.seen, t2.back);
    lemma_goes_on_on(t1.back, t2.back, last);
}

/// The first output, of the state in which it waited: it is the only one yet, and the last state
/// has it first.
proof fn lemma_first_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        parts_of(z.t.0.back).own.ghost_readouts().emitted == seq![run_emission(2)],
        parts_of(z.t.0.back).own.ghost_readouts().emitted.is_prefix_of(
            parts_of(z.t.1.new).own.ghost_readouts().emitted,
        ),
{
    reveal(all_seen);
    let s = z.t.0.back;
    lemma_first_kept(z, o);
    reveal(goes_on);
    let a = parts_of(s);
    lemma_parts_of(s);
    a.lemma_holds();
    let w = choose|w: Served| #[trigger] a.is_run(w);
    lemma_tells(z, o, s, w);
    lemma_first_output(a, w, a.own.ghost_readouts().places[z.n.0] as int);
}

/// The second output, output `j` of the state in which it waited; the last state has that state's
/// outputs first.
proof fn lemma_second_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> (j: int)
    requires
        all_seen(z, o),
    ensures
        0 <= j < parts_of(z.t.1.back).own.ghost_readouts().emitted.len(),
        parts_of(z.t.1.back).own.ghost_readouts().emitted[j] == run_emission(3),
        parts_of(z.t.1.back).own.ghost_readouts().emitted.is_prefix_of(
            parts_of(z.t.1.new).own.ghost_readouts().emitted,
        ),
{
    // Hidden: 430,842 with it, 440,073 without (dearest of four seeds).
    hide(one_d);
    reveal(all_seen);
    let (t2, last) = (z.t.1, z.t.1.new);
    lemma_kept(t2.back, last);
    let b = parts_of(t2.back);
    lemma_parts_of(t2.back);
    b.lemma_holds();
    let w = choose|w: Served| #[trigger] b.is_run(w);
    lemma_tells(z, o, t2.back, w);
    lemma_seen_output(b, w, b.own.ghost_readouts().places[z.n.1] as int, 3)
}

/// The last state is at rest, with four records collected, and is of this deployment.
proof fn lemma_last_rests<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        ({
            let x = parts_of(z.t.1.new);
            &&& x.holds() && !x.stopped && x.startup.d == one_d()
            &&& x.own.ghost_readouts().flights.len() == 0 && x.own.ghost_readouts().collected == 4
                && x.path.next == 4
        }),
{
    reveal(all_seen);
    reveal(shows);
    lemma_parts_of(z.t.1.new);
}

/// The two host reads of a state are the example's: at its events, out of its outboxes.
#[verifier::opaque]
spec fn reads_here<P: PageReusePolicy, B: Backend>(x: OneParts<P, B, u64>) -> bool {
    let l = x.path.lists.1;
    &&& l.len() == 2 && read_like(l[0], 2) && read_like(l[1], 3)
    &&& l[0].src == range_of(outbox_of(2)) && l[1].src == range_of(outbox_of(3))
}

/// Those of the last state are.
proof fn lemma_reads_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        reads_here(parts_of(z.t.1.new)),
{
    reveal(all_seen);
    lemma_last_rests(z, o);
    lemma_records_reached(z, o);
    lemma_rows_reached(z, o);
    lemma_reads_here(parts_of(z.t.1.new));
    assert(n_reads() == 2 && read_record(0) == 2 && read_record(1) == 3);
    reveal(reads_here);
}

/// The last state tells what its outputs are read with.
proof fn lemma_last_tells<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> (w: Served)
    requires
        all_seen(z, o),
    ensures
        tells(parts_of(z.t.1.new), w),
{
    // Hidden: 332,981 with it, 348,083 without (dearest of four seeds).
    hide(one_d);
    reveal(all_seen);
    let last = z.t.1.new;
    let x = parts_of(last);
    lemma_last_rests(z, o);
    lemma_kept(last, last);
    x.lemma_holds();
    let w = choose|w: Served| #[trigger] x.is_run(w);
    lemma_tells(z, o, last, w);
    w
}

/// The two outputs of the last state, which tells what they are read with.
proof fn lemma_emitted_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> (w: Served)
    requires
        all_seen(z, o),
    ensures
        tells(parts_of(z.t.1.new), w),
        parts_of(z.t.1.new).own.ghost_readouts().emitted == seq![run_emission(2), run_emission(3)],
{
    let w = lemma_last_tells(z, o);
    lemma_first_reached(z, o);
    let j = lemma_second_reached(z, o);
    let (a, b) = (
        parts_of(z.t.0.back).own.ghost_readouts().emitted,
        parts_of(z.t.1.back).own.ghost_readouts().emitted,
    );
    assert(both_first(parts_of(z.t.1.new).own.ghost_readouts().emitted, a, b, j)) by {
        reveal(both_first);
    }
    lemma_two_outputs(parts_of(z.t.1.new), w, a, b, j);
    w
}

/// The words that came back, of a state `x` with the two outputs and the example's two host reads.
proof fn lemma_words_here<P: PageReusePolicy, B: Backend>(x: OneParts<P, B, u64>, w: Served)
    requires
        tells(x, w),
        x.own.ghost_readouts().emitted == seq![run_emission(2), run_emission(3)],
        reads_here(x),
    ensures
        words_like(x.path),
{
    reveal(reads_here);
    assert(emits::reads_listed(x));
    lemma_words(x, w);
}

/// Both outputs, and the bytes that came back.
proof fn lemma_outputs_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        parts_of(z.t.1.new).own.ghost_readouts().emitted == seq![run_emission(2), run_emission(3)],
        words_like(parts_of(z.t.1.new).path) && reads_here(parts_of(z.t.1.new)),
{
    let x = parts_of(z.t.1.new);
    let w = lemma_emitted_reached(z, o);
    lemma_reads_reached(z, o);
    lemma_words_here(x, w);
}

/// A later state has the records, reads and outputs of an earlier one first, and its startup.
proof fn lemma_kept<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    old: One<'a, P, F, B>,
    new: One<'a, P, F, B>,
)
    requires
        new.grew(&old) || new == old,
    ensures
        new.startup() == old.startup(),
        parts_of(old).kinds.is_prefix_of(parts_of(new).kinds) && parts_of(
            old,
        ).path.lists.0.is_prefix_of(parts_of(new).path.lists.0),
        parts_of(old).path.lists.1.is_prefix_of(parts_of(new).path.lists.1) && parts_of(
            old,
        ).path.lists.2.is_prefix_of(parts_of(new).path.lists.2),
        parts_of(old).own.ghost_readouts().emitted.is_prefix_of(
            parts_of(new).own.ghost_readouts().emitted,
        ),
{
    if new.grew(&old) {
        new.lemma_grew(&old);
        lemma_grew_seen(new, old);
        lemma_grew_emitted(new, old);
    }
}

/// What the fills of the last state read is the example's.
proof fn lemma_fills_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        ({
            let x = parts_of(z.t.1.new);
            x.path.lists.0.len() == 4 && forall|k: int|
                0 <= k < 4 ==> fit::record_like(#[trigger] x.path.lists.0[k], k as nat)
        }),
{
    reveal(all_seen);
    reveal(shows);
    let x = parts_of(z.t.1.new);
    let c = x.path.opened.1;
    let (p1, p2, p3) = z.steps;
    lemma_parts_of(z.t.1.new);
    x.lemma_state_seen();
    lemma_rows_reached(z, o);
    lemma_records_reached(z, o);
    lemma_took_in(x, p1, p2, p3);
    x.lemma_holds();
    assert forall|k: nat| 1 <= k < 4 implies ((
    #[trigger] x.kinds[k as int]) matches SubmittedAs::OneRequest { last_step, .. } && last_step
        == rows_at(k)) by {
        let s = x.path.lists.2[k as int];
        assert(kinds::record_like(s.plan, s.steps, x.kinds[k as int], k));
    }
    lemma_records_like(x, c);
}

/// The last state is of this deployment's startup, and its path and its list of steps keep their
/// invariants.
proof fn lemma_startup_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        ({
            let x = parts_of(z.t.1.new);
            let c = x.path.opened.1;
            &&& path_state(x.path, one_d()) && x.engine_right() && opened_by(x, o)
            &&& c.deployment == one_d() && opened_ok::<B, FillKernel>(
                x.path.opened.0,
                c,
                x.path.host.0,
            )
        }),
{
    reveal(all_seen);
    let x = parts_of(z.t.1.new);
    lemma_parts_of(z.t.1.new);
    x.lemma_state_seen();
}

/// Its records and their logs are the example's.
proof fn lemma_logs_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        logs_values(parts_of(z.t.1.new)),
{
    let x = parts_of(z.t.1.new);
    lemma_last_rests(z, o);
    lemma_rows_reached(z, o);
    lemma_records_reached(z, o);
    lemma_outputs_reached(z, o);
    lemma_fills_reached(z, o);
    reveal(reads_here);
    assert forall|k: int| 0 <= k < 4 implies (#[trigger] x.path.lists.2[k]).plan == plan_of(
        k as nat,
    ) && x.path.lists.2[k].args == run_args(k as nat) by {
        assert(x.path.lists.2[k] == submitted(k as nat));
    }
    assert(state_like(x.path));
}

/// **The last state is one that `parts_hold` speaks of.**
proof fn lemma_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: BlockSeen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        parts_hold(parts_of(z.t.1.new), parts_of(z.t.1.new).path.opened.1, o),
{
    lemma_startup_reached(z, o);
    lemma_records_reached(z, o);
    lemma_outputs_reached(z, o);
    lemma_logs_reached(z, o);
}

/// A record leaves verified startup as it was.
proof fn lemma_startup_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: RoundStates<'a, P, F, B>,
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

/// The same of the record of the prompt.
proof fn lemma_input_goes<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    t: InputStates<'a, P, F, B>,
)
    requires
        t.sent.grew(&t.old) && t.new.grew(&t.sent),
    ensures
        t.new.startup() == t.old.startup(),
{
    t.sent.lemma_grew(&t.old);
    t.new.lemma_grew(&t.sent);
}

/// The deployment has three plans.
proof fn lemma_three_plans<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>)
    requires
        startup_is(o),
    ensures
        o.served().raw().plans@.len() == 3,
{
    reveal(plans_opened);
}

/// **A session that `o` opened is one that `opened_by` speaks of**, with what `is_plan` compared.
proof fn lemma_opened_by<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    files: Seq<CheckpointFile<F>>,
)
    requires
        startup_is(o) && o.opened_from().files == files && startup_seen(s.startup(), files),
        s.startup().served() == o.served() && s.startup().opened_from() == o.opened_from()
            && s.startup().step_rule() == o.step_rule(),
    ensures
        opened_by(parts_of(s), o),
        parts_of(s).path.opened.0 == s.startup().spec_opened_plans() && plan_seen(
            s.startup(),
            files,
        ),
        parts_of(s).path.load == loaded_weights(
            s.startup().spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
{
    lemma_startup_seen(s);
}

// ---------------------------------------------------------------- The whole
/// **One request has steps 1 to 3 of the session, and is over**: it asked with the prompt `[1]`
/// (step 1 took that token in), steps 2 and 3 are its two rounds, the second after the first, and
/// the step rule ended it (`End::Done`): it was not cancelled and did not fail. That its last block
/// is settled is said by `together::serves_rounds`.
pub open spec fn request_over<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    exists|a: ShownStep, b: ShownRound, c: ShownRound| #[trigger]
        looks_right(parts_of(s), a, b, c) && s.end_of(ReqId(a.request)) == Some(End::Done)
}

/// **The release claim holds of what the session `s` did**, under any names of the files that it
/// was opened from.
pub open spec fn claim_holds<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    forall|pins: PinnedFiles| release_claim(#[trigger] s.trace(pins))
}

/// **The state `s` of a session is one of which `together` speaks**: it keeps the session's
/// invariant, its parts have `parts_hold`, the release claim holds of it (`claim_holds`), and the
/// request of steps 1 to 3 is over (`request_over`). It does not say that no other request waits.
pub open spec fn shown_state<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> bool {
    s.holds() && parts_hold(parts_of(s), parts_of(s).path.opened.1, o) && claim_holds(s)
        && request_over(s)
}

/// **Opens the deployment, runs its four records on a real session and compares.** `true`: there is
/// a state of a session with `shown_state`: it has `parts_hold`, so a run of it meets all that the
/// claim assumes (`together`); the end-to-end theorem holds of it; and the request was served to
/// its end.
///
/// Every prompt gives this model the same two blocks, since its one op adds the prompt's word to
/// every logit. So what the blocks say does not tell the request apart: the prompt's own token is
/// compared (`looks_right`), and another prompt gives `false` for that reason alone.
pub fn block_reaches<
    P: PageReusePolicy,
    F: CheckpointFormat,
    B: Backend + Send + 'static,
    O: BackendOpener<B = B> + Send + 'static,
>(
    x: BlockGiven<'_, F>,
    openers: Vec<AtDevice<O>>,
    policy: P::Config,
    options: SessionOptions,
    ask: Request,
) -> (r: bool) where O::Join: Send + 'static, B::Comm: Send + 'static
    ensures
        r ==> exists|s: One<'static, P, F, B>, o: Opens<'static, F, B>| #[trigger]
            shown_state(s, o),
{
    let (d, m) = (deployment(), model());
    let Some(o) = opened::<F, B>(&m, &d, x.origins, x.files.0.as_slice(), x.files.1) else {
        return false;
    };
    reaches::<P, F, B, O>(o, x.files, openers, policy, options, ask)
}

/// **The three records after the load, of a session that let one request in**: `root` is its first
/// step's parent. What the looks showed of all its states.
fn three_records<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: OneExecution<'a, P, F, B>,
    root: StepName,
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
) -> (r: Option<Ghost<BlockSeen<'a, P, F, B>>>)
    requires
        <OneRule as DecodeSpec<OneOps>>::words(&s.execution_state().startup().step_rule())
            == block_words() && s.execution_state().startup().served().raw().plans@.len() == 3,
        weight_loaded(
            s.execution_state().startup().spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
    ensures
        r matches Some(z) ==> runs_seen(z@) && claim_holds(z@.t.1.new) && z@.first.old
            == s.execution_state() && startup_seen(z@.t.1.new.startup(), files) && B::copy_code()
            == code(0xc0),
        r matches Some(z) ==> z@.t.1.new.end_of(ReqId(z@.steps.0.request)) == Some(End::Done),
{
    // What the prompt's step took in, by its bytes: the word 1.
    let one: [u8; 4] = [1, 0, 0, 0];
    let row: [u64; 0] = [];
    proof {
        assert(one@ =~= prompt_bytes());
        assert(nats(row@) =~= Seq::<nat>::empty());
    }
    let (Some(g), Some(q)) = (s.shape(), s.request_of(root)) else {
        return None;
    };
    if g.edges.len() != 2 {
        return None;
    }
    // The prompt's edge stands first, and the edge between rounds after it.

    let on = On { prompt: g.edges[0], round: g.edges[1] };
    let a = input_record(s, on, root)?;
    let b = round_record(a.o, 2, q, on, a.step, root)?;
    let c = round_record(b.o, 3, q, on, a.step, b.step)?;
    let s = c.o;
    // The three steps are live still, since nobody dropped one.
    let p1 = s.shown_step(a.step, &one)?;
    let p2 = s.shown_round(b.step)?;
    let p3 = s.shown_round(c.step)?;
    if p1.number != 1 || p1.before.is_some() || p1.stage != 0 || p1.request != q.number
        || !is_u32_tensor(&p1.input_token, &row, &one) {
        return None;
    }
    if p2.number != 2 || p2.before != Some(1usize) || p2.back.is_some() || p2.stage != 1
        || p2.request != p1.request {
        return None;
    }
    let follows = p3.back == Some(2usize);
    if p3.number != 3 || p3.before != Some(1usize) || !follows || p3.stage != 1 || p3.request
        != p1.request {
        return None;
    }
    proof {
        // No record changes verified startup, so it has its three plans still.
        lemma_input_goes(a.states@);
        lemma_startup_goes(b.states@);
        lemma_startup_goes(c.states@);
        lemma_startup_seen(s.execution_state());
    }
    let v = s.look();
    let o = s.look_startup();
    if !check_last_state(&v) || !is_plan(o, Ghost(files)) {
        return None;
    }
    let ghost z = BlockSeen {
        first: a.states@,
        t: (b.states@, c.states@),
        n: (b.out.number, c.out.number),
        v,
        steps: (p1, p2, p3),
    };
    proof {
        assert(looks_right(parts_of(s.execution_state()), p1, p2, p3));
        assert(runs_seen(z));
    }
    // What the session shows of the state it reached.
    s.serves();
    Some(Ghost(z))
}

/// The same as `block_reaches`, of a startup.
fn reaches<
    'a,
    P: PageReusePolicy,
    F: CheckpointFormat,
    B: Backend + Send + 'static,
    O: BackendOpener<B = B> + Send + 'static,
>(
    o: Opens<'a, F, B>,
    from: (Vec<CheckpointFile<F>>, &[[u8; 32]]),
    openers: Vec<AtDevice<O>>,
    policy: P::Config,
    options: SessionOptions,
    ask: Request,
) -> (r: bool) where O::Join: Send + 'static, B::Comm: Send + 'static
    requires
        startup_is(o) && o.spec_opened_plans().units_own() && o.opened_from().files == from.0@,
    ensures
        r ==> exists|s: One<'a, P, F, B>, o: Opens<'a, F, B>| #[trigger] shown_state(s, o),
{
    let (files, pins) = from;
    let ghost (o0, all) = (o, files@);
    // The session takes the files for good, so what they hold is looked at first.
    if !is_weight(o.plans().checked_checkpoint(), files.as_slice(), pins) {
        return false;
    }
    let Ok(devices) = OpenedDevices::open(o.deployment(), openers) else {
        return false;
    };
    // The session's seal, of values that this run really has: so what the seal's maker asks can be
    // met.
    let ghost d = o.served().d();
    let mut parts = devices.into_parts();
    let seal = seal_of(&o, files.as_slice(), &mut parts);
    let devices = parts.whole(Ghost(d));
    let Ok((s, front, _asked)) = OneExecution::<'a, P, F, B>::open(
        o,
        files,
        devices,
        policy,
        options,
        seal,
    ) else {
        return false;
    };
    let ghost s0 = s.execution_state();
    let _answer = front.ask(ask, 0);
    let (s, let_in) = s.admit_waiting();
    if let_in.requests.len() != 1 {
        return false;
    }
    let ghost s1 = s.execution_state();
    // Its request slot, before its first record.
    let (s, _sits) = s.update_request_slot(0, RequestSlotUpdate::Claim);
    proof {
        reveal(open_right);
        reveal(ExecutionState::admit_waiting_right);
        reveal(steps_let_go);
        s1.lemma_grew(&s0);
        s.execution_state().lemma_grew(&s1);
        lemma_three_plans(o0);
    }
    let Some(_z) = three_records(s, let_in.requests[0].root, Ghost(all)) else {
        return false;
    };
    proof {
        let last = _z@.t.1.new;
        lemma_input_goes(_z@.first);
        lemma_startup_goes(_z@.t.0);
        lemma_startup_goes(_z@.t.1);
        lemma_opened_by(last, o0, all);
        reveal(all_seen);
        assert(all_seen(_z@, o0));
        lemma_reached(_z@, o0);
        let (a, b, c) = _z@.steps;
        assert(looks_right(parts_of(last), a, b, c));
        assert(request_over(last));
        assert(shown_state(last, o0));
    }
    true
}

} // verus!
