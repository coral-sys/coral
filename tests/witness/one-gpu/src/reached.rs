//! **A real session reaches a state of which `parts_hold` holds** (`one_reaches`). `lemma_one_run`
//! says of every session state with `parts_hold` that all the claim's assumptions hold of one run
//! of it. Here such a state is made: checked code opens the deployment, then drives the session's
//! own calls (`drive`: the load, a record that takes in the prompt, a record that takes in the next
//! token), and compares what the session shows between the calls with the example's values. `true`
//! says that the state it reached is one.
//!
//! Where a comparison fails, or a call refuses, the answer is `false`, which says nothing. That the
//! answer is `true` is no theorem: a test of each example that has this module runs the function on
//! the CPU backend and sees it (`tests/session_run.rs`, `tests/draft_run.rs`,
//! `tests/built_run.rs`).
//!
//! | What it keeps (`looks_seen`) | Of which state |
//! |---|---|
//! | steps 1 and 2 with their rows, and the settings of their request | one in which both records were sent |
//! | each output's record and bytes, before its delivery | one after the look at what finished |
//! | the homes, the names' numbers, the rows, that a graph was captured, three records collected | the last (`check_last_state`) |
//! | the slice of the token plan's launches that one replay takes, and where the plan's buffers were at the capture | the last (`slice_matches`) |
//!
//! Which staging slot and outbox each record had is seen while it is on its way, so it is the
//! drive's to show (`drive::lemma_slots_reached`).
use super::args::homes_match;
use super::data::{deployment, model};
use super::drive::{runs, Asks};
use super::linked::{Formats, OneLinked, OneRule};
use super::opens::{opened, Opens};
use super::plan_numbers::*;
use super::told::{read_block_len, check_feed_opened, read_table_bytes, RECORDS};
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_session::execution_state::built_of::shown::ShownStep;
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::look::SessionShown;
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::ExecutionState;
use coral_kernel_host::fill::FillKernel;
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::open::{AtDevice, BackendOpener, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use {
    super::{
        args::{
            homes_here, lemma_args_are, lemma_outbox_row, lemma_slot_base, slots_known, three_here,
        },
        blocks::{
            blocks_values, lemma_records_like, one_part, settings_nums, step_took, table_bytes,
        },
        chain::{lemma_chains, lemma_took_in, looks_right},
        conditions::opened_by,
        data::one_words,
        deploy::*,
        drive::{ended_so, lemma_ended, lemma_slots_reached, sent_so},
        emits::{
            self, lemma_all_outputs, lemma_seen_output, lemma_words, read_len, tells, token_bytes,
        },
        fit::{read_like, record_like, rows_like, state_like},
        fits::lemma_runs_on,
        host::{lemma_range, range_of},
        is_run::{session_run, OneParts},
        kinds::{self, batches_outputs_match, lemma_kinds_and_steps, one_edge, row_len, rows_here},
        opens::startup_is,
        outbox::{lemma_outbox_at, sent_seen},
        path_run::{run_subs, submitted},
        plans::*,
        ran::{logs_values, words_like},
        reads::lemma_reads_here,
        replayed::{all_replayed, lemma_replayed, plan_replays},
        run::*,
        size::ROWS,
        together::parts_hold,
        told::{feed_opened, feed_there, lemma_counts, token_num},
        world::*,
    },
    coral_decode_rules::token::rule::lemma_token_links,
    coral_runtime_execution::session::{
        startup_rows::seal_for,
        opened::CheckedLoadPlan,
        opened_plans::plans_opened,
        path::look::lemma_rows_seen,
        pinned_ingress::{lemma_load_fix, loaded_weights},
    },
    coral_runtime_session::execution_state::{
        built_of::{
            lemma_parts_of, parts_of,
            reads_back::lemma_grew_emitted,
            state_seen::{lemma_grew_seen, lemma_startup_seen},
        },
        calls::open_right,
        look::shows,
    },
    coral_runtime_plugin::plugin::{
        serving::{gate::Gate, seal::OpenSeal},
        step_rule::StepRule,
    },
    coral_spec::execution::plan_verifier::is_host,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::Emission,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
use vstd::prelude::*;
// The `@` of a list: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// A session of this deployment, and its owner.
pub type One<'a, P, F, B> = ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, u64>;

/// The same, with every call.
pub type OneExecution<'a, P, F, B> = CheckedExecution<
    'a,
    P,
    OneLinked,
    OneRule,
    F,
    B,
    FillKernel,
    u64,
>;

/// The origins of the contracts, the files with their digests, and the request: what the caller of
/// `one_reaches` has.
pub struct Given<'x, F: CheckpointFormat> {
    /// Which kernel of the library each contract is.
    pub origins: &'x [Option<OriginData>],
    /// The checkpoint and its digests.
    pub files: (Vec<CheckpointFile<F>>, &'x [[u8; 32]]),
}

// ---------------------------------------------------------------- What is compared
/// What a look at the last state has to show: three records, all collected; the rows; a graph; and
/// the names' numbers, with room for three.
pub open spec fn shows_last_state(v: SessionShown<'_>) -> bool {
    &&& v.quiet && v.collected == n_records() && v.next == n_records() && !v.no_graph
    &&& v.devices_and_hosts.0@ == seq![1u64] && v.devices_and_hosts.1@ == seq![0u64, 2u64]
    &&& homes_here(v.homes@, v.plan_homes@, (v.names.0 as int, v.names.1 as int))
}

/// Whether it does.
pub(crate) fn check_last_state(v: &SessionShown<'_>) -> (b: bool)
    ensures
        b ==> shows_last_state(*v),
{
    let r = v.quiet && v.collected == RECORDS && v.next == RECORDS && !v.no_graph
        && v.devices_and_hosts.0.len() == 1 && v.devices_and_hosts.0[0] == 1
        && v.devices_and_hosts.1.len() == 2 && v.devices_and_hosts.1[0] == 0
        && v.devices_and_hosts.1[1] == 2 && homes_match(v);
    proof {
        if r {
            assert(v.devices_and_hosts.0@ =~= seq![1u64]);
            assert(v.devices_and_hosts.1@ =~= seq![0u64, 2u64]);
        }
    }
    r
}

/// Whether `v` is a tensor of `u32` words of shape `shape` with these bytes.
pub(crate) fn is_u32_tensor(v: &TensorData, shape: &[u64], bytes: &[u8]) -> (r: bool)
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

/// Whether `b` are the bytes of the token of step `s`, whose number is `t`.
pub(crate) fn is_token(b: &[u8], t: u8, Ghost(s): Ghost<nat>) -> (r: bool)
    requires
        1 <= s < n_steps() && t == token_num(s),
    ensures
        r ==> b@ == token_bytes(s),
{
    let r = b.len() == 8 && b[0] == t && b[1] == 0 && b[2] == 0 && b[3] == 0 && b[4] == 0 && b[5]
        == 0 && b[6] == 0 && b[7] == 0;
    proof {
        if r {
            assert(b@ =~= token_bytes(s));
        }
    }
    r
}

/// Whether two lists are equal.
pub(crate) fn same_u64s(a: &[u64], b: &[u64]) -> (r: bool)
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
pub(crate) fn same_bytes(a: &[u8], b: &[u8]) -> (r: bool)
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

/// The load's one fact over `files` is the table, with the bytes of the example's.
pub open spec fn table_loaded<F: CheckpointFormat>(
    w: CheckedLoadPlan,
    files: Seq<CheckpointFile<F>>,
) -> bool {
    loaded_weights(w, files).facts == seq![(BufferId(TABLE_SOURCE as nat), table_bytes())]
}

/// Whether it is.
fn is_table<'a, F: CheckpointFormat, B: Backend>(
    o: &Opens<'a, F, B>,
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
) -> (r: bool)
    ensures
        r ==> table_loaded(o.spec_opened_plans().spec_checked_checkpoint(), files@),
{
    let plans = o.plans();
    let w = plans.checked_checkpoint();
    if w.images() != 1 {
        return false;
    }
    let Some((b, t)) = w.image(files, pins, 0) else {
        return false;
    };
    let table = read_table_bytes();
    let held = t.pinned().bytes().to_vec();
    if b != TABLE_SOURCE || !same_bytes(held.as_slice(), &table) {
        return false;
    }
    proof {
        lemma_load_fix(o.spec_opened_plans().spec_checked_checkpoint(), files@);
        assert(table@ =~= table_bytes());
        assert(loaded_weights(o.spec_opened_plans().spec_checked_checkpoint(), files@).facts
            =~= seq![(BufferId(TABLE_SOURCE as nat), table_bytes())]);
    }
    true
}

/// Whether a startup has the token plan's one inbox part and its feed table, its read on row 2; and
/// the backend the copy code of the plans. That the load's one fact is the table was seen before
/// the session took the files.
pub(crate) fn is_plan<'a, F: CheckpointFormat, B: Backend>(
    o: &Opens<'a, F, B>,
    Ghost(files): Ghost<Seq<CheckpointFile<F>>>,
) -> (r: bool)
    requires
        o.served().raw().plans@.len() == 2 && table_loaded(
            o.spec_opened_plans().spec_checked_checkpoint(),
            files,
        ),
    ensures
        r ==> startup_seen(*o, files) && B::copy_code() == code(0xc0),
{
    o.facts();
    proof {
        reveal(plan_seen);
        reveal(plans_opened);
        reveal(CheckedLoadPlan::checked);
    }
    let plans = o.plans();
    let p = plans.plan(TOKEN_PLAN);
    let (parts, rows, hosts) = (&p.table_places().parts, p.read_rows(), plans.hosts());
    let reads = rows.len();
    if parts.len() != 1 || parts[0].buffer.0 != SOURCE || parts[0].start != 0 || parts[0].end as u64
        != read_block_len() || reads == 0 || rows[0] >= hosts.len() || hosts[rows[0]] != 2 {
        return false;
    }
    if !check_feed_opened(&p.table_places().feed) {
        return false;
    }
    proof {
        assert(parts@ =~= one_part());
    }
    let copy: [u8; 32] = [0xc0;32];
    let c = B::copy_digest();
    let r = same_bytes(c.as_slice(), &copy);
    proof {
        assert(copy@ =~= code(0xc0));
    }
    r
}

/// What `is_plan` saw.
#[verifier::opaque]
pub open spec fn plan_seen<'a, F: CheckpointFormat, B: Backend>(
    o: Opens<'a, F, B>,
    files: Seq<CheckpointFile<F>>,
) -> bool {
    let p = o.spec_opened_plans().spec_plans()[TOKEN_PLAN as int];
    &&& o.spec_opened_plans().spec_plans().len() == 2 && p.spec_table_places().parts@ == one_part()
        && feed_opened(p.spec_table_places().feed)
    &&& p.spec_read_hosts().len() > 0
        && o.spec_opened_plans().spec_hosts()[p.spec_read_hosts()[0] as int] == 2
    &&& table_loaded(o.spec_opened_plans().spec_checked_checkpoint(), files)
}

// ---------------------------------------------------------------- What the last state says
/// What was seen of a whole run: the state whose live steps were looked at, those in which each
/// step's output waited, and the last one.
pub ghost struct Seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend> {
    /// In this state each token record was sent, and the steps are live.
    pub looked: One<'a, P, F, B>,
    /// The run's steps there, from step 1 on.
    pub steps: Seq<ShownStep>,
    /// The numbers of the clients' requests.
    pub clients: Seq<u64>,
    /// Where the output of each step waited, from step 1 on.
    pub backs: Seq<One<'a, P, F, B>>,
    /// The numbers that they waited under.
    pub n: Seq<u64>,
    /// The last state.
    pub last: One<'a, P, F, B>,
    /// The look at it.
    pub v: SessionShown<'static>,
}

/// In state `s` the output of step `k` waits under number `n`: its token.
pub open spec fn output_waits<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    k: nat,
    n: u64,
) -> bool {
    let (x, r) = (parts_of(s), parts_of(s).own.ghost_readouts());
    let i = r.places[n] as int;
    &&& s.holds() && !x.stopped && r.collected <= x.path.next <= n_records()
    &&& r.places.contains_key(n) && 0 <= i < r.ready.len() && r.ready[i].record == step_record(k)
        && r.ready[i].note.step == k
    &&& r.ready[i].out.bytes == token_bytes(k)
}

/// What the run's steps took in is the same in a later state.
pub open spec fn leaves_kept<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    old: One<'a, P, F, B>,
    new: One<'a, P, F, B>,
) -> bool {
    forall|k: nat, n: nat|
        1 <= k < n_steps() && n < 3 && #[trigger] parts_of(old).took.values.contains_key(
            value_at(k, n),
        ) ==> parts_of(new).took.values[value_at(k, n)] == parts_of(old).took.values[value_at(k, n)]
}

/// The output of step `k` waited in its state, and the last state goes on from that one.
pub open spec fn output_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    k: nat,
) -> bool {
    output_waits(z.backs[k - 1], k, z.n[k - 1]) && goes_on(z.backs[k - 1], z.last)
}

/// **What the looks showed of the session's states.**
pub open spec fn looks_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
) -> bool {
    &&& z.last.holds() && shows(parts_of(z.last), z.v) && shows_last_state(z.v) && plan_replays(
        parts_of(z.last).path,
    )
    &&& z.looked.holds() && !parts_of(z.looked).stopped && parts_of(z.looked).kinds.len()
        == n_records() && looks_right(parts_of(z.looked), z.steps, z.clients)
    &&& goes_on(z.looked, z.last) && leaves_kept(z.looked, z.last)
    &&& forall|k: nat| 1 <= k < n_steps() ==> #[trigger] output_seen(z, k)
    &&& batches_outputs_match(parts_of(z.last).kinds)
}

/// **The comparisons all passed.** Opaque: many lemmas here only hand it on.
#[verifier::opaque]
pub open spec fn all_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> bool {
    let x = parts_of(z.last);
    &&& looks_seen(z) && opened_by(x, o) && B::copy_code() == code(0xc0)
    &&& plan_seen(z.last.startup(), o.opened_from().files)
    &&& x.path.opened.0 == z.last.startup().spec_opened_plans()
    &&& x.path.load == loaded_weights(
        z.last.startup().spec_opened_plans().spec_checked_checkpoint(),
        o.opened_from().files,
    )
}

/// Verified startup of the last state, as `o` and the look at it say it.
proof fn lemma_opened_known<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        opened_by(parts_of(z.last), o) && plan_seen(z.last.startup(), o.opened_from().files),
        parts_of(z.last).path.opened.0 == z.last.startup().spec_opened_plans(),
        parts_of(z.last).path.load == loaded_weights(
            z.last.startup().spec_opened_plans().spec_checked_checkpoint(),
            o.opened_from().files,
        ),
{
    reveal(all_seen);
}

/// The state whose steps were looked at, and that the last one came after it.
proof fn lemma_looked_known<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        z.looked.holds() && !parts_of(z.looked).stopped && parts_of(z.looked).kinds.len()
            == n_records(),
        looks_right(parts_of(z.looked), z.steps, z.clients),
        goes_on(z.looked, z.last) && leaves_kept(z.looked, z.last),
{
    reveal(all_seen);
}

/// The state in which step `k`'s output waited, and its number.
proof fn lemma_back_known<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    k: nat,
) -> (r: (One<'a, P, F, B>, u64))
    requires
        all_seen(z, o),
        1 <= k < n_steps(),
    ensures
        output_waits(r.0, k, r.1) && goes_on(r.0, z.last),
{
    hide(one_d);
    reveal(all_seen);
    assert(output_seen(z, k));
    (z.backs[k - 1], z.n[k - 1])
}

/// What the look at the last state showed: its rows are the devices 1, 0 and 2.
proof fn lemma_last_look<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        shows(parts_of(z.last), z.v),
        z.v.devices_and_hosts.0@ == seq![1u64] && z.v.devices_and_hosts.1@ == seq![0u64, 2u64],
        B::copy_code() == code(0xc0),
{
    hide(one_d);
    reveal(all_seen);
}

/// Parts that show these rows have these devices.
proof fn lemma_rows_of<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, v: SessionShown<'_>)
    requires
        shows(x, v),
        v.devices_and_hosts.0@ == seq![1u64] && v.devices_and_hosts.1@ == seq![0u64, 2u64],
    ensures
        x.path.sides.devices().len() == 1 && x.path.sides.devices()[0].view().device == DeviceId(1),
        x.path.sides.hosts().len() == 2,
        x.path.sides.hosts()[0].host() == DeviceId(0) && x.path.sides.hosts()[1].host() == DeviceId(
            2,
        ),
{
    reveal(shows);
    assert(v.devices_and_hosts.0@[0] == 1 && v.devices_and_hosts.1@[0] == 0
        && v.devices_and_hosts.1@[1] == 2);
}

/// The devices of the last state's rows, as the look at it showed them.
proof fn lemma_rows_shown<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        parts_of(z.last).path.sides.devices().len() == 1 && parts_of(
            z.last,
        ).path.sides.devices()[0].view().device == DeviceId(1),
        parts_of(z.last).path.sides.hosts().len() == 2,
        parts_of(z.last).path.sides.hosts()[0].host() == DeviceId(0) && parts_of(
            z.last,
        ).path.sides.hosts()[1].host() == DeviceId(2),
        B::copy_code() == code(0xc0),
{
    lemma_last_look(z, o);
    lemma_rows_of(parts_of(z.last), z.v);
}

/// The serving plan has a row that reads, and its host is device 2.
proof fn lemma_reader_seen<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        ({
            let p = parts_of(z.last).path.opened.0;
            &&& p.spec_plans().len() == 2
                && p.spec_plans()[TOKEN_PLAN as int].spec_read_hosts().len() > 0
            &&& p.spec_hosts()[p.spec_plans()[TOKEN_PLAN as int].spec_read_hosts()[0] as int] == 2
        }),
{
    hide(one_d);
    reveal(all_seen);
    reveal(plan_seen);
}

/// The host of the session's one GPU is a host of the deployment, and not the one that reads.
proof fn lemma_fill_host<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        is_host(one_d().devices, parts_of(z.last).path.sides.devices()[0].view().host),
        parts_of(z.last).path.sides.devices()[0].view().host != DeviceId(2),
{
    hide(one_d);
    let x = parts_of(z.last);
    lemma_last_known(z, o);
    lemma_rows_shown(z, o);
    lemma_reader_seen(z, o);
    lemma_parts_of(z.last);
    x.lemma_state_seen();
    lemma_rows_seen(x.path, one_d());
    let g = x.path.sides.devices()[0];
    let q = x.path.opened.0.spec_plans()[TOKEN_PLAN as int].spec_read_hosts()[0];
    assert(DeviceId(x.path.opened.0.spec_hosts()[q as int] as nat) != g.view().host);
}

/// The session's rows are the example's.
pub(crate) proof fn lemma_rows_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        rows_like(parts_of(z.last).path.sides),
{
    hide(one_d);
    lemma_rows_shown(z, o);
    lemma_fill_host(z, o);
    lemma_runs_on();
}

/// The last state runs the example's deployment and was not stopped.
pub(crate) proof fn lemma_last_known<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        z.last.holds() && !parts_of(z.last).stopped && parts_of(z.last).startup.d == one_d(),
{
    hide(one_d);
    reveal(all_seen);
    reveal(shows);
}

/// Each token record has the run's staging slot and outbox. Which ones they have is seen while they
/// are on their way: the drive shows it.
pub open spec fn both_slots<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    forall|k: nat|
        1 <= k < n_records() ==> slots_known(#[trigger] parts_of(s).path.lists.2[k as int].args, k)
}

/// Record `k` of the last state has the run's staging slot and outbox: `sent` is the state right
/// after the record went out.
pub(crate) proof fn lemma_slots_of<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    sent: One<'a, P, F, B>,
    last: One<'a, P, F, B>,
    k: nat,
)
    requires
        1 <= k < n_records(),
        sent.holds() && sent_seen(parts_of(sent), k) && sent.startup() == last.startup(),
        last.holds() && !parts_of(last).stopped && parts_of(last).startup.d == one_d(),
        parts_of(sent).path.lists.0.is_prefix_of(parts_of(last).path.lists.0),
        rows_like(parts_of(last).path.sides) && three_here(parts_of(last).path),
    ensures
        slots_known(parts_of(last).path.lists.2[k as int].args, k),
{
    hide(one_d);
    assert(parts_of(sent).startup.d == parts_of(last).startup.d) by {
        lemma_startup_seen(sent);
        lemma_startup_seen(last);
    }
    lemma_outbox_row(parts_of(last).path, k);
    lemma_outbox_at(sent, last, k);
    lemma_slot_base(parts_of(last).path, k);
}

/// The last state has the run's records, on the example's plans.
pub proof fn lemma_plans_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        three_here(parts_of(z.last).path) && parts_of(z.last).kinds.len() == n_records(),
        forall|k: nat|
            k < n_records() ==> {
                let s = #[trigger] parts_of(z.last).path.lists.2[k as int];
                kinds::record_like(s.plan, s.steps, s.names, parts_of(z.last).kinds[k as int], k)
            },
        forall|k: int|
            1 <= k < n_records() ==> rows_here(#[trigger] parts_of(z.last).kinds[k], k as nat),
        forall|k: int|
            1 <= k < n_records() ==> (#[trigger] parts_of(
                z.last,
            ).path.lists.2[k]).args.ints[rows_param()] == n_rows(k as nat),
{
    hide(one_d);
    reveal(all_seen);
    reveal(shows);
    let x = parts_of(z.last);
    lemma_parts_of(z.last);
    lemma_input_stage(x.startup.rule);
    lemma_kinds_and_steps(x);
    x.lemma_state_seen();
    lemma_rows_shown(z, o);
    let l = x.path.lists.2;
    assert forall|k: int| 0 <= k < n_records() implies (#[trigger] l[k]).plan == plan_of(
        k as nat,
    ) by {
        assert(kinds::record_like(
            l[k as nat as int].plan,
            l[k].steps,
            l[k].names,
            x.kinds[k],
            k as nat,
        ));
    }
    assert forall|k: int| 1 <= k < n_records() implies rows_here(
        #[trigger] x.kinds[k],
        k as nat,
    ) by {
        assert(kinds::record_like(
            l[k as nat as int].plan,
            l[k].steps,
            l[k].names,
            x.kinds[k],
            k as nat,
        ));
    }
}

/// **The arguments of the records**: every buffer at its home, its name, its slot or its outbox,
/// and the counts.
proof fn lemma_args_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last),
    ensures
        forall|k: int|
            0 <= k < n_records() ==> (#[trigger] parts_of(z.last).path.lists.2[k]).args == run_args(
                k as nat,
            ),
{
    hide(one_d);
    let x = parts_of(z.last);
    lemma_plans_reached(z, o);
    lemma_last_known(z, o);
    lemma_parts_of(z.last);
    x.lemma_state_seen();
    x.lemma_holds();
    lemma_opened_known(z, o);
    assert forall|k: int| 0 <= k < n_records() implies (#[trigger] x.path.lists.2[k]).args
        == run_args(k as nat) by {
        lemma_counts(x, x.path.opened.1, k as nat);
        lemma_args_are(x.path, k as nat);
    }
}

/// The records are the run's.
proof fn lemma_records_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last),
    ensures
        parts_of(z.last).path.lists.2 == run_subs(),
        parts_of(z.last).kinds.len() == n_records() && parts_of(z.last).kinds[0] is Load,
        forall|k: int|
            1 <= k < n_records() ==> rows_here(#[trigger] parts_of(z.last).kinds[k], k as nat),
{
    hide(one_d);
    let x = parts_of(z.last);
    let l = x.path.lists.2;
    lemma_plans_reached(z, o);
    lemma_args_reached(z, o);
    assert forall|k: int| 0 <= k < n_records() implies #[trigger] l[k] == submitted(k as nat) by {
        let s = l[k as nat as int];
        assert(kinds::record_like(s.plan, s.steps, s.names, x.kinds[k], k as nat));
        if k > 0 {
            lemma_chain_reached(z, o, k as nat);
        }
        assert(run_invocation(k as nat).steps == s.steps);
    }
    assert(l =~= run_subs());
    let s = l[0nat as int];
    assert(kinds::record_like(s.plan, s.steps, s.names, x.kinds[0], 0));
}

/// The rows of record `k` have the run's chains: the state whose steps were looked at has the same
/// records.
proof fn lemma_chain_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    k: nat,
)
    requires
        all_seen(z, o),
        1 <= k < n_records(),
    ensures
        kinds::chains_here(parts_of(z.last).kinds[k as int]->Tokens_0, k),
{
    hide(one_d);
    let (x, y) = (parts_of(z.last), parts_of(z.looked));
    lemma_plans_reached(z, o);
    let s = x.path.lists.2[k as int];
    assert(kinds::record_like(s.plan, s.steps, s.names, x.kinds[k as int], k));
    lemma_looked_known(z, o);
    reveal(goes_on);
    lemma_parts_of(z.looked);
    y.lemma_read_lens();
    assert(y.kinds[k as int] == x.kinds[k as int]);
    let b = x.kinds[k as int]->Tokens_0;
    assert forall|r: int| 0 <= r < n_batch(k) implies (#[trigger] b.den()[r]).chain == chain_of(
        k,
        r as nat,
    ) by {
        lemma_chain_ends(k, r as nat);
        lemma_chains(y, z.steps, z.clients, k, r as nat, b);
    }
}

/// The chain of batched request `r` of record `k` ends at the last step that the row runs.
proof fn lemma_chain_ends(k: nat, r: nat)
    requires
        1 <= k < n_records() && r < n_batch(k),
    ensures
        chain_of(k, r).len() > 0 && chain_of(k, r).last() == StepId(
            step_at(k, (r + row_len(k) - 1) as nat),
        ),
{
}

/// The rule's input stage is stage 1, and it has one edge.
proof fn lemma_input_stage(rule: OneRule)
    requires
        rule.words() == one_words(),
    ensures
        one_edge(rule),
{
    rule.lemma_reads();
    lemma_token_links(one_words());
    assert(one_words()[0] == 0 && one_words()[2] == 0 && one_words()[4] == 1);
}

/// Each host read of an earlier state returned an outbox, as the last state's list has it.
proof fn lemma_tells<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    s: One<'a, P, F, B>,
    w: Served,
)
    requires
        all_seen(z, o) && both_slots(z.last),
        s.holds() && !parts_of(s).stopped && parts_of(s).is_run(w),
        s.startup() == z.last.startup(),
        parts_of(s).own.ghost_readouts().collected <= parts_of(s).path.next && parts_of(s).path.next
            <= n_records(),
        parts_of(s).kinds.is_prefix_of(parts_of(z.last).kinds) && parts_of(
            s,
        ).path.lists.1.is_prefix_of(parts_of(z.last).path.lists.1) && parts_of(
            s,
        ).path.lists.2.is_prefix_of(parts_of(z.last).path.lists.2),
    ensures
        tells(parts_of(s), w),
{
    hide(one_d);
    reveal(all_seen);
    reveal(shows);
    let (x, y) = (parts_of(z.last), parts_of(s));
    lemma_parts_of(s);
    lemma_parts_of(z.last);
    lemma_records_reached(z, o);
    lemma_rows_reached(z, o);
    lemma_reads_here(x);
    lemma_startup_seen(s);
    lemma_startup_seen(z.last);
    y.lemma_state_seen();
    y.lemma_read_lens();
    assert forall|k: int| 0 < k < y.own.ghost_readouts().collected implies (
    #[trigger] y.path.lists.2[k]).plan == TOKEN_PLAN && rows_here(y.kinds[k], k as nat) by {
        assert(y.path.lists.2[k] == x.path.lists.2[k] && y.kinds[k] == x.kinds[k]);
        assert(x.path.lists.2[k] == submitted(k as nat));
    }
    assert forall|q: int| 0 <= q < y.path.lists.1.len() implies read_len(
        y,
        #[trigger] y.path.lists.1[q],
    ) == 8 * ROWS by {
        assert(y.path.lists.1[q] == x.path.lists.1[q]);
        y.lemma_read_whole(q);
        lemma_range(outbox_of(read_record(q)));
    }
}

/// `new` is of the same startup as `old`, and has its records, reads and outputs first.
#[verifier::opaque]
pub open spec fn goes_on<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    old: One<'a, P, F, B>,
    new: One<'a, P, F, B>,
) -> bool {
    let (y, x) = (parts_of(old), parts_of(new));
    &&& old.startup() == new.startup() && y.path.lists.0.is_prefix_of(x.path.lists.0)
        && y.own.ghost_readouts().emitted.is_prefix_of(x.own.ghost_readouts().emitted)
    &&& y.kinds.is_prefix_of(x.kinds) && y.path.lists.1.is_prefix_of(x.path.lists.1)
        && y.path.lists.2.is_prefix_of(x.path.lists.2)
}

/// A later state does.
pub(crate) proof fn lemma_goes_on<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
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
pub(crate) proof fn lemma_goes_on_on<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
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

/// **The output that waited in an earlier state is the run's**, output `i` of the last state's
/// list.
proof fn lemma_output_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    k: nat,
) -> (i: int)
    requires
        all_seen(z, o) && both_slots(z.last),
        1 <= k < n_steps(),
    ensures
        0 <= i < parts_of(z.last).own.ghost_readouts().emitted.len() && parts_of(
            z.last,
        ).own.ghost_readouts().emitted[i] == run_emission(k),
{
    hide(one_d);
    let (s, n) = lemma_back_known(z, o, k);
    let y = parts_of(s);
    reveal(goes_on);
    lemma_parts_of(s);
    y.lemma_holds();
    let w = choose|w: Served| #[trigger] y.is_run(w);
    lemma_tells(z, o, s, w);
    lemma_seen_output(y, w, y.own.ghost_readouts().places[n] as int, k)
}

/// The last state is at rest, with all records collected, and is of this deployment.
proof fn lemma_last_rests<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        ({
            let x = parts_of(z.last);
            &&& x.holds() && !x.stopped && x.startup.d == one_d()
            &&& x.own.ghost_readouts().flights.len() == 0 && x.own.ghost_readouts().collected
                == n_records() && x.path.next == n_records()
        }),
{
    hide(one_d);
    reveal(all_seen);
    reveal(shows);
    lemma_parts_of(z.last);
}

/// The host reads of a state are the run's: at its events, out of its outboxes.
#[verifier::opaque]
spec fn reads_here<P: PageReusePolicy, B: Backend>(x: OneParts<P, B, u64>) -> bool {
    let l = x.path.lists.1;
    l.len() == n_reads() && forall|q: int|
        0 <= q < n_reads() ==> read_like(#[trigger] l[q], read_record(q)) && l[q].src == range_of(
            outbox_of(read_record(q)),
        )
}

/// Those of the last state are.
proof fn lemma_reads_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last),
    ensures
        reads_here(parts_of(z.last)),
{
    hide(one_d);
    reveal(all_seen);
    lemma_last_rests(z, o);
    lemma_records_reached(z, o);
    lemma_rows_reached(z, o);
    lemma_reads_here(parts_of(z.last));
    reveal(reads_here);
}

/// The last state tells what its outputs are read with.
proof fn lemma_last_tells<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> (w: Served)
    requires
        all_seen(z, o) && both_slots(z.last),
    ensures
        tells(parts_of(z.last), w),
{
    hide(one_d);
    reveal(all_seen);
    let last = z.last;
    let x = parts_of(last);
    lemma_last_rests(z, o);
    x.lemma_holds();
    let w = choose|w: Served| #[trigger] x.is_run(w);
    lemma_tells(z, o, last, w);
    w
}

/// Entry `i` of `es` is the output of step `k`.
spec fn is_output(es: Seq<Emission>, i: int, k: nat) -> bool {
    0 <= i < es.len() && es[i] == run_emission(k)
}

/// The outputs of the last state, which tells what they are read with.
proof fn lemma_emitted_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> (w: Served)
    requires
        all_seen(z, o) && both_slots(z.last),
    ensures
        tells(parts_of(z.last), w),
        outputs_here(parts_of(z.last).own.ghost_readouts().emitted),
{
    hide(one_d);
    let w = lemma_last_tells(z, o);
    let es = parts_of(z.last).own.ghost_readouts().emitted;
    let at = Seq::new(
        (n_steps() - 1) as nat,
        |j: int| choose|i: int| #[trigger] is_output(es, i, (j + 1) as nat),
    );
    assert forall|k: nat| 1 <= k < n_steps() implies #[trigger] emits::stands_at(es, at, k) by {
        let i = lemma_output_reached(z, o, k);
        assert(is_output(es, i, k) && (k - 1 + 1) as nat == k);
        assert(is_output(es, at[k - 1], k));
    }
    lemma_all_outputs(parts_of(z.last), w, at);
    w
}

/// The words that came back, of a state `x` with the run's outputs and its host reads.
proof fn lemma_words_here<P: PageReusePolicy, B: Backend>(x: OneParts<P, B, u64>, w: Served)
    requires
        tells(x, w),
        outputs_here(x.own.ghost_readouts().emitted),
        reads_here(x),
    ensures
        words_like(x.path),
{
    hide(one_d);
    reveal(reads_here);
    assert(emits::reads_listed(x));
    lemma_words(x, w);
}

/// The outputs, and the bytes that came back.
proof fn lemma_outputs_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last),
    ensures
        outputs_here(parts_of(z.last).own.ghost_readouts().emitted),
        words_like(parts_of(z.last).path) && reads_here(parts_of(z.last)),
{
    hide(one_d);
    let x = parts_of(z.last);
    let w = lemma_emitted_reached(z, o);
    lemma_reads_reached(z, o);
    lemma_words_here(x, w);
}

/// A later state has the records, reads and outputs of an earlier one first, and its startup.
pub(crate) proof fn lemma_kept<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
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

/// Such a state is of the example's deployment and rule.
proof fn lemma_looked_startup<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o),
    ensures
        parts_of(z.looked).startup.d == one_d() && parts_of(z.looked).startup.rule.words()
            == one_words(),
{
    hide(one_d);
    lemma_opened_known(z, o);
    lemma_looked_known(z, o);
    lemma_last_known(z, o);
    reveal(goes_on);
    lemma_startup_seen(z.looked);
    lemma_startup_seen(z.last);
}

/// One value that a step took in is there in a later state.
proof fn lemma_leaf_kept<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    old: One<'a, P, F, B>,
    new: One<'a, P, F, B>,
    k: nat,
    n: nat,
)
    requires
        leaves_kept(old, new),
        1 <= k < n_steps(),
        n < 3 && parts_of(old).took.values.contains_key(value_at(k, n)),
    ensures
        parts_of(new).took.values[value_at(k, n)] == parts_of(old).took.values[value_at(k, n)],
{
}

/// **What step `k` took in**, as the last state holds it: the state whose steps were looked at says
/// it.
proof fn lemma_leaves_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
    k: nat,
)
    requires
        all_seen(z, o),
        1 <= k < n_steps(),
    ensures
        step_took(parts_of(z.last).took.values, k),
{
    hide(one_d);
    let y = parts_of(z.looked);
    lemma_looked_known(z, o);
    lemma_looked_startup(z, o);
    lemma_parts_of(z.looked);
    lemma_took_in(y, z.steps, z.clients, k);
    lemma_leaf_kept(z.looked, z.last, k, 0);
    lemma_leaf_kept(z.looked, z.last, k, 1);
    lemma_leaf_kept(z.looked, z.last, k, 2);
    assert(y.took.values[value_at(k, 2)] =~= settings_nums(k));
}

/// Each of the three records went out whole, and its fill read the example's bytes.
proof fn lemma_fills_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last) && feed_there(parts_of(z.last)),
    ensures
        parts_of(z.last).path.lists.0.len() == n_records(),
        forall|k: int|
            0 <= k < n_records() ==> record_like(
                #[trigger] parts_of(z.last).path.lists.0[k],
                k as nat,
            ),
{
    hide(one_d);
    let x = parts_of(z.last);
    let c = x.path.opened.1;
    lemma_opened_known(z, o);
    lemma_last_rests(z, o);
    lemma_parts_of(z.last);
    x.lemma_state_seen();
    x.lemma_holds();
    lemma_rows_reached(z, o);
    lemma_plans_reached(z, o);
    lemma_records_reached(z, o);
    assert forall|s: nat| 1 <= s < n_steps() implies #[trigger] step_took(x.took.values, s) by {
        lemma_leaves_reached(z, o, s);
    }
    assert(blocks_values(x, c)) by {
        reveal(plan_seen);
    }
    lemma_records_like(x, c);
}

/// The last state's lists have the example's values, and so has what came back.
proof fn lemma_values_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last) && feed_there(parts_of(z.last)),
    ensures
        logs_values(parts_of(z.last)),
{
    let x = parts_of(z.last);
    lemma_rows_reached(z, o);
    lemma_records_reached(z, o);
    lemma_outputs_reached(z, o);
    lemma_fills_reached(z, o);
    assert(x.path.lists.1.len() == n_reads() && forall|q: int|
        0 <= q < n_reads() ==> read_like(#[trigger] x.path.lists.1[q], read_record(q))) by {
        reveal(reads_here);
    }
    assert forall|k: int| 0 <= k < n_records() implies (#[trigger] x.path.lists.2[k]).plan
        == plan_of(k as nat) && x.path.lists.2[k].args == run_args(k as nat) by {
        assert(x.path.lists.2[k] == submitted(k as nat));
    }
    assert(state_like(x.path));
}

/// **The last state is one that `parts_hold` speaks of.**
proof fn lemma_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last) && feed_there(parts_of(z.last)),
    ensures
        parts_hold(parts_of(z.last), parts_of(z.last).path.opened.1, o),
{
    hide(one_d);
    let x = parts_of(z.last);
    lemma_opened_known(z, o);
    lemma_last_rests(z, o);
    lemma_parts_of(z.last);
    x.lemma_state_seen();
    lemma_records_reached(z, o);
    lemma_outputs_reached(z, o);
    lemma_values_reached(z, o);
}

/// **Its token records went out as replays.**
proof fn lemma_replays_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    z: Seen<'a, P, F, B>,
    o: Opens<'a, F, B>,
)
    requires
        all_seen(z, o) && both_slots(z.last) && feed_there(parts_of(z.last)),
        plan_replays(parts_of(z.last).path),
    ensures
        all_replayed(parts_of(z.last).path),
{
    hide(one_d);
    reveal(all_seen);
    let x = parts_of(z.last);
    lemma_reached(z, o);
    lemma_last_rests(z, o);
    lemma_replayed(x.path, session_run(x));
}

// ---------------------------------------------------------------- The whole
/// **The release claim holds of what the session `s` did**, under any names of the files that it
/// was opened from.
pub open spec fn claim_holds<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
) -> bool {
    forall|pins: PinnedFiles| release_claim(#[trigger] s.trace(pins))
}

/// **The state `s` of a session is one of which `lemma_one_run` speaks**: it keeps the session's
/// invariant, the release claim holds of it (`claim_holds`), and its records were sent as the
/// example says (`drive::sent_so`). If the example's premise holds of it (`feed_there`; where the
/// example has none, that is `true`), its parts have `parts_hold`, each of its token records went
/// out as a replay of two launches or more, and its client's answer is explained and the claim
/// reached (`drive::ended_so`).
pub open spec fn shown_state<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
) -> bool {
    &&& s.holds() && claim_holds(s) && sent_so(s)
    &&& feed_there(parts_of(s)) ==> parts_hold(parts_of(s), parts_of(s).path.opened.1, o)
        && all_replayed(parts_of(s).path) && ended_so(s)
}

/// **Opens the deployment, runs its three records on a real session and compares.** `true`: there
/// is a state of a session with `shown_state`.
pub fn one_reaches<
    P: PageReusePolicy,
    F: CheckpointFormat,
    B: Backend + Send + 'static,
    O: BackendOpener<B = B> + Send + 'static,
>(
    x: Given<'_, F>,
    openers: Vec<AtDevice<O>>,
    policy: P::Config,
    options: SessionOptions,
    ask: Asks,
) -> (r: bool) where O::Join: Send + 'static, B::Comm: Send + 'static
    ensures
        r ==> exists|s: One<'static, P, F, B>, o: Opens<'static, F, B>| #[trigger]
            shown_state(s, o),
{
    let (d, m) = (deployment(), model());
    let Some(o) = opened::<F, B>(&m, (&d, x.origins), x.files.0.as_slice(), x.files.1) else {
        return false;
    };
    reaches::<P, F, B, O>(o, x.files, openers, policy, options, ask)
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

/// The same as `one_reaches`, of a startup.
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
    ask: Asks,
) -> (r: bool) where O::Join: Send + 'static, B::Comm: Send + 'static
    requires
        startup_is(o) && o.spec_opened_plans().units_own() && o.opened_from().files == from.0@,
    ensures
        r ==> exists|s: One<'a, P, F, B>, o: Opens<'a, F, B>| #[trigger] shown_state(s, o),
{
    // Hidden: 347,432 with it, 503,601 without (dearest of four seeds).
    hide(one_d);
    let (files, pins) = from;
    let ghost (o0, all) = (o, files@);
    // The session takes the files for good, so what they hold is looked at first.
    if !is_table(&o, files.as_slice(), pins) {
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
    let ghost said = OpenSeal::says(&seal@);
    proof {
        reveal(seal_for);
        assert(said == o.says(said.pins));
    }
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
    proof {
        reveal(open_right);
        lemma_two_plans(o0);
    }
    // The clients ask, the records go out, and each client reads its answer to the end (`drive`).
    let Some((_end, _went, _heard)) = runs(s, front, ask, Ghost(all)) else {
        return false;
    };
    proof {
        let (z, t) = _went@;
        lemma_opened_by(z.last, o0, all);
        reveal(all_seen);
        assert(all_seen(z, o0));
        lemma_slots_reached(z, o0, t);
        if feed_there(parts_of(z.last)) {
            lemma_reached(z, o0);
            lemma_replays_reached(z, o0);
            lemma_last_known(z, o0);
            lemma_ended(z.last, o0, _end.gate(), _heard);
        }
        lemma_last_known(z, o0);
        assert(shown_state(z.last, o0));
    }
    true
}

/// The deployment has two plans.
proof fn lemma_two_plans<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>)
    requires
        startup_is(o),
    ensures
        o.served().raw().plans@.len() == 2,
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
    hide(one_d);
    lemma_startup_seen(s);
}

} // verus!
