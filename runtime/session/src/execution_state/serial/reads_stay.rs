//! **An answer that was right when it came stays right.** So the condition of
//! `join::theorem_state_rows` about the host's reads, `host_reads_match_run`, need not be asked of
//! a whole session at once:
//!
//! - `theorem_host_reads_stay`: of a later state it is enough to ask it of the host reads that came
//!   since.
//! - `theorem_host_reads_of_every_state`: along a chain of states, each reached from the one
//!   before, it is enough that each read's answer was right in the state in which it first stands.
//! - `theorem_every_state_rows`: then every state of the chain whose given results are right has a
//!   run with all ten rows.
//!
//! `CheckedExecution::trust_assumptions_consistent` and
//! `CheckedExecution::trust_assumptions_after_reads` offer the theorems to the owner of a session.
//!
//! What a read has to bring back depends only on the given results of the events before it
//! (`build::lemma_step_by_step`). The caller who gives the results may know the answer: a kernel
//! that rounds has many right results, and the theorems take whichever of them the host read.
#[cfg(verus_keep_ghost)]
use super::build::{host_entry, work_for, *};
use super::host::*;
#[cfg(verus_keep_ghost)]
use super::join::{lemma_host_row, *};
use super::later::*;
use super::scene::*;
use super::build::GivenResults;
#[cfg(verus_keep_ghost)]
use super::units::results_right;
use super::super::steps::lines::*;
use super::super::checked_execution::CheckedExecution;
#[cfg(verus_keep_ghost)]
use super::super::theorem::checkpoint_of;
use super::super::theorem::startup_known;
use super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_unit_left;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{captures_of, ran_physical};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{hosts_ran, lemma_state, path_state};
use coral_runtime_runner::runner::record::*;
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::host::*;
use coral_spec::execution::host::*;
use coral_theorems::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;

verus! {

/// **The host reads that `c2` has and `c` has not brought back what `c2`'s run has there.**
// verus-lint: allow(no-new-open-spec): opaque; the condition of a theorem that the owner offers (`trust_assumptions_after_reads`), one line a read.
#[verifier::opaque]
pub open spec fn new_host_reads_match(c: SerialRunInputs, c2: SerialRunInputs, mem0: Mem) -> bool {
    forall|n: int|
        0 <= n < events_of(c2).len() && can_run(c2.d, c2.r)(#[trigger] events_of(c2)[n])
            && work_for(c, events_of(c2)[n]) is None ==> host_read_matches(
            c2,
            stand_at(c2, mem0, n as nat),
            events_of(c2)[n],
        )
}

// ---------------------------------------------------------------- Bytes
/// A range holds what it held where the two memories agree.
pub(super) proof fn lemma_holds_same(m: Mem, m2: Mem, r: MemRange, b: Seq<u8>)
    requires
        holds_at(m, r, b),
        forall|a: Addr| #[trigger] r.addrs().contains(a) ==> same_at(m, m2, a),
    ensures
        holds_at(m2, r, b),
{
    assert(b.len() == r.len) by {
        reveal(holds_at);
    }
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m2.bytes.contains_key(
        Addr { device: r.device(), offset: r.base() + i },
    ) by {
        lemma_byte_same(m, m2, r, b, i);
    }
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m2.bytes[Addr {
        device: r.device(),
        offset: r.base() + i,
    }] == b[i] by {
        lemma_byte_same(m, m2, r, b, i);
    }
    reveal(holds_at);
}

/// A range holds one byte that it held where the two memories agree.
proof fn lemma_byte_same(m: Mem, m2: Mem, r: MemRange, b: Seq<u8>, i: int)
    requires
        holds_at(m, r, b) && 0 <= i < b.len(),
        forall|a: Addr| #[trigger] r.addrs().contains(a) ==> same_at(m, m2, a),
    ensures
        m2.bytes.contains_key(Addr { device: r.device(), offset: r.base() + i }) && m2.bytes[(Addr {
            device: r.device(),
            offset: r.base() + i,
        })] == b[i],
{
    reveal(holds_at);
    let a = Addr { device: r.device(), offset: r.base() + i };
    assert(m.bytes[a] == b[i]);
    assert(r.addrs().contains(a));
    assert(same_at(m, m2, a));
}

/// No input lies in a slot that a read reads, so there the first memories of both states hold
/// nothing.
pub(super) proof fn lemma_slot_bare(
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    ran2: IMap<(DeviceId, int), HostWorkEntry>,
    at: (DeviceId, int),
    a: Addr,
)
    requires
        sources_apart(ran2),
        forall|k: (DeviceId, int)| #[trigger]
            ran.contains_key(k) ==> ran2.contains_key(k) && ran2[k] == ran[k],
        ran2.contains_key(at) && in_slot(ran2[at], a),
    ensures
        same_at(sources_mem(ran), sources_mem(ran2), a),
{
    reveal(sources_apart);
    reveal(sources_mem);
    if sources_mem(ran2).bytes.contains_key(a) {
        let k = choose|k: (DeviceId, int)|
            ran2.contains_key(k) && #[trigger] source_byte(ran2[k], a) is Some;
        assert(source_byte(ran2[k], a) is Some && !in_slot(ran2[at], a));
    }
    if sources_mem(ran).bytes.contains_key(a) {
        let k = choose|k: (DeviceId, int)|
            ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some;
        assert(ran.contains_key(k) && source_byte(ran2[k], a) is Some && !in_slot(ran2[at], a));
    }
}

// ---------------------------------------------------------------- One read
/// An event that had its host work in `c` stands at the same place in both, could run in `c`, and
/// has the same work in `c2`.
proof fn lemma_old_event(c: SerialRunInputs, c2: SerialRunInputs, n: int) -> (at: (DeviceId, int))
    requires
        whole_job(c) && whole_job(c2) && job_grew(c, c2) && events_of(c).is_prefix_of(
            events_of(c2),
        ),
        0 <= n < events_of(c2).len() && work_for(c, events_of(c2)[n]) is Some,
    ensures
        n < events_of(c).len() && events_of(c)[n] == events_of(c2)[n] && can_run(c.d, c.r)(
            events_of(c)[n],
        ),
        work_for(c2, events_of(c2)[n]) == work_for(c, events_of(c2)[n]) && work_for(
            c,
            events_of(c2)[n],
        ) == Some(c.ran[at]) && c.ran.contains_key(at),
{
    reveal(work_for);
    let (es, es2, e) = (events_of(c), events_of(c2), events_of(c2)[n]);
    let at = choose|at: (DeviceId, int)| host_entry(c, e, at);
    reveal(whole_job);
    reveal(job_grew);
    assert(host_entry(c, e, at) && logged(c.r.logs, at.0, at.1, e));
    assert(host_entry(c2, e, at));
    lemma_work_for(c, e, at);
    lemma_work_for(c2, e, at);
    lemma_logged_event(c.d, c.r, at.0, at.1, e);
    assert(part_logged(c.r.logs, (e, at.0))) by {
        reveal(part_logged);
        assert(logged(c.r.logs, (e, at.0).1, at.1, (e, at.0).0));
    }
    assert(any_part(c.r)(e));
    lemma_run_events(c.r.invocations, c.r.invocations.len());
    lemma_run_events(c2.r.invocations, c2.r.invocations.len());
    assert(es.contains(e));
    let k = choose|k: int| 0 <= k < es.len() && es[k] == e;
    assert(es2.subrange(0, es.len() as int)[k] == es2[k]);
    if k < n {
        assert(ref_lt(es2[k], es2[n]));
    } else if n < k {
        assert(ref_lt(es2[n], es2[k]));
    }
    at
}

// ---------------------------------------------------------------- Two states
/// **An answer that was right stays right**: a later state of the session needs its condition (b)
/// only of the host reads that came since.
pub(super) proof fn theorem_host_reads_stay<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    s2: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w: Served,
    w2: Served,
    gs: (GivenResults, GivenResults),
)
    requires
        given_kept(gs.0, gs.1, w.r.invocations.len()),
        s.holds() && s2.holds() && s2.grew(&s) && startup_facts(s, ck),
        s.is_run(w) && s2.is_run(w2),
        last_record_placed(s.session().lists.0) && last_record_placed(s2.session().lists.0),
        host_reads_match_run(job_of(s.session(), w, gs.0), sources_mem(s.session().sides.ran())),
        new_host_reads_match(
            job_of(s.session(), w, gs.0),
            job_of(s2.session(), w2, gs.1),
            sources_mem(s2.session().sides.ran()),
        ),
    ensures
        host_reads_match_run(job_of(s2.session(), w2, gs.1), sources_mem(s2.session().sides.ran())),
{
    let (c, c2) = (job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1));
    let (m, m2) = (sources_mem(c.ran), sources_mem(c2.ran));
    lemma_startup_kept(s, s2, ck);
    lemma_whole_job(s, ck, w, gs.0);
    lemma_whole_job(s2, ck, w2, gs.1);
    lemma_job_grew(s, s2, w, w2, gs);
    theorem_later_job(s, s2, ck, w, w2, gs);
    assert(sources_apart(c2.ran)) by {
        assert(s2.run_holds(w2));
        reveal(ExecutionState::run_holds);
        reveal(sources_right);
    }
    assert forall|n: int|
        0 <= n < events_of(c2).len() && can_run(c2.d, c2.r)(
            #[trigger] events_of(c2)[n],
        ) implies host_read_matches(c2, stand_at(c2, m2, n as nat), events_of(c2)[n]) by {
        let e = events_of(c2)[n];
        if work_for(c, e) is None {
            reveal(new_host_reads_match);
        } else if work_for(c2, e) is Some && work_for(c2, e)->0 is Read {
            let at = lemma_old_event(c, c2, n);
            let (src, bytes) = (c.ran[at]->Read_src, c.ran[at]->Read_bytes);
            assert(host_read_matches(c, stand_at(c, m, n as nat), events_of(c)[n])) by {
                reveal(host_reads_match_run);
            }
            theorem_past_stays(s, s2, ck, w, w2, gs, n as nat);
            assert forall|a: Addr| #[trigger] src.addrs().contains(a) implies same_at(
                stand_at(c, m, n as nat),
                stand_at(c2, m2, n as nat),
                a,
            ) by {
                reveal(job_grew);
                lemma_slot_bare(c.ran, c2.ran, at, a);
                assert(same_at(m, m2, a));
            }
            lemma_holds_same(stand_at(c, m, n as nat), stand_at(c2, m2, n as nat), src, bytes);
        }
    }
    reveal(host_reads_match_run);
}

/// What verified startup gives stays: a session keeps its startup.
proof fn lemma_startup_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    s2: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
)
    requires
        s2.grew(&s),
    ensures
        startup_facts(s2, ck) == startup_facts(s, ck),
{
    reveal(startup_facts);
}

// ---------------------------------------------------------------- The base: a session that read
// nothing yet
/// An entry of a host's log in a session that made no host read is a host unit's.
proof fn lemma_no_read_entry<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    x: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        listed(h.host, h.sides, h.lists, d) && h.lists.1.len() == 0,
        h.sides.inv() && h.sides.logs_are(r.logs),
        forall|i: int|
            0 <= i < h.sides.devices().len() ==> is_device(
                d,
                (#[trigger] h.sides.devices()[i]).view().device,
            ),
        hosts_ran(h.sides, h.lists.0, h.lists.1),
        is_host(d.devices, x) && logged(r.logs, x, n, e),
    ensures
        h.sides.ran()[(x, n)] is Unit,
{
    let (s, recs, reads) = (h.sides, h.lists.0, h.lists.1);
    let j = lemma_host_row(s, d, r.logs, x);
    s.lemma_owners_fit();
    let owner = LogOwner::Host(j as usize);
    lemma_log_of_owners(s);
    assert(owner_in(s, owner));
    assert(log_of(s, owner) == s.hosts()[j].log());
    assert(r.logs[x] == s.hosts()[j].log()) by {
        reveal(Sides::logs_are);
    }
    s.lemma_ran_at(j, n);
    lemma_listed_entries(h.host, s, h.lists, d);
    lemma_logged_entry(h.host, s, recs, reads, owner, n);
    let ent = log_of(s, owner)[n];
    assert(ent == r.logs[x][n] && entry_has(ent, e));
    if ent is Saw {
        reveal(entry_has);
        assert(false);
    }
    let (q, i) = choose|q: int, i: int|
        #![trigger recs[q].placed[i]]
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].ws.len()
            && recs[q].placed[i] == (owner, n as nat) && recs[q].ws[i].owner == owner;
    lemma_listed_item(h.host, s, h.lists, d, q, i);
    assert(recs[q].ws[i].work is Host);
    lemma_unit_left(s, recs, reads, q, i);
}

/// In a session that made no host read, `host_reads_match_run` holds.
pub(super) proof fn lemma_none_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served, given: GivenResults)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w) && last_record_placed(s.session().lists.0),
        s.session().lists.1.len() == 0,
    ensures
        host_reads_match_run(job_of(s.session(), w, given), sources_mem(s.session().sides.ran())),
{
    reveal(work_for);
    let c = job_of(s.session(), w, given);
    lemma_whole_job(s, ck, w, given);
    let (h, pe) = (s.session(), s.path.startup().served().pe());
    lemma_session_runs(h, pe, c.d, c.r);
    lemma_holds_run(&h.sides, &h.steps, c.d, c.r);
    assert(hosts_ran(h.sides, h.lists.0, h.lists.1)) by {
        assert(path_state(s.path.view(), s.path.startup().served().d())) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_state(s.path.view(), s.path.startup().served().d());
    }
    reveal(whole_job);
    assert forall|n: int|
        0 <= n < events_of(c).len() && can_run(c.d, c.r)(
            #[trigger] events_of(c)[n],
        ) implies host_read_matches(
        c,
        stand_at(c, sources_mem(c.ran), n as nat),
        events_of(c)[n],
    ) by {
        let e = events_of(c)[n];
        if work_for(c, e) is Some {
            let at = choose|at: (DeviceId, int)| host_entry(c, e, at);
            assert(host_entry(c, e, at) && logged(c.r.logs, at.0, at.1, e));
            lemma_work_for(c, e, at);
            lemma_no_read_entry(h, c.d, c.r, at.0, at.1, e);
        }
    }
    reveal(host_reads_match_run);
}

// ---------------------------------------------------------------- A session's life
/// **A chain of states of one session**: the first has made no host read, each next one was reached
/// from the one before, no last hand-over failed. `ws[i]` is a run of state `i`, any with the
/// graphs that its GPUs captured.
// verus-lint: allow(no-new-open-spec): opaque; the condition of a theorem that the owner offers (`trust_assumptions_after_reads`), one line a fact.
#[verifier::opaque]
pub open spec fn chain_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(ss: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>, ws: Seq<Served>) -> bool {
    &&& ss.len() == ws.len() && ss.len() > 0
    &&& ss[0].session().lists.1.len() == 0
    &&& forall|i: int|
        0 <= i < ss.len() ==> (#[trigger] ss[i]).holds() && last_record_placed(
            ss[i].session().lists.0,
        )
    &&& forall|i: int|
        0 <= i < ss.len() ==> #[trigger] ss[i].is_run(ws[i]) && ws[i].r.captured == captures_of(
            &ss[i].session().sides,
        )
    &&& forall|i: int| 0 < i < ss.len() ==> (#[trigger] ss[i]).grew(&ss[i - 1])
}

/// **Each answer was right when it came**: each host read, in the state in which it first stands,
/// brought back what the run of the results `given` has there.
// verus-lint: allow(no-new-open-spec): opaque; the condition of a theorem that the owner offers (`trust_assumptions_after_reads`), one line a state.
#[verifier::opaque]
pub open spec fn host_reads_match_states<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(ss: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>, ws: Seq<Served>, given: GivenResults) -> bool {
    forall|i: int|
        0 < i < ss.len() ==> new_host_reads_match(
            job_of(ss[i - 1].session(), ws[i - 1], given),
            job_of((#[trigger] ss[i]).session(), ws[i], given),
            sources_mem(ss[i].session().sides.ran()),
        )
}

/// **If each answer was right when it came, (b) holds of every state of the chain.**
pub(super) proof fn theorem_host_reads_of_every_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    ss: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    ws: Seq<Served>,
    given: GivenResults,
    ck: Checkpoint<F>,
    i: int,
)
    requires
        chain_of(ss, ws) && host_reads_match_states(ss, ws, given) && startup_facts(ss[i], ck),
        0 <= i < ss.len(),
    ensures
        host_reads_match_run(
            job_of(ss[i].session(), ws[i], given),
            sources_mem(ss[i].session().sides.ran()),
        ),
    decreases i,
{
    assert(ss[i].holds() && last_record_placed(ss[i].session().lists.0) && ss[i].is_run(ws[i])) by {
        reveal(chain_of);
    }
    if i == 0 {
        assert(ss[0].session().lists.1.len() == 0) by {
            reveal(chain_of);
        }
        lemma_none_read(ss[0], ck, ws[0], given);
    } else {
        let (s, s2) = (ss[i - 1], ss[i]);
        assert(s.holds() && last_record_placed(s.session().lists.0) && s.is_run(ws[i - 1])
            && s2.grew(&s)) by {
            reveal(chain_of);
        }
        assert(new_host_reads_match(
            job_of(s.session(), ws[i - 1], given),
            job_of(s2.session(), ws[i], given),
            sources_mem(s2.session().sides.ran()),
        )) by {
            reveal(host_reads_match_states);
        }
        lemma_startup_kept(s, s2, ck);
        theorem_host_reads_of_every_state(ss, ws, given, ck, i - 1);
        theorem_host_reads_stay(s, s2, ck, ws[i - 1], ws[i], (given, given));
    }
}

/// **If each answer of the GPU is, when it comes, the one that the run of the given results has
/// there, then after every call some run of the session has all ten rows**, where these results are
/// right.
pub(super) proof fn theorem_every_state_rows<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    ss: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    ws: Seq<Served>,
    given: GivenResults,
    ck: Checkpoint<F>,
    i: int,
) -> (w: Served)
    requires
        chain_of(ss, ws) && host_reads_match_states(ss, ws, given) && startup_facts(ss[i], ck),
        0 <= i < ss.len() == ws.len(),
        results_right(
            job_of(ss[i].session(), ws[i], given),
            sources_mem(ss[i].session().sides.ran()),
        ),
        kept_slots_match_run(
            job_of(ss[i].session(), ws[i], given),
            sources_mem(ss[i].session().sides.ran()),
        ),
    ensures
        trust_assumptions_met(ss[i], w),
{
    theorem_host_reads_of_every_state(ss, ws, given, ck, i);
    reveal(chain_of);
    assert(ss[i].holds() && last_record_placed(ss[i].session().lists.0));
    assert(ss[i].is_run(ws[i]));
    assert(ws[i].r.captured == captures_of(&ss[i].session().sides));
    theorem_state_rows(ss[i], ck, ws[i], given)
}

// ---------------------------------------------------------------- What the owner of a session
// offers
/// **`w` is a run of the session in which all ten rows about what ran hold**, and none for want of
/// its condition: our own duties hold of it, no two calls race, every operation met its integer
/// facts, and so do the conditions about the host's work. Its captured graphs are those that the
/// GPUs made, so it is a run that the session's trace can be (`values::lemma_covered_is_traced`).
// verus-lint: allow(no-new-open-spec): the conclusion of the theorems that the owner offers, one line a kind of row or duty.
pub open spec fn trust_assumptions_met<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served) -> bool {
    &&& s.is_run(w) && w.r.captured == captures_of(&s.session().sides) && ran_physical(
        s.session(),
        w.d,
        w.r,
    ) && device_ok(w.sem, w.d, w.r)
    &&& engine_duties(w.d, w.r) && contracts_apart(w.d, past_run(w.d, w.r))
        && entry_facts_hold_below(w.d, past_run(w.d, w.r), w.r.trace.ops.len() as int)
    &&& host_conditions(w.d, w.r, s.session().sides.ran())
}

/// Condition (a), over `w0`'s logs and records: each result of `given` is right where its unit
/// starts (`results_right`).
pub closed spec fn given_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w0: Served, given: GivenResults) -> bool {
    results_right(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran()))
}

/// Conditions (b) and (c), over `w0`'s logs and records: each host read of the session brought back
/// the bytes that the run of the results `given` had there, and each kept slot went back as that
/// run had left it.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where values reads its body.
pub open(super) spec fn host_answers_match_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w0: Served, given: GivenResults) -> bool {
    let (c, mem0) = (job_of(s.session(), w0, given), sources_mem(s.session().sides.ran()));
    host_reads_match_run(c, mem0) && kept_slots_match_run(c, mem0)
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
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **`theorem_state_rows`, of the session that a caller has.** There is a run to start from,
    /// and from each one: where the last hand-over did not fail, the given results are right and
    /// the answers are told, some run of the session has all ten rows. No runtime effect.
    pub fn trust_assumptions_consistent(&self)
        ensures
            exists|w0: Served| #[trigger]
                self.execution_state().is_run(w0) && w0.r.captured == captures_of(
                    &self.execution_state().session().sides,
                ),
            forall|w0: Served, given: GivenResults|
                #![trigger self.execution_state().is_run(w0), given_right(self.execution_state(), w0, given)]
                self.execution_state().is_run(w0) && w0.r.captured == captures_of(
                    &self.execution_state().session().sides,
                ) && last_record_placed(self.execution_state().session().lists.0) && given_right(
                    self.execution_state(),
                    w0,
                    given,
                ) && host_answers_match_run(self.execution_state(), w0, given) ==> exists|w: Served|
                 #[trigger]
                    trust_assumptions_met(self.execution_state(), w),
    {
        let state = self.state_ref();
        startup_known(state);
        proof {
            let (s, ck) = (*state, checkpoint_of(*state));
            let w1 = lemma_plain_run::<P, L, R, F, B, K, W>(s);
            assert forall|w0: Served, given: GivenResults|
                #![trigger s.is_run(w0), given_right(s, w0, given)]
                s.is_run(w0) && w0.r.captured == captures_of(&s.session().sides)
                    && last_record_placed(s.session().lists.0) && given_right(s, w0, given)
                    && host_answers_match_run(s, w0, given) implies exists|w: Served| #[trigger]
                trust_assumptions_met(s, w) by {
                let w = theorem_state_rows::<P, L, R, F, B, K, W>(s, ck, w0, given);
                assert(trust_assumptions_met(s, w));
            }
        }
    }

    /// **`theorem_every_state_rows`, of a session that a caller has followed** from a state that
    /// had read nothing: if each answer was the right one when it came, some run of the session has
    /// all ten rows. No runtime effect.
    #[allow(clippy::type_complexity, reason = "the states that the caller followed, ghost")]
    pub fn trust_assumptions_after_reads(
        &self,
        Ghost(ss): Ghost<Seq<ExecutionState<'a, P, L, R, F, B, K, W>>>,
        Ghost(ws): Ghost<Seq<Served>>,
        Ghost(given): Ghost<GivenResults>,
    )
        requires
            chain_of(ss, ws) && host_reads_match_states(ss, ws, given) && ss.last()
                == self.execution_state(),
            given_right(self.execution_state(), ws.last(), given),
            kept_slots_match_run(
                job_of(self.execution_state().session(), ws.last(), given),
                sources_mem(self.execution_state().session().sides.ran()),
            ),
        ensures
            exists|w: Served| #[trigger] trust_assumptions_met(self.execution_state(), w),
    {
        let state = self.state_ref();
        startup_known(state);
        proof {
            let ck = checkpoint_of(*state);
            assert(ss.len() == ws.len() && ss.len() > 0) by {
                reveal(chain_of);
            }
            let w = theorem_every_state_rows::<P, L, R, F, B, K, W>(
                ss,
                ws,
                given,
                ck,
                ss.len() - 1,
            );
        }
    }
}

} // verus!
