//! **On conditions that no example meets together yet, a session has a run in which its claim about
//! values covers every token** (`theorem_values_covered`): all ten rows about what ran hold of it
//! and nothing of it is tainted, no value faulted and none was missed, up to the last collected
//! record.
//!
//! Somebody gives a result for each kernel's unit (`build::GivenResults`): what a device left, or
//! what was written down. The theorem asks four things of these results, each at the memories of
//! the run that they make:
//!
//! | | Condition | What it asks |
//! |---|---|---|
//! | (a) | `results_right` | each meets its unit's contract where the unit starts |
//! | (b) | `host_reads_match_run` | each host read brought back the bytes that this run had there |
//! | (c) | `kept_slots_match_run` | each kept slot went back as this run had left it |
//! | (d) | `results_finite` | each number that they compute is finite, where their unit's facts hold |
//!
//! The theorem also asks that the last hand-over did not fail. What the units read are numbers
//! because what they store are (`numbers::lemma_session_untainted`). Results with (a) and (d) exist
//! where every kernel can go on well from every good beginning (`good_goes_on`,
//! `lemma_results_exist`), and (b) is met by results that are chosen for what the host read
//! (`told`).
//!
//! `lemma_covered_is_traced`: the run is one that the session's trace can be, so what the release
//! claim says of such runs it says of this one. `lemma_covered_words` says it of each token that a
//! client was given.
#[cfg(verus_keep_ghost)]
use super::super::numbers::lemma_session_untainted;
use super::super::checked_execution::CheckedExecution;
use super::super::steps::lines::*;
#[cfg(verus_keep_ghost)]
use super::super::theorem::{checkpoint_of, last_collected, lemma_last_collected};
use super::super::theorem::startup_known;
use super::build::*;
use super::join::*;
#[cfg(verus_keep_ghost)]
use super::records::{chained, *};
use super::rows::*;
use super::scene::*;
#[cfg(verus_keep_ghost)]
use super::reads_stay::{host_answers_match_run, trust_assumptions_met};
use super::units::*;
#[cfg(verus_keep_ghost)]
use super::{host::lemma_work_for, received::lemma_staged_for};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_units_launch_once;
#[cfg(verus_keep_ghost)]
use super::super::built_of::traced::lemma_session_traced;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{read_run, rule_run, runs_after, seen_read, word_place};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::lemma_seen_taint;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::client_output_values::{
    lemma_release_client_output_values_ok, client_output_valued,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use super::super::released::trace_from;
use super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::numbers_stay;
use coral_runtime_execution::session::opened_ok::*;
use coral_runtime_plugin::plugin::backend::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::run::unfinished_run::*;
use coral_spec::execution::run::past_run::*;

verus! {

// ---------------------------------------------------------------- Good results
/// **The contract can be met there with every number that it computes finite.**
#[verifier::opaque]
pub open(super) spec fn can_good(
    sem: Sem,
    d: Deployment,
    q: nat,
    u: int,
    args: Args,
    g: Mem,
) -> bool {
    exists|did: UnitResult|
        did_right(sem, d, q, u, args, g, did) && did_finite(sem, d, q, u, args, g, did)
}

/// What somebody wishes of the result of a kernel's unit, by its first event and the memory there.
/// It may be more than that the result is right.
pub type Wish = spec_fn(EventRef, Mem, UnitResult) -> bool;

/// **The contract can be met there with finite numbers and as wished**, where `e` is the unit's
/// first event and `m` the memory.
#[verifier::opaque]
pub(super) open spec fn can_wished(c: SerialRunInputs, e: EventRef, m: Mem, wish: Wish) -> bool {
    exists|did: UnitResult| #[trigger] good_from(c, e, m, did, wish)
}

/// **A beginning of a run**: the memory before each event and after the last one, and what each
/// unit did in it.
pub struct Begun {
    /// The memories. There is one more than there are events.
    pub mems: Seq<Mem>,
    /// The results of the units.
    pub units: IMap<(nat, nat), UnitResult>,
}

/// `e` runs and is the first event of a kernel's unit.
pub(super) open spec fn starts_kernel_unit(c: SerialRunInputs, e: EventRef) -> bool {
    e.local == 0 && can_run(c.d, c.r)(e) && is_kernel_unit(
        c.d,
        c.r.invocations[e.step as int].plan,
        e.unit as int,
    )
}

/// What a unit did from memory `m` meets its contract, all that it computed are numbers, and it is
/// as wished.
pub(super) open spec fn good_from(
    c: SerialRunInputs,
    e: EventRef,
    m: Mem,
    did: UnitResult,
    wish: Wish,
) -> bool {
    let st = c.r.invocations[e.step as int];
    wish(e, m, did) && did_right(c.sem, c.d, st.plan, e.unit as int, st.args, gpu_part(c.d, m), did)
        && did_finite(c.sem, c.d, st.plan, e.unit as int, st.args, gpu_part(c.d, m), did)
}

/// The job `c` with these results.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, a job with one field set
pub open(super) spec fn given_these(c: SerialRunInputs, units: GivenResults) -> SerialRunInputs {
    SerialRunInputs { given: units, ..c }
}

/// Event `i` did what its unit did (or is not in the run), and a kernel's unit that starts there is
/// good.
pub(super) closed spec fn good_step(c: SerialRunInputs, b: Begun, wish: Wish, i: int) -> bool {
    let e = events_of(c)[i];
    &&& b.mems[i + 1] == if can_run(c.d, c.r)(e) {
        apply(b.mems[i], effect(given_these(c, b.units), e))
    } else {
        b.mems[i]
    }
    &&& starts_kernel_unit(c, e) ==> good_from(c, e, b.mems[i], b.units[(e.step, e.unit)], wish)
}

/// The run's first `n` events, all good, from `mem0`.
#[verifier::opaque]
pub open(super) spec fn good_beginning(
    c: SerialRunInputs,
    mem0: Mem,
    b: Begun,
    wish: Wish,
    n: nat,
) -> bool {
    &&& b.mems.len() == n + 1 && b.mems[0] == mem0
    &&& forall|i: int| 0 <= i < n ==> #[trigger] good_step(c, b, wish, i)
}

/// **After every good beginning, a kernel's unit that comes next can store a good result**, which
/// is one that is right, finite where it computes, and as wished. A beginning may hold a copy of
/// bytes that are not numbers.
#[verifier::opaque]
pub open(super) spec fn good_goes_on(c: SerialRunInputs, mem0: Mem, wish: Wish) -> bool {
    forall|b: Begun, n: nat|
        n < events_of(c).len() && #[trigger] good_beginning(c, mem0, b, wish, n)
            && starts_kernel_unit(c, events_of(c)[n as int]) ==> can_wished(
            c,
            events_of(c)[n as int],
            b.mems[n as int],
            wish,
        )
}

/// The host's work of an event is the same whatever results are given.
pub(super) proof fn lemma_same_work(c: SerialRunInputs, a: GivenResults, e: EventRef)
    requires
        log_rules(c.d, c.r) && host_units_launch_once(c.d),
    ensures
        work_for(given_these(c, a), e) == work_for(c, e),
{
    let x = given_these(c, a);
    reveal(work_for);
    if exists|at: (DeviceId, int)| host_entry(x, e, at) {
        let at = choose|at: (DeviceId, int)| host_entry(x, e, at);
        assert(host_entry(c, e, at));
        lemma_work_for(x, e, at);
        lemma_work_for(c, e, at);
    } else {
        assert forall|at: (DeviceId, int)| !host_entry(c, e, at) by {
            assert(!host_entry(x, e, at));
        }
    }
}

/// An event's effect depends on the result of its own unit alone. The host's work and the staged
/// bytes of an event come from its one entry, whatever the results are.
proof fn lemma_own_unit(c: SerialRunInputs, a: GivenResults, b: GivenResults, e: EventRef)
    requires
        log_rules(c.d, c.r) && host_units_launch_once(c.d),
        a[(e.step, e.unit)] == b[(e.step, e.unit)],
    ensures
        effect(given_these(c, a), e) == effect(given_these(c, b), e),
{
    let (x, y) = (given_these(c, a), given_these(c, b));
    lemma_same_work(c, a, e);
    lemma_same_work(c, b, e);
    assert(staged_for(x, e) == staged_for(y, e)) by {
        reveal(staged_for);
        if exists|at: (DeviceId, int)| is_staged_entry_of(x, e, at) {
            let at = choose|at: (DeviceId, int)| is_staged_entry_of(x, e, at);
            assert(is_staged_entry_of(y, e, at));
            lemma_staged_for(x, e, at.0, at.1);
            lemma_staged_for(y, e, at.0, at.1);
        } else {
            assert forall|at: (DeviceId, int)| !is_staged_entry_of(y, e, at) by {
                assert(!is_staged_entry_of(x, e, at));
            }
        }
    }
    reveal(effect);
}

/// **There is a good beginning of each length.**
proof fn lemma_begins(c: SerialRunInputs, mem0: Mem, wish: Wish, n: nat) -> (b: Begun)
    requires
        good_goes_on(c, mem0, wish) && n <= events_of(c).len(),
        log_rules(c.d, c.r) && host_units_launch_once(c.d),
    ensures
        good_beginning(c, mem0, b, wish, n),
    decreases n,
{
    reveal(good_beginning);
    if n == 0 {
        Begun { mems: seq![mem0], units: IMap::empty() }
    } else {
        let (m, es) = ((n - 1) as nat, events_of(c));
        let (a, last) = (lemma_begins(c, mem0, wish, m), es[n - 1]);
        let (at, now) = ((last.step, last.unit), a.mems[m as int]);
        lemma_run_events(c.r.invocations, c.r.invocations.len());
        let units = if starts_kernel_unit(c, last) {
            assert(can_wished(c, last, now, wish)) by {
                reveal(good_goes_on);
            }
            reveal(can_wished);
            let did = choose|did: UnitResult| #[trigger] good_from(c, last, now, did, wish);
            a.units.insert(at, did)
        } else {
            a.units
        };
        let next = if can_run(c.d, c.r)(last) {
            apply(now, effect(given_these(c, units), last))
        } else {
            now
        };
        let b = Begun { mems: a.mems.push(next), units };
        assert forall|i: int| 0 <= i < n implies #[trigger] good_step(c, b, wish, i) by {
            if i < m {
                let e = es[i];
                assert(good_step(c, a, wish, i));
                assert(ref_lt(e, last));
                assert(b.units[(e.step, e.unit)] == a.units[(e.step, e.unit)]);
                lemma_own_unit(c, a.units, b.units, e);
            }
        }
        b
    }
}

/// The run with the results of a good beginning has the memories of that beginning.
proof fn lemma_begun_stands(c: SerialRunInputs, mem0: Mem, b: Begun, wish: Wish, n: nat, i: nat)
    requires
        good_beginning(c, mem0, b, wish, n) && i <= n <= events_of(c).len(),
    ensures
        stand_at(given_these(c, b.units), mem0, i) == b.mems[i as int],
    decreases i,
{
    reveal(good_beginning);
    if i > 0 {
        lemma_begun_stands(c, mem0, b, wish, n, (i - 1) as nat);
        assert(good_step(c, b, wish, i - 1));
    }
}

/// **Each result of a kernel's unit that ran is as wished**, at the memory of this run where the
/// unit starts.
#[verifier::opaque]
pub(super) open spec fn results_wished(c: SerialRunInputs, mem0: Mem, wish: Wish) -> bool {
    forall|n: int|
        0 <= n < events_of(c).len() && starts_kernel_unit(c, #[trigger] events_of(c)[n]) ==> wish(
            events_of(c)[n],
            stand_at(c, mem0, n as nat),
            result_of(c, events_of(c)[n]),
        )
}

/// **There are results that are right, finite and as wished, where every kernel can go on so from
/// every good beginning** (`good_goes_on`): conditions (a) and (d). Condition (b) is what a wish
/// is for (`told`).
pub(super) proof fn lemma_results_exist(c: SerialRunInputs, mem0: Mem, wish: Wish) -> (given:
    GivenResults)
    requires
        good_goes_on(c, mem0, wish) && units_whole(c),
        log_rules(c.d, c.r) && host_units_launch_once(c.d),
    ensures
        results_right(given_these(c, given), mem0) && results_finite(given_these(c, given), mem0),
        results_wished(given_these(c, given), mem0, wish),
{
    let es = events_of(c);
    let b = lemma_begins(c, mem0, wish, es.len());
    let x = given_these(c, b.units);
    lemma_can_run_closed(c.d, c.r);
    lemma_run_events(c.r.invocations, c.r.invocations.len());
    assert forall|e: EventRef| #[trigger]
        can_run(c.d, c.r)(e) && is_kernel_unit(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ) implies did_right(
        c.sem,
        c.d,
        c.r.invocations[e.step as int].plan,
        e.unit as int,
        c.r.invocations[e.step as int].args,
        gpu_before(x, mem0, e),
        result_of(x, e),
    ) && did_finite(
        c.sem,
        c.d,
        c.r.invocations[e.step as int].plan,
        e.unit as int,
        c.r.invocations[e.step as int].args,
        gpu_before(x, mem0, e),
        result_of(x, e),
    ) by {
        let f = first_of(e);
        assert(in_range(c.r.invocations, e) && in_range(c.r.invocations, f));
        assert(can_run(c.d, c.r)(f)) by {
            reveal(units_whole);
            reveal(is_kernel_unit);
        }
        assert(es.contains(f));
        let p = choose|p: int| 0 <= p < es.len() && es[p] == f;
        lemma_place(es, p);
        lemma_begun_stands(c, mem0, b, wish, es.len(), p as nat);
        assert(good_step(c, b, wish, p)) by {
            reveal(good_beginning);
        }
        assert(starts_kernel_unit(c, f) && good_from(
            c,
            f,
            b.mems[p],
            b.units[(f.step, f.unit)],
            wish,
        ));
    }
    assert(results_wished(x, mem0, wish)) by {
        assert forall|n: int|
            0 <= n < events_of(x).len() && starts_kernel_unit(
                x,
                #[trigger] events_of(x)[n],
            ) implies wish(
            events_of(x)[n],
            stand_at(x, mem0, n as nat),
            result_of(x, events_of(x)[n]),
        ) by {
            assert(events_of(x) == es);
            lemma_begun_stands(c, mem0, b, wish, es.len(), n as nat);
            assert(good_step(c, b, wish, n)) by {
                reveal(good_beginning);
            }
        }
        reveal(results_wished);
    }
    reveal(results_right);
    reveal(results_finite);
    b.units
}

/// **In a whole state every kernel's unit ran**: each of its events has a part on a GPU, and each
/// part was handed over.
pub(super) proof fn lemma_kernel_units_ran<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    c: SerialRunInputs,
    e: EventRef,
)
    requires
        plans_accepted(h.opened.1.raw, pe) && session_runs(h, pe, c.d, c.r) && session_logs(
            h,
            c.d,
            c.r,
        ) && last_record_placed(h.lists.0),
        forall|x: EventRef| #[trigger] any_part(c.r)(x) ==> can_run(c.d, c.r)(x),
        seal_physical(c.d),
        in_range(c.r.invocations, e) && !unit_host_built(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ),
    ensures
        can_run(c.d, c.r)(e),
{
    let (q, u) = (c.r.invocations[e.step as int].plan, e.unit as int);
    let k = contract_of(c.d, q, u);
    assert(is_event(c.d, c.r, e)) by {
        reveal(session_logs);
        lemma_steps_shape(c.d, c.r);
        assert(invocation_shape_ok(c.d, c.r.invocations[e.step as int]));
        assert(c.r.invocations[e.step as int].units[u].events.len() == k.events.len());
    }
    lemma_event_launched_here(c.d, q, u, e.local as int);
    let x = k.events[e.local as int].launches[0].device;
    assert(launched_on(event_of(c.d, c.r, e), x));
    assert(parts(c.d, c.r, e).contains(x));
    assert(!is_host(c.d.devices, x));
    lemma_gpu_part_logged(h, pe, c.d, c.r, e, x);
    assert(any_part(c.r)(e));
}

/// Unit `u` of record `q` is there in both runs, with its contract's events.
proof fn lemma_unit_there(c: SerialRunInputs, w: Run, mem0: Mem, q: nat, u: nat)
    requires
        over(c, w, mem0) && q < w.invocations.len() && u < w.invocations[q as int].units.len(),
    ensures
        invocation_shape_ok(c.d, w.invocations[q as int]),
        q < c.r.invocations.len() && w.invocations[q as int].plan == c.r.invocations[q as int].plan,
        w.invocations[q as int].units[u as int].events.len() == contract_of(
            c.d,
            w.invocations[q as int].plan,
            u as int,
        ).events.len(),
        w.invocations[q as int].units[u as int].args == w.invocations[q as int].args,
        forall|j: nat|
            j < w.invocations[q as int].units[u as int].events.len() ==> #[trigger] in_range(
                c.r.invocations,
                EventRef { step: q, unit: u, local: j },
            ),
        w.invocations[q as int].units[u as int].events.len() >= 1,
{
    assert(written_so(c.d, w) && ops_name_events(w) && alike(c.r, w)) by {
        reveal(over);
    }
    lemma_chained(c.d, w);
    reveal(chained);
    assert(invocation_shape_ok(c.d, w.invocations[q as int]));
    assert(w.invocations[q as int].units[u as int].events.len()
        == c.r.invocations[q as int].units[u as int].events.len());
}

// ---------------------------------------------------------------- The session
/// A unit that uploads computes nothing.
proof fn lemma_upload_no_body(d: Deployment, q: nat, u: int)
    requires
        seal_physical(d) && q < d.plans.len() && 0 <= u < d.plans[q as int].units.len(),
        !unit_host_built(d, q, u) && !is_kernel_unit(d, q, u),
    ensures
        contract_of(d, q, u).body.len() == 0,
{
    reveal(is_kernel_unit);
    let k = contract_of(d, q, u);
    let j = choose|j: int| 0 <= j < k.events.len() && event_uploads(d, q, #[trigger] k.events[j]);
    assert(event_uploads(d, q, k.events[j]));
    reveal(event_uploads);
    assert(k.events[j].launches[0].peer is Some);
    lemma_peers_there(d, q as int, u);
}

/// `events_touch_own_devices` for one unit: only a copy names a peer.
proof fn lemma_peers_there(d: Deployment, q: int, u: int)
    requires
        events_touch_own_devices(d) && 0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len(),
    ensures
        peers_copy_only(contract_of(d, q as nat, u)),
{
    let k = contract_of(d, q as nat, u);
    assert(cites_its_events(k));
}

/// In a run whose given results are finite, each kernel's unit that reads numbers stores numbers.
proof fn lemma_kernels_keep<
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
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
    w: Served,
    q: int,
    u: int,
)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && last_record_placed(
            s.session().lists.0,
        ),
        w.d == w0.d && units_trace_setup(
            job_of(s.session(), w0, given),
            w.r,
            sources_mem(s.session().sides.ran()),
        ) && results_finite(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        0 <= q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len()
            && !unit_host_built(w.d, w.r.invocations[q].plan, u) && contract_of(
            w.d,
            w.r.invocations[q].plan,
            u,
        ).body.len() > 0,
        events_int_pre(w.d, w.r.invocations[q]),
    ensures
        numbers_stay(
            w0.sem,
            contract_of(w.d, w.r.invocations[q].plan, u),
            w.r.invocations[q].units[u],
        ),
{
    let (h, pe) = (s.session(), s.path.startup().served().pe());
    let (c, mem0) = (job_of(h, w0, given), sources_mem(h.sides.ran()));
    let e = EventRef { step: q as nat, unit: u as nat, local: 0 };
    lemma_whole_runs::<P, L, R, F, B, K, W>(s, ck, w0, given);
    assert(over(c, w.r, mem0)) by {
        reveal(units_trace_setup);
    }
    lemma_unit_there(c, w.r, mem0, q as nat, u as nat);
    if !is_kernel_unit(w.d, w.r.invocations[q].plan, u) {
        lemma_upload_no_body(w.d, w.r.invocations[q].plan, u);
    }
    assert(in_range(c.r.invocations, e));
    lemma_kernel_units_ran(h, pe, c, e);
    let (k, ue) = (contract_of(w.d, w.r.invocations[q].plan, u), w.r.invocations[q].units[u]);
    assert(all_int_pre(k, ue)) by {
        assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
            #[trigger] k.events[j].int_pre,
            ue.events[j].m0,
            ue.args,
        ) by {
            assert(ue.events[j] == w.r.invocations[q].units[u].events[j]);
        }
    }
    assert forall|i: int|
        !#[trigger] output_nonfinite(
            w0.sem.codecs,
            contract_of(w.d, w.r.invocations[q].plan, u),
            w.r.invocations[q].units[u],
            i,
        ) by {
        lemma_no_stored_fault(c, w.r, mem0, e, i);
    }
    reveal(numbers_stay);
}

/// **Statement 2.** For each state of a session whose last hand-over did not fail: if somebody
/// gives results that are right where their units start (`results_right`) and finite
/// (`results_finite`), and the run of them had what each host read brought back
/// (`host_reads_match_run`) and left what went back from each kept slot (`kept_slots_match_run`),
/// some run of the session has all ten rows and nothing tainted up to the last collected record. No
/// row holds of it for want of its condition, and its graphs are the ones that the GPUs captured.
pub(super) proof fn theorem_values_covered<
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
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
    k: nat,
) -> (w: Served)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && w0.r.captured == captures_of(
            &s.session().sides,
        ),
        last_record_placed(s.session().lists.0) && k + 1 == s.reads.collected(),
        results_right(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        results_finite(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        host_reads_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        kept_slots_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
    ensures
        s.is_run(w) && w.r.captured == captures_of(&s.session().sides),
        ran_physical(s.session(), w.d, w.r) && device_ok(w.sem, w.d, w.r),
        engine_duties(w.d, w.r) && contracts_apart(w.d, past_run(w.d, w.r))
            && entry_facts_hold_below(w.d, past_run(w.d, w.r), w.r.trace.ops.len() as int)
            && host_conditions(w.d, w.r, s.session().sides.ran()),
        run_taint(w.sem, w.d, cut(w.r, k)) == ISet::<ValueId>::empty(),
{
    let (c, mem0) = (job_of(s.session(), w0, given), sources_mem(s.session().sides.ran()));
    let w = lemma_trust_assumptions_setup::<P, L, R, F, B, K, W>(s, ck, w0, given);
    lemma_duties_here::<P, L, R, F, B, K, W>(s, ck, w);
    lemma_physical_here::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_finished_invocations(w.d, w.r, k);
    lemma_kernels(c, w.r, mem0);
    assert forall|q: int, u: int|
        0 <= q <= k && q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len()
            && !unit_engine_built(w.d, w.r, q, u) && unit_finished(w.r, q, u) implies meets(
        contract_of(w.d, w.r.invocations[q].plan, u),
        w.sem,
        #[trigger] w.r.invocations[q].units[u],
    ) by {
        reveal(units_met);
    }
    assert forall|q: int, u: int|
        0 <= q <= k && q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len()
            && !unit_host_built(w.d, w.r.invocations[q].plan, u) && contract_of(
            w.d,
            w.r.invocations[q].plan,
            u,
        ).body.len() > 0 implies numbers_stay(
        w.sem,
        contract_of(w.d, w.r.invocations[q].plan, u),
        #[trigger] w.r.invocations[q].units[u],
    ) by {
        assert(events_int_pre(w.d, w.r.invocations[q])) by {
            assert(invocation_physical(w.d, w.r.invocations[q]));
            reveal(invocation_physical);
        }
        lemma_kernels_keep::<P, L, R, F, B, K, W>(s, ck, w0, given, w, q, u);
    }
    lemma_session_untainted::<P, L, R, F, B, K, W>(s, ck, w, k);
    w
}

// ---------------------------------------------------------------- What the owner of a session
// offers
/// **`w` is a run of the session in which the claim about values covers every word**: all ten rows
/// hold of it, and nothing of it is tainted up to the last record that the session has collected.
// verus-lint: allow(no-new-open-spec): the conclusion of the theorem that the owner offers.
pub open spec fn values_covered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served) -> bool {
    trust_assumptions_met(s, w) && run_taint(w.sem, w.d, cut(w.r, last_collected(s))) == ISet::<
        ValueId,
    >::empty()
}

/// **What covers a session's words is a run that its trace can be**, and the claim's assumptions
/// hold of it: the rows about the devices and the host, and the one about kernels. So of this run
/// the release claim of that trace says all that it says under them, and up to the last record that
/// the claim says was read (`read_run`) no value of it faulted or missed.
pub proof fn lemma_covered_is_traced<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && values_covered(s, w),
    ensures
        run_of(s.trace(pins), w),
        execution_assumptions(s.trace(pins), w.r) && device_ok(
            s.trace(pins).opened.sem,
            s.trace(pins).opened.d,
            w.r,
        ),
        run_taint(s.trace(pins).opened.sem, s.trace(pins).opened.d, read_run(s.trace(pins), w).r)
            == ISet::<ValueId>::empty(),
{
    lemma_session_traced(s, pins, w);
    assert(s.trace(pins).upto == last_collected(s)) by {
        lemma_last_collected::<P, L, R, F, B, K, W>(s);
        s.lemma_trace_from(pins);
        reveal(trace_from);
    }
    assert(w.d == s.trace(pins).opened.d && w.sem == s.trace(pins).opened.sem) by {
        reveal(run_of);
    }
    reveal(ran_physical);
}

/// **Then every word that a client was given has its value in the graph**: one valuation explains
/// the run up to the last record that was read, with no value left out as faulted or missed, and
/// what each client was told is words of outputs that are right in it. It takes the claim from
/// whoever has it (`CheckedExecution::serves`), and reads nothing of the session but its trace.
pub proof fn lemma_covered_words<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served) -> (env: Env)
    requires
        s.holds() && values_covered(s, w) && release_claim(s.trace(pins)),
    ensures
        ({
            let t = s.trace(pins);
            &&& explains(
                evaluation_context_of(t.opened.sem, t.opened.d, seen_read(t, w).r),
                ISet::<ValueId>::empty(),
                env,
            )
            &&& forall|q: ReqId| #[trigger]
                t.client_outputs.contains_key(q) ==> {
                    let k = t.asked[q].rule.0 as int;
                    t.opened.rules.contains_key(k) && client_output_valued(
                        rule_run(t, w, k),
                        t.opened.rules[k],
                        env,
                        runs_after(t, q),
                        q,
                        t.client_outputs[q],
                    )
                }
        }),
{
    lemma_covered_is_traced(s, pins, w);
    let t = s.trace(pins);
    lemma_seen_taint(t.opened.sem, t.opened.d, read_run(t, w).r, word_place(t.opened));
    lemma_release_client_output_values_ok(s.trace(pins), w)
}

/// Conditions (a) and (d), over `w0`'s logs and records: the given results are right where their
/// units start, and finite.
pub closed spec fn given_good<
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
    results_right(c, mem0) && results_finite(c, mem0)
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
    /// **`theorem_values_covered`, of the session that a caller has.** There is a run to start from
    /// (its logs and records are the session's), and from each one: where the last hand-over did
    /// not fail, the given results are good and the answers are told, some run of the session has
    /// nothing tainted. No runtime effect.
    pub fn untainted_run_exists(&self)
        ensures
            exists|w0: Served| #[trigger]
                self.execution_state().is_run(w0) && w0.r.captured == captures_of(
                    &self.execution_state().session().sides,
                ),
            forall|w0: Served, given: GivenResults|
                #![trigger self.execution_state().is_run(w0), given_good(self.execution_state(), w0, given)]
                self.execution_state().is_run(w0) && w0.r.captured == captures_of(
                    &self.execution_state().session().sides,
                ) && last_record_placed(self.execution_state().session().lists.0) && given_good(
                    self.execution_state(),
                    w0,
                    given,
                ) && host_answers_match_run(self.execution_state(), w0, given) ==> exists|w: Served|
                 #[trigger]
                    values_covered(self.execution_state(), w),
    {
        let state = self.state_ref();
        startup_known(state);
        proof {
            let (s, ck) = (*state, checkpoint_of(*state));
            let w1 = lemma_plain_run::<P, L, R, F, B, K, W>(s);
            assert forall|w0: Served, given: GivenResults|
                #![trigger s.is_run(w0), given_good(s, w0, given)]
                s.is_run(w0) && w0.r.captured == captures_of(&s.session().sides)
                    && last_record_placed(s.session().lists.0) && given_good(s, w0, given)
                    && host_answers_match_run(s, w0, given) implies exists|w: Served| #[trigger]
                values_covered(s, w) by {
                lemma_last_collected::<P, L, R, F, B, K, W>(s);
                let w = theorem_values_covered::<P, L, R, F, B, K, W>(
                    s,
                    ck,
                    w0,
                    given,
                    last_collected(s),
                );
                assert(values_covered(s, w));
            }
        }
    }
}

} // verus!
