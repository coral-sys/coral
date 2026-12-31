//! **What a call with a false integer fact takes from the device row about bytes, and what it
//! leaves**, of collectives. A small run that keeps every rule of ours, in which GPU 1 runs a
//! kernel whose one integer fact is false (`never`), so that call may write anywhere.
//!
//! *Two collectives and the kernel between them* (`home_run`). `device_safe` says where a
//! collective loaded and stored (`collective_on_participants`), up to the first call with a false
//! fact. The second collective strayed to a third device and the row is true; without the guard it
//! would be false. When the first one strays, before the false call, the row is false.
//!
//! The first three parts, the false kernel and the plain plans and logs, serve
//! `upload_assumption_controls` too.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_cards_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::lemma_part_logged;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_joints_meet;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The false call
/// GPU 1's kernel of `cut_deployment`, which names no buffer, with an entry fact that is false
/// (`never`).
pub(crate) open spec fn false_kernel() -> KernelContract {
    let k = cut_contract(1);
    KernelContract { events: seq![AtomicEvent { int_pre: seq![never()], ..k.events[0] }], ..k }
}

/// Event `e` names no byte: it has no view, no end fact, and no entry fact but the false one.
pub(crate) open spec fn bare_event(e: AtomicEvent) -> bool {
    e.reads.len() == 0 && e.writes.len() == 0 && e.int_post.len() == 0 && forall|f: int|
        0 <= f < e.int_pre.len() ==> #[trigger] e.int_pre[f] == never()
}

/// The false fact reads no word.
proof fn lemma_never_reads(m: Mem, args: Args)
    ensures
        footprint(m, args, never()) == ISet::<Addr>::empty(),
{
    let f = never();
    assert forall|pt: Point| #[trigger]
        affine_reads(args, pt, f->AllHold_conclusion) == ISet::<Addr>::empty() by {
        assert(affine_reads(args, pt, ex_const(-1)) =~= ISet::<Addr>::empty());
    }
    assert forall|pt: Point| #[trigger]
        guards_reads(args, pt, f->AllHold_guards) == ISet::<Addr>::empty() by {
        assert(guards_reads(args, pt, Seq::empty()) =~= ISet::<Addr>::empty());
    }
    assert(footprint(m, args, f) =~= ISet::<Addr>::empty());
}

/// So such an event names no byte at all.
pub(crate) proof fn lemma_bare_event(m: Mem, args: Args, e: AtomicEvent)
    requires
        bare_event(e),
    ensures
        views_footprint(m, args, e.reads) == ISet::<Addr>::empty(),
        views_write_bytes(m, args, e.writes) == ISet::<Addr>::empty(),
        views_index_words(args, e.writes) == ISet::<Addr>::empty(),
        asserts_footprint(m, args, e.int_pre) == ISet::<Addr>::empty(),
        asserts_footprint(m, args, e.int_post) == ISet::<Addr>::empty(),
        pre_tables(m, args, e) == ISet::<Addr>::empty(),
        views_defined(m, args, e.reads) && views_defined(m, args, e.writes),
{
    lemma_no_views(m, args, e.reads);
    lemma_no_views(m, args, e.writes);
    lemma_never_reads(m, args);
    assert(views_index_words(args, e.reads) =~= ISet::<Addr>::empty());
    assert(views_index_words(args, e.writes) =~= ISet::<Addr>::empty());
    assert(asserts_footprint(m, args, e.int_pre) =~= ISet::<Addr>::empty());
    assert(asserts_footprint(m, args, e.int_post) =~= ISet::<Addr>::empty());
    assert(pre_tables(m, args, e) =~= ISet::<Addr>::empty());
}

/// A false fact has the plan's entry as its source, and no event writes a word it reads: it reads
/// none.
proof fn lemma_doubted_source(d: Deployment, args: Args, u: int, f: int)
    requires
        no_values(d),
        plan_event(d, 0, u, 0),
        0 <= f < contract_of(d, 0, u).events[0].int_pre.len(),
    ensures
        int_fact_sourced(d, 0, args, u, 0, f),
{
    let c = contract_of(d, 0, u).events[0].int_pre[f];
    assert(c == never());
    let s = IntFactSource::Entry(0);
    assert(int_fact_source_valid(d, 0, u, 0, c, s));
    assert forall|m: Mem| #[trigger] footprint(m, args, c) == ISet::<Addr>::empty() by {
        lemma_never_reads(m, args);
    }
    assert(no_writer_between(d, 0, args, u, 0, c, s));
}

/// Where the entry facts of a record hold, no event of it asks a false one.
proof fn lemma_doubted_record(d: Deployment, st: PlanInvocation)
    requires
        no_values(d),
        st.plan == 0,
        st.units.len() == d.plans[0].units.len(),
        forall|u: int|
            0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                d,
                0,
                u,
            ).events.len(),
        int_entry_holds(d, st),
    ensures
        events_int_pre(d, st) && int_exit_holds(d, st),
{
    lemma_never(invocation_entry(st), st.args);
    assert forall|u: int| 0 <= u < d.plans[0].units.len() implies (#[trigger] contract_of(
        d,
        0,
        u,
    )).events[0].int_pre.len() == 0 by {
        let e = contract_of(d, 0, u).events[0];
        if e.int_pre.len() > 0 {
            assert(e.int_pre[0] == never());
            assert(int_fact_holds(invocation_entry(st), st.args, d.plans[0].entry[0]));
        }
    }
}

/// So the integer facts of such a plan have their sources.
pub(crate) proof fn lemma_doubted_reaching(d: Deployment)
    requires
        no_values(d),
    ensures
        int_facts_sourced(d),
        reaching_defs_int_ok(d),
{
    assert(int_facts_sourced(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, f: int|
            q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f
                < contract_of(d, q, u).events[j].int_pre.len() implies #[trigger] int_fact_sourced(
            d,
            q,
            args,
            u,
            j,
            f,
        ) by {
            assert(q == 0 && contract_of(d, 0, u).events.len() == 1);
            lemma_doubted_source(d, args, u, f);
        }
    }
    assert(reaching_defs_int_ok(d)) by {
        assert forall|st: PlanInvocation| #[trigger]
            invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(
                d,
                st,
            ) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
            lemma_doubted_record(d, st);
        }
    }
}

// ---------------------------------------------------------------- Plans over the two buffers of
// `cut_frame`
/// One plan over the frame of `cut_deployment`, whose units have one event each.
pub(crate) open spec fn over_frame(d: Deployment) -> bool {
    &&& d.plans.len() == 1 && d.plans[0].frame == cut_frame()
    &&& forall|u: int|
        0 <= u < d.plans[0].units.len() ==> (#[trigger] contract_of(d, 0, u)).events.len() == 1
}

/// Its arguments and its bytes are those of `cut_deployment`.
pub(crate) proof fn lemma_same_frame(d: Deployment, args: Args)
    requires
        over_frame(d),
    ensures
        args_ok(d, 0, args) <==> args_ok(cut_deployment(), 0, args),
        frame_bytes(d, 0, args) == frame_bytes(cut_deployment(), 0, args),
{
    let c = cut_deployment();
    assert(c.plans.len() == 1 && c.plans[0].frame == cut_frame());
    assert(frame_bytes(d, 0, args) =~= frame_bytes(c, 0, args));
}

/// The arguments of `cut_deployment` fit, shown with the record of `home_run`, which has its three
/// units of one event.
pub(crate) proof fn lemma_cut_fit()
    ensures
        args_ok(cut_deployment(), 0, cut_args()),
{
    lemma_home_run(Seq::empty());
    lemma_cut_record_args(home_run(Seq::empty()).invocations[0]);
}

/// A byte of buffer `b` is on the buffer's own GPU, and there are two buffers.
proof fn lemma_buffer_home(b: BufferId, x: Addr)
    requires
        buffer_bytes(cut_args(), cut_frame(), b).contains(x),
    ensures
        b.0 < 2 && x.device == dev(b.0 + 1),
{
    if b.0 < 2 {
        assert(b == BufferId(b.0));
        lemma_four_bytes(cut_args(), cut_frame(), b.0);
    } else {
        assert(!cut_args().base.contains_key(b));
    }
}

/// So two buffers share no byte, whatever a unit writes.
proof fn lemma_frame_writes(d: Deployment)
    requires
        over_frame(d),
    ensures
        writes_apart(d, 0, cut_args()),
{
    let (args, f) = (cut_args(), cut_frame());
    assert forall|b1: BufferId, b2: BufferId| b1 != b2 implies (#[trigger] buffer_bytes(
        args,
        f,
        b1,
    )).disjoint(#[trigger] buffer_bytes(args, f, b2)) by {
        assert forall|x: Addr|
            buffer_bytes(args, f, b1).contains(x) && buffer_bytes(args, f, b2).contains(
                x,
            ) implies false by {
            lemma_buffer_home(b1, x);
            lemma_buffer_home(b2, x);
        }
    }
    reveal(writes_apart);
}

/// And a record of such a plan fits.
pub(crate) proof fn lemma_frame_args(d: Deployment, r: Run)
    requires
        over_frame(d),
        r.invocations.len() == 1 && r.invocations[0].plan == 0 && r.invocations[0].args
            == cut_args() && r.given == cut_given(),
        r.invocations[0].units.len() == d.plans[0].units.len(),
        forall|u: int|
            0 <= u < r.invocations[0].units.len() ==> (
            #[trigger] r.invocations[0].units[u]).events.len() == 1,
    ensures
        invocations_args_ok(d, r),
{
    hide(args_ok);
    lemma_cut_fit();
    lemma_same_frame(d, cut_args());
    lemma_frame_writes(d);
    assert forall|u: int| 0 <= u < r.invocations[0].units.len() implies (
    #[trigger] r.invocations[0].units[u]).events.len() == contract_of(d, 0, u).events.len() by {}
    lemma_frame_addresses(d, r);
    lemma_frame_given(d, r);
}

/// Unit `u`'s event at these arguments: in the frame, every address defined, no table read, and
/// unit 1 names no byte.
pub(crate) open spec fn unit_fits(d: Deployment, args: Args, m: Mem, u: int) -> bool {
    let (e, frame) = (contract_of(d, 0, u).events[0], frame_bytes(d, 0, args));
    &&& views_footprint(m, args, e.reads).subset_of(frame) && views_write_bytes(
        m,
        args,
        e.writes,
    ).subset_of(frame)
    &&& views_defined(m, args, e.reads) && views_defined(m, args, e.writes)
    &&& pre_tables(m, args, e) == ISet::<Addr>::empty() && asserts_footprint(m, args, e.int_post)
        == ISet::<Addr>::empty()
    &&& u == 1 ==> views_footprint(m, args, e.reads) == ISet::<Addr>::empty() && views_write_bytes(
        m,
        args,
        e.writes,
    ) == ISet::<Addr>::empty()
}

/// Where every unit fits and every unordered pair has unit 1 in it, nothing conflicts.
pub(crate) proof fn lemma_kernel_conflicts(d: Deployment)
    requires
        over_frame(d),
        forall|args: Args, m: Mem, u: int|
            0 <= u < d.plans[0].units.len() && args_ok(d, 0, args) ==> #[trigger] unit_fits(
                d,
                args,
                m,
                u,
            ),
        forall|u: int, j: int, u2: int, j2: int| #[trigger]
            plan_unordered(d, 0, u, j, u2, j2) ==> u == 1 || u2 == 1,
    ensures
        plan_accesses_safe(d),
{
    reveal(plan_accesses_safe);
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
            q == 0 && 0 <= u < d.plans[0].units.len() && j == 0 && args_ok(
                d,
                q,
                args,
            ) implies #[trigger] event_within_buffers(d, q, u, j, args, m) by {
            assert(unit_fits(d, args, m, u));
        }
    }
    assert(unordered_spare_index_words(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
            args_ok(d, q, args) && plan_unordered(
                d,
                q,
                u,
                j,
                u2,
                j2,
            ) implies #[trigger] spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2) by {
            assert(q == 0 && j2 == 0);
            assert(unit_fits(d, args, m2, u2));
        }
    }
    assert(unordered_writes_disjoint(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
            args_ok(d, q, args) && plan_unordered(
                d,
                q,
                u,
                j,
                u2,
                j2,
            ) implies #[trigger] writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2) by {
            assert(q == 0 && j == 0 && j2 == 0);
            assert(unit_fits(d, args, m1, u) && unit_fits(d, args, m2, u2));
        }
    }
}

/// The one event of contract `k` is launched right on the devices `ds`.
pub(crate) open spec fn launched_right(ds: Seq<DeviceInfo>, k: KernelContract) -> bool {
    k.events[0].launches.len() > 0 && event_on_devices(cut_frame(), k.events[0])
        && event_launches_ok(ds, cut_frame(), k.events[0])
}

/// Where every unit is, and no contract takes or gives a value, the launches of the plan are.
pub(crate) proof fn lemma_launches(d: Deployment)
    requires
        over_frame(d),
        no_values(d),
        forall|u: int|
            0 <= u < d.plans[0].units.len() ==> {
                let k = #[trigger] contract_of(d, 0, u);
                launched_right(d.devices, k) && k.body.len() == 0 && k.items == ex_const(1)
            },
    ensures
        events_touch_own_devices(d),
{
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {}
}

// ---------------------------------------------------------------- Logs of plain hand-overs
/// Every entry is one call handed to a GPU, which waits for nothing by itself and held no token;
/// numbers and occurrences grow.
pub(crate) open spec fn plain_logs(d: Deployment, r: Run) -> bool {
    &&& forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> {
            &&& !is_host(d.devices, x) && (#[trigger] r.logs[x][n]) is Op
            &&& entry_waits(r.logs[x][n]) == ISet::<Wait>::empty() && entry_known(r.logs[x][n])
                == ISet::<Know>::empty()
        }
    &&& forall|x: DeviceId, n: int, n2: int|
        r.logs.contains_key(x) && 0 <= n < n2 < r.logs[x].len() ==> entry_num(
            #[trigger] r.logs[x][n],
        ) < entry_num(#[trigger] r.logs[x][n2])
    &&& forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        n < n2 && #[trigger] logged(r.logs, x, n, e) && #[trigger] logged(r.logs, x, n2, e2)
            ==> ref_lt(e, e2)
}

/// Entry `s` of GPU `x` is one call of an event of the run that `x` takes part in, with what that
/// part expects.
#[verifier::opaque]
pub(crate) open spec fn entry_right(d: Deployment, r: Run, x: DeviceId, s: Submission) -> bool {
    match s {
        Submission::Op { at, sent, staged, .. } => {
            &&& is_event(d, r, at) && d.contracts.contains_key(
                plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
            )
            &&& parts(d, r, at).contains(x) && calls_match_launches(d, r, at, x, sent)
            &&& staged is Some ==> is_upload(d, r, at)
        },
        _ => false,
    }
}

/// Where every entry is, the rule about launches holds.
pub(crate) proof fn lemma_entries_right(d: Deployment, r: Run)
    requires
        forall|x: DeviceId, n: int|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> entry_right(
                d,
                r,
                x,
                #[trigger] r.logs[x][n],
            ),
    ensures
        submitted_launches_ok(d, r),
{
    reveal(entry_right);
}

/// Such logs keep the rules about entries, tokens, waits and replays.
pub(crate) proof fn lemma_plain_entries(d: Deployment, r: Run)
    requires
        plain_logs(d, r),
    ensures
        submissions_at_most_once(r),
        logs_ordered(r),
        tokens_ok(r),
        waits_named(d, r),
        waits_backed_by_tokens(d, r),
        replays_match(d, r),
{
    assert forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k) by {}
    reveal(submissions_at_most_once);
    reveal(logs_ordered);
    reveal(tokens_ok);
    reveal(waits_named);
    reveal(waits_backed_by_tokens);
    reveal(replays_match);
    reveal(replay_ok);
}

/// Their only waits are those of a stream.
proof fn lemma_plain_waits(d: Deployment, r: Run, a: Part, b: Part)
    requires
        plain_logs(d, r),
    ensures
        waits_for(r.logs, a, b) <==> stream_wait(r.logs, a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
}

/// A later entry of one stream waits for an earlier one: a wait, a fence and a path, which is the
/// device's own order of calls.
pub(crate) proof fn lemma_plain_line(
    d: Deployment,
    r: Run,
    x: DeviceId,
    n: int,
    n2: int,
    e: EventRef,
    e2: EventRef,
)
    requires
        plain_logs(d, r),
        n < n2,
        logged(r.logs, x, n, e),
        logged(r.logs, x, n2, e2),
        entry_stream(r.logs[x][n]) == entry_stream(r.logs[x][n2]),
    ensures
        part_path(r.logs, (e, x), (e2, x)) && call_path(r.logs, (e, x), (e2, x)),
        run_fences(r).contains((e, e2)),
{
    lemma_plain_waits(d, r, (e, x), (e2, x));
    let (a, b) = ((e, x), (e2, x));
    assert(stream_wait(r.logs, a, b)) by {
        reveal(stream_wait);
        assert(logged(r.logs, a.1, n, a.0) && logged(r.logs, b.1, n2, b.0));
        assert(entry_stream(r.logs[a.1][n]) == entry_stream(r.logs[a.1][n2]));
    }
    lemma_one_step(r.logs, (e, x), (e2, x));
    lemma_stream_calls(r.logs, a, b);
    reveal(run_fences);
    reveal(submitted_waits);
    let f = (e, e2);
    assert(waits_for(r.logs, (f.0, x), (f.1, x)));
}

/// Every fence is a later entry after an earlier one of its stream, so it points forward.
pub(crate) proof fn lemma_plain_fences(d: Deployment, r: Run)
    requires
        plain_logs(d, r),
    ensures
        fences_forward(r),
        forall|e: EventRef, e2: EventRef| #[trigger]
            run_fences(r).contains((e, e2)) ==> exists|x: DeviceId| #[trigger]
                stream_wait(r.logs, (e, x), (e2, x)),
{
    reveal(run_fences);
    reveal(submitted_waits);
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) && exists|x: DeviceId| #[trigger]
        stream_wait(r.logs, (e, x), (e2, x)) by {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e, x), (e2, y));
        lemma_plain_waits(d, r, (e, x), (e2, y));
        assert(x == y && ref_lt(e, e2)) by {
            reveal(stream_wait);
        }
    }
}

/// The trace holds events of record 0 of the one plan, op `i` its unit `i`; every op runs on GPUs
/// and every logged part is in the trace.
pub(crate) open spec fn one_record(d: Deployment, r: Run) -> bool {
    &&& d.plans.len() == 1 && r.invocations.len() == 1 && r.invocations[0].plan == 0
    &&& r.trace.ops.len() == d.plans[0].units.len() && r.invocations[0].units.len()
        == d.plans[0].units.len()
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() ==> {
            let o = #[trigger] r.trace.ops[i];
            &&& o.step == 0 && o.plan == 0 && o.unit == i && o.local == 0 && op_ref(o) == at(
                0,
                i as nat,
            ) && op_in_plan(d, o)
            &&& contract_of(d, 0, i).events.len() == 1 && r.invocations[0].units[i].events.len()
                == 1
        }
    &&& forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            ==> !is_host(d.devices, x)
    &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) ==> e == at(0, e.unit) && e.unit < r.trace.ops.len()
}

/// Such a trace names its events, leaves no part early, and holds no host work.
pub(crate) proof fn lemma_one_record(d: Deployment, r: Run)
    requires
        plain_logs(d, r),
        one_record(d, r),
    ensures
        ops_name_events(r),
        early_parts_apart(d, r),
        host_order_ok(d, r),
        host_waits_ran(d, r),
        host_parts_logged(d, r),
{
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
    }
    assert(early_parts_apart(d, r)) by {
        assert forall|e: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e, x)) implies op_present(r, e) by {
            reveal(part_logged);
            reveal(op_present);
            let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
            assert(op_ref(r.trace.ops[e.unit as int]) == e);
        }
        reveal(early_parts_apart);
    }
    assert forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k) by {}
    reveal(knew_done);
    reveal(host_order_ok);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
}

/// One edge between its ops runs forward in the trace.
proof fn lemma_edge_forward(d: Deployment, r: Run, i: int, i2: int)
    requires
        one_record(d, r),
        plans_forward(d),
        fences_forward(r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        i < i2,
{
    let (a, b) = (r.trace.ops[i], r.trace.ops[i2]);
    assert(op_in_plan(d, b));
    let c = plan_unit(d, 0, i2).contract;
    if d.contracts[c].events[0].preds.contains(EventId(0)) {
        let p = choose|p: int|
            0 <= p < d.contracts[c].events[0].preds.len() && d.contracts[c].events[0].preds[p]
                == EventId(0);
        assert(d.contracts[c].events[0].preds[p].0 < 0);
    }
}

/// So does every path.
proof fn lemma_path_forward(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        one_record(d, r),
        plans_forward(d),
        fences_forward(r),
        forall|j: int| 0 <= j < path.len() ==> 0 <= #[trigger] path[j] < r.trace.ops.len(),
        forall|j: int|
            #![trigger path[j]]
            0 <= j < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[j]],
                r.trace.ops[path[j + 1]],
            ),
        1 <= k < path.len(),
    ensures
        path[0] < path[k],
    decreases k,
{
    let (a, b) = (path[k - 1], path[k]);
    lemma_edge_forward(d, r, a, b);
    if k > 1 {
        lemma_path_forward(d, r, path, k - 1);
    }
}

/// An op that is before another one stands before it in the trace.
pub(crate) proof fn lemma_forward(d: Deployment, r: Run, i: int, i2: int)
    requires
        one_record(d, r),
        plans_forward(d),
        fences_forward(r),
        hb(d, run_fences(r), r.trace, i, i2),
    ensures
        0 <= i < i2 < r.trace.ops.len(),
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_path_forward(d, r, path, path.len() - 1);
    assert(path[path.len() - 1] == i2);
}

/// A fence between two ops of the trace puts one before the other.
pub(crate) proof fn lemma_fence_before(d: Deployment, r: Run, i: int, i2: int)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        run_fences(r).contains((op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let path = seq![i, i2];
    assert(path.len() == 2 && path[0] == i && path[1] == i2 && path.last() == i2);
    assert(hb_edge(d, run_fences(r), r.trace.ops[path[0]], r.trace.ops[path[1]]));
}

/// Where two parts need an order only on one GPU, and the calls of two ordered ops there are on one
/// stream, every order has its waits.
pub(crate) proof fn lemma_plain_order(d: Deployment, r: Run)
    requires
        plain_logs(d, r),
        one_record(d, r),
        plans_forward(d),
        forall|i: int, i2: int, x: DeviceId, y: DeviceId|
            0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && parts(
                d,
                r,
                op_ref(r.trace.ops[i]),
            ).contains(x) && parts(d, r, op_ref(r.trace.ops[i2])).contains(y)
                && #[trigger] order_meet(
                d,
                r,
                (op_ref(r.trace.ops[i]), x),
                (op_ref(r.trace.ops[i2]), y),
            ) ==> x == y,
        forall|i: int, i2: int, x: DeviceId, n: int, n2: int|
            hb(d, run_fences(r), r.trace, i, i2) && #[trigger] logged(
                r.logs,
                x,
                n,
                op_ref(r.trace.ops[i]),
            ) && #[trigger] logged(r.logs, x, n2, op_ref(r.trace.ops[i2])) ==> entry_stream(
                r.logs[x][n],
            ) == entry_stream(r.logs[x][n2]),
    ensures
        ordered_parts_have_waits(d, r),
{
    lemma_plain_fences(d, r);
    assert(run_fences(r) == submitted_waits(r.logs)) by {
        reveal(run_fences);
    }
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
            d,
            submitted_waits(r.logs),
            r.trace,
            i,
            i2,
        ) && parts(d, r, op_ref(r.trace.ops[i])).contains(x) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(y) && part_logged(r.logs, (op_ref(r.trace.ops[i]), x)) && part_logged(
            r.logs,
            (op_ref(r.trace.ops[i2]), y),
        ) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) implies part_path(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)) by {
        reveal(part_logged);
        let (e, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        assert(x == y);
        lemma_forward(d, r, i, i2);
        let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
        let n2 = choose|n2: int| #[trigger] logged(r.logs, x, n2, e2);
        assert(n < n2) by {
            if n == n2 {
                assert(r.logs[x][n] is Op);
                reveal(entry_has);
            }
        }
        lemma_plain_line(d, r, x, n, n2, e, e2);
    }
    reveal(ordered_parts_have_waits);
}

// ---------------------------------------------------------------- Two collectives and a false call
// between them
/// Unit `u`: that of `cut_deployment`, but GPU 1's kernel asks the false fact.
spec fn home_contract(u: nat) -> KernelContract {
    if u == 1 {
        false_kernel()
    } else {
        cut_contract(u)
    }
}

/// The plan of `cut_deployment` with that kernel, and the false fact among the plan's entry facts.
#[verifier::opaque]
spec fn home_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 < 3, |c: ContractId| home_contract(c.0)),
        plans: seq![ExecutionPlan { entry: seq![never()], ..cut_deployment().plans[0] }],
        ..cut_deployment()
    }
}

/// GPU `g`'s entry for unit `u`, numbered `3 + u`, on its one stream.
spec fn home_entry(u: nat, g: nat) -> Submission {
    Submission::Op {
        at: at(0, u),
        num: 3 + u,
        stream: 0,
        sent: seq![cut_call(u, g)],
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// The run: everything was handed over, each call finished before the next one of GPU 1's stream
/// started, and unit `u` did `es[u]`.
#[verifier::opaque]
spec fn home_run(es: Seq<EventExecution>) -> Run {
    Run {
        invocations: seq![
            PlanInvocation {
                args: cut_args(),
                units: Seq::new(
                    3,
                    |u: int|
                        UnitEvent {
                            args: cut_args(),
                            events: seq![es[u]],
                            body_values: IMap::empty(),
                        },
                ),
                ..copy_invocation()
            },
        ],
        trace: DeviceTrace { mem0: es[0].m0, ops: Seq::new(3, |u: int| ran(u as nat, es[u])) },
        given: cut_given(),
        ..run_of(
            two_logs(
                seq![home_entry(0, 1), home_entry(1, 1), home_entry(2, 1)],
                seq![home_entry(0, 2), home_entry(2, 2)],
            ),
        )
    }
}

/// What the plan is.
proof fn lemma_home_plan()
    ensures
        ({
            let d = home_deployment();
            &&& d.plans.len() == 1 && d.plans[0].units.len() == 3 && d.plans[0].frame == cut_frame()
                && d.plans[0].sync == only((0nat, 2nat))
            &&& d.devices == cut_deployment().devices && !is_host(d.devices, dev(1)) && !is_host(
                d.devices,
                dev(2),
            )
            &&& no_values(d) && over_frame(d)
            &&& forall|u: int|
                0 <= u < 3 ==> #[trigger] contract_of(d, 0, u) == home_contract(u as nat)
                    && d.contracts.contains_key(d.plans[0].units[u].contract)
            &&& forall|u: int|
                0 <= u < 3 ==> (#[trigger] d.plans[0].units[u]).contract == ContractId(u as nat)
            &&& forall|c: ContractId| #[trigger]
                d.contracts.contains_key(c) ==> c.0 < 3 && d.contracts[c] == home_contract(c.0)
        }),
{
    reveal(home_deployment);
    let d = home_deployment();
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert(d.plans[0].entry[0] == never());
}

/// What the run is.
proof fn lemma_home_run(es: Seq<EventExecution>)
    ensures
        ({
            let r = home_run(es);
            &&& r.invocations.len() == 1 && r.invocations[0].plan == 0 && r.invocations[0].args
                == cut_args() && r.invocations[0].units.len() == 3
            &&& forall|u: int|
                0 <= u < 3 ==> (#[trigger] r.invocations[0].units[u]).events == seq![es[u]]
            &&& r.trace.mem0 == es[0].m0 && r.trace.ops.len() == 3 && forall|u: int|
                0 <= u < 3 ==> #[trigger] r.trace.ops[u] == ran(u as nat, es[u])
            &&& r.given == cut_given()
            &&& forall|x: DeviceId| #[trigger]
                r.logs.contains_key(x) <==> x == dev(1) || x == dev(2)
            &&& r.logs[dev(1)] == seq![home_entry(0, 1), home_entry(1, 1), home_entry(2, 1)]
                && r.logs[dev(2)] == seq![home_entry(0, 2), home_entry(2, 2)]
        }),
{
    reveal(home_run);
}

/// Which events the run has, with which launches, and where each runs.
proof fn lemma_home_events(es: Seq<EventExecution>)
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(es));
            &&& forall|u: nat|
                u < 3 ==> is_event(d, r, #[trigger] at(0, u)) && event_of(d, r, at(0, u))
                    == home_contract(u).events[0] && event_of(d, r, at(0, u)).launches
                    == cut_launches(u)
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) ==> e == at(0, e.unit) && e.unit < 3
        }),
{
    lemma_home_plan();
    lemma_home_run(es);
    let (d, r) = (home_deployment(), home_run(es));
    assert forall|u: nat| u < 3 implies is_event(d, r, #[trigger] at(0, u)) && event_of(
        d,
        r,
        at(0, u),
    ) == home_contract(u).events[0] && event_of(d, r, at(0, u)).launches == cut_launches(u) by {
        assert(r.invocations[0].units[u as int].events.len() == 1);
        assert(contract_of(d, 0, u as int) == home_contract(u));
    }
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies e == at(0, e.unit) && e.unit
        < 3 by {
        assert(contract_of(d, 0, e.unit as int).events.len() == 1);
    }
}

/// A collective runs on GPUs 1 and 2, and the kernel on GPU 1.
proof fn lemma_cut_parts(d: Deployment, r: Run, u: nat, x: DeviceId)
    requires
        u < 3,
        event_of(d, r, at(0, u)).launches == cut_launches(u),
    ensures
        parts(d, r, at(0, u)).contains(x) <==> x == dev(1) || (u != 1 && x == dev(2)),
{
    let ls = event_of(d, r, at(0, u)).launches;
    assert(ls[0].device == dev(1) && (u != 1 ==> ls.len() == 2 && ls[1].device == dev(2)) && (u == 1
        ==> ls.len() == 1));
}

/// Neither is an upload: a collective has two launches, and the kernel names no peer.
pub(crate) proof fn lemma_cut_no_upload(d: Deployment, r: Run, u: nat)
    requires
        event_of(d, r, at(0, u)).launches == cut_launches(u),
    ensures
        !is_upload(d, r, at(0, u)),
{
    reveal(is_upload);
}

/// What its logs hold, and which parts its events have.
proof fn lemma_home_logs(es: Seq<EventExecution>)
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(es));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 3 && e == at(0, n as nat))
                    || (x == dev(2) && 0 <= n < 2 && e == at(0, 2 * n as nat))
            &&& forall|u: nat, x: DeviceId|
                u < 3 ==> (#[trigger] parts(d, r, at(0, u)).contains(x) <==> x == dev(1) || (u != 1
                    && x == dev(2)))
        }),
{
    lemma_home_events(es);
    let (d, r) = (home_deployment(), home_run(es));
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 3 && e == at(0, n as nat)) || (x
            == dev(2) && 0 <= n < 2 && e == at(0, 2 * n as nat)) by {
        lemma_home_run(es);
        reveal(entry_has);
    }
    assert forall|u: nat, x: DeviceId| u < 3 implies (#[trigger] parts(d, r, at(0, u)).contains(x)
        <==> x == dev(1) || (u != 1 && x == dev(2))) by {
        lemma_cut_parts(d, r, u, x);
    }
}

/// The logs are plain and the trace is one record, unit by unit.
proof fn lemma_home_plain(es: Seq<EventExecution>)
    ensures
        plain_logs(home_deployment(), home_run(es)),
        one_record(home_deployment(), home_run(es)),
{
    lemma_home_plan();
    lemma_home_run(es);
    lemma_home_logs(es);
    let (d, r) = (home_deployment(), home_run(es));
    assert forall|i: int| 0 <= i < 3 implies op_in_plan(d, #[trigger] r.trace.ops[i])
        && contract_of(d, 0, i).events.len() == 1 && op_ref(r.trace.ops[i]) == at(0, i as nat) by {
        assert(contract_of(d, 0, i) == home_contract(i as nat));
    }
}

/// Unit `u`'s call on GPU `g` is the expected one.
proof fn lemma_home_call(es: Seq<EventExecution>, u: nat, g: nat)
    requires
        u < 3 && (g == 1 || (g == 2 && u != 1)),
    ensures
        calls_match_launches(
            home_deployment(),
            home_run(es),
            at(0, u),
            dev(g),
            seq![cut_call(u, g)],
        ),
{
    lemma_home_run(es);
    lemma_home_events(es);
    let (d, r) = (home_deployment(), home_run(es));
    lemma_cut_launch(u, g);
    lemma_cut_words(u, g, es[u as int].m0);
    let l = if g == 2 {
        1int
    } else {
        0int
    };
    assert(event_of(d, r, at(0, u)).launches == cut_launches(u));
    assert(r.invocations[0].units[u as int].events[0] == es[u as int]);
    assert(sent_matches(d, r, at(0, u), l, cut_call(u, g))) by {
        reveal(sent_matches);
    }
    reveal(calls_match_launches);
}

/// So GPU `g`'s entry for unit `u` is right.
proof fn lemma_home_entry(es: Seq<EventExecution>, u: nat, g: nat)
    requires
        u < 3 && (g == 1 || (g == 2 && u != 1)),
    ensures
        entry_right(home_deployment(), home_run(es), dev(g), home_entry(u, g)),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_call(es, u, g);
    assert(is_event(d, r, at(0, u)) && parts(d, r, at(0, u)).contains(dev(g))) by {
        lemma_home_events(es);
        lemma_cut_parts(d, r, u, dev(g));
    }
    assert(d.contracts.contains_key(plan_unit(d, r.invocations[0].plan, u as int).contract)) by {
        lemma_home_plan();
        lemma_home_run(es);
        let k = contract_of(d, 0, u as int);
    }
    reveal(entry_right);
}

/// Every call is the expected one.
proof fn lemma_home_entries(es: Seq<EventExecution>)
    ensures
        submitted_launches_ok(home_deployment(), home_run(es)),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_entry(es, 0, 1);
    lemma_home_entry(es, 1, 1);
    lemma_home_entry(es, 2, 1);
    lemma_home_entry(es, 0, 2);
    lemma_home_entry(es, 2, 2);
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies entry_right(
        d,
        r,
        x,
        #[trigger] r.logs[x][n],
    ) by {
        lemma_home_run(es);
    }
    lemma_entries_right(d, r);
}

/// Nothing is staged, and nothing is an upload.
proof fn lemma_home_unstaged(es: Seq<EventExecution>)
    ensures
        uploads_staged(home_deployment(), home_run(es)),
        slots_kept(home_deployment(), home_run(es)),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_run(es);
    lemma_home_events(es);
    lemma_cut_no_upload(d, r, 0);
    lemma_cut_no_upload(d, r, 1);
    lemma_cut_no_upload(d, r, 2);
    reveal(uploads_staged);
    reveal(slots_kept);
}

/// All buffers are on GPUs, so no event writes a host byte.
proof fn lemma_no_host_writes(d: Deployment, r: Run, e: EventRef)
    requires
        over_frame(d) && !is_host(d.devices, dev(1)) && !is_host(d.devices, dev(2)),
        r.invocations[e.step as int].plan == 0 && r.invocations[e.step as int].args == cut_args(),
    ensures
        host_write_bytes(d, r, e) == ISet::<Addr>::empty(),
{
    reveal(host_write_bytes);
    assert forall|z: Addr, b: BufferId| #[trigger]
        buffer_bytes(cut_args(), cut_frame(), b).contains(z) implies !is_host(
        d.devices,
        z.device,
    ) by {
        lemma_buffer_home(b, z);
    }
    assert(host_write_bytes(d, r, e) =~= ISet::<Addr>::empty());
}

/// And no launch names a peer, so two parts that need an order are on one GPU.
proof fn lemma_home_meet(es: Seq<EventExecution>, u: nat, u2: nat, x: DeviceId, y: DeviceId)
    requires
        u < 3 && u2 < 3,
        order_meet(home_deployment(), home_run(es), (at(0, u), x), (at(0, u2), y)),
    ensures
        x == y,
{
    let (d, r) = (home_deployment(), home_run(es));
    assert(host_write_bytes(d, r, at(0, u)) == ISet::<Addr>::empty() && host_write_bytes(
        d,
        r,
        at(0, u2),
    ) == ISet::<Addr>::empty()) by {
        lemma_home_plan();
        lemma_home_run(es);
        lemma_no_host_writes(d, r, at(0, u));
        lemma_no_host_writes(d, r, at(0, u2));
    }
    assert forall|v: nat, z: DeviceId| v < 3 implies #[trigger] touches(d, r, at(0, v), z) =~= only(
        z,
    ) by {
        lemma_home_events(es);
        assert(event_of(d, r, at(0, v)).launches == cut_launches(v));
    }
    reveal(order_meet);
}

/// GPU 1's stream orders all three calls.
proof fn lemma_home_line(es: Seq<EventExecution>)
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(es));
            &&& fences_forward(r)
            &&& forall|i: int, i2: int|
                0 <= i < i2 < 3 ==> #[trigger] hb(d, run_fences(r), r.trace, i, i2)
            &&& run_fences(r).contains((at(0, 0), at(0, 2)))
            &&& forall|y: DeviceId|
                y == dev(1) || y == dev(2) ==> #[trigger] part_logged(r.logs, (at(0, 0), y))
                    && call_path(r.logs, (at(0, 0), y), (at(0, 2), y))
        }),
{
    lemma_home_run(es);
    lemma_home_logs(es);
    lemma_home_plain(es);
    let (d, r) = (home_deployment(), home_run(es));
    lemma_plain_fences(d, r);
    assert forall|i: int, i2: int| 0 <= i < i2 < 3 implies #[trigger] hb(
        d,
        run_fences(r),
        r.trace,
        i,
        i2,
    ) by {
        assert(logged(r.logs, dev(1), i, at(0, i as nat)) && logged(
            r.logs,
            dev(1),
            i2,
            at(0, i2 as nat),
        ));
        lemma_plain_line(d, r, dev(1), i, i2, at(0, i as nat), at(0, i2 as nat));
        lemma_fence_before(d, r, i, i2);
    }
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 2, at(0, 2)));
    assert(logged(r.logs, dev(2), 0, at(0, 0)) && logged(r.logs, dev(2), 1, at(0, 2)));
    lemma_plain_line(d, r, dev(1), 0, 2, at(0, 0), at(0, 2));
    lemma_plain_line(d, r, dev(2), 0, 1, at(0, 0), at(0, 2));
    lemma_part_logged(r.logs, (at(0, 0), dev(1)), 0);
    lemma_part_logged(r.logs, (at(0, 0), dev(2)), 0);
}

/// That covers the plan's one edge, and the two collectives of the one communicator on each GPU.
proof fn lemma_home_edges(es: Seq<EventExecution>)
    ensures
        plan_edges_logged(home_deployment(), home_run(es)),
        comm_ordered(home_deployment(), home_run(es)),
{
    lemma_home_line(es);
    lemma_home_events(es);
    let (d, r) = (home_deployment(), home_run(es));
    assert(plan_edges_logged(d, r)) by {
        lemma_home_plan();
        lemma_home_run(es);
        assert forall|e1: EventRef, e2: EventRef| #[trigger]
            plan_edge(d, r, e1, e2) implies fence_chain(run_fences(r), e1, e2) by {
            assert(event_of(d, r, at(0, e2.unit)).preds.len() == 0);
            assert(e1 == at(0, 0) && e2 == at(0, 2));
            lemma_fence_chain_one(run_fences(r), e1, e2);
        }
        reveal(plan_edges_logged);
    }
    assert(comm_ordered(d, r)) by {
        lemma_home_logs(es);
        assert forall|e: EventRef| #[trigger]
            is_event(d, r, e) && comm_of(d, r, e) is Some implies e == at(0, 0) || e == at(
            0,
            2,
        ) by {
            assert(event_of(d, r, at(0, e.unit)).launches == cut_launches(e.unit));
        }
        assert forall|y: DeviceId| #[trigger] parts(d, r, at(0, 2)).contains(y) implies part_logged(
            r.logs,
            (at(0, 0), y),
        ) && call_path(r.logs, (at(0, 0), y), (at(0, 2), y)) by {}
        reveal(comm_ordered);
    }
}

/// So every order that is asked has its waits.
proof fn lemma_home_order(es: Seq<EventExecution>)
    ensures
        waits_cover_hb(home_deployment(), home_run(es)),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_edges(es);
    lemma_home_plain(es);
    lemma_home_forward();
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(x) && parts(d, r, op_ref(r.trace.ops[i2])).contains(y) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) implies x == y by {
        lemma_home_run(es);
        lemma_home_meet(es, i as nat, i2 as nat, x, y);
    }
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies entry_stream(
        #[trigger] r.logs[x][n],
    ) == Some(0nat) by {
        lemma_home_run(es);
    }
    lemma_plain_order(d, r);
}

/// Each unit fits, and the kernel names no byte.
proof fn lemma_home_unit(args: Args, m: Mem, u: int)
    requires
        args_ok(home_deployment(), 0, args),
        0 <= u < 3,
    ensures
        unit_fits(home_deployment(), args, m, u),
{
    lemma_home_plan();
    lemma_same_frame(home_deployment(), args);
    assert(contract_of(home_deployment(), 0, u) == home_contract(u as nat));
    if u == 1 {
        lemma_bare_event(m, args, home_contract(1).events[0]);
    } else {
        lemma_cut_unit(args, m, u as nat);
    }
}

/// Two events that the plan leaves unordered: one of them is the kernel's.
proof fn lemma_home_unordered(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q == 0,
        plan_unordered(home_deployment(), q, u, j, u2, j2),
    ensures
        0 <= u < 3 && 0 <= u2 < 3 && j == 0 && j2 == 0 && (u == 1 || u2 == 1),
{
    lemma_home_plan();
    let d = home_deployment();
    assert(d.plans[0].sync.contains((0nat, 2nat)));
    let (e0, e2) = (contract_of(d, 0, 0).events[0], contract_of(d, 0, 2).events[0]);
    assert(events_meet(d.plans[0].frame, e0, e2)) by {
        reveal(share_card);
        assert(e0.launches[0].device == dev(1) && e2.launches[0].device == dev(1));
        assert(launched_on(e0, dev(1)) && may_touch(e2, dev(1)));
        lemma_joints_meet(d.plans[0].frame, e0, e2);
    }
}

/// What `events_touch_own_devices` says of one unit. Over an `int` plan index, so that its trigger
/// matches.
proof fn lemma_unit_launched(d: Deployment, q: int, u: int)
    requires
        events_touch_own_devices(d),
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len(),
        d.plans[q].frame == cut_frame() && contract_of(d, q as nat, u).events.len() == 1,
    ensures
        launched_right(d.devices, contract_of(d, q as nat, u)),
{
    let e = contract_of(d, q as nat, u).events[0];
}

/// Each unit of `cut_deployment` is launched right there: its seal says so.
proof fn lemma_cut_launched(u: int)
    requires
        0 <= u < 3,
    ensures
        launched_right(cut_deployment().devices, cut_contract(u as nat)),
{
    lemma_cut_units();
    let c = cut_deployment();
    assert(events_touch_own_devices(c)) by {
        lemma_cut_seal();
    }
    assert(contract_of(c, 0, u) == cut_contract(u as nat));
    lemma_unit_launched(c, 0, u);
}

/// The plan runs forward.
proof fn lemma_home_forward()
    ensures
        plans_forward(home_deployment()),
        plans_closed(home_deployment()),
{
    lemma_home_plan();
    let d = home_deployment();
    assert forall|c: ContractId| #[trigger]
        d.contracts.contains_key(c) implies d.contracts[c].events.len() == 1
        && d.contracts[c].events[0].preds.len() == 0 by {}
}

/// Every launch names a listed device.
proof fn lemma_home_devices()
    ensures
        devices_ok(home_deployment()),
{
    lemma_home_plan();
    let d = home_deployment();
    assert(d.devices == apart_deployment(2).devices) by {
        reveal(home_deployment);
    }
    assert(d.devices[0].kind is Host);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < 3 && launch.peer is None
    } by {
        assert(contract_of(d, 0, u).events[0].launches == cut_launches(u as nat));
    }
    reveal(devices_ok);
}

/// GPU 1's kernel is handed no buffer and names none, whether it asks the false fact or none.
pub(crate) proof fn lemma_false_kernel_launch(ds: Seq<DeviceInfo>)
    ensures
        launched_right(ds, false_kernel()) && launched_right(ds, cut_contract(1)),
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
    assert forall|b: BufferId| !#[trigger] fact_loads(never(), b) by {}
}

/// So the plan is sound: a run that starts with its entry facts true would meet the kernel's.
proof fn lemma_home_seal()
    ensures
        seal_physical(home_deployment()),
{
    let d = home_deployment();
    lemma_home_plan();
    lemma_home_forward();
    lemma_home_devices();
    lemma_doubted_reaching(d);
    lemma_idle_reaching_values(d);
    assert(events_touch_own_devices(d)) by {
        assert forall|u: int| 0 <= u < 3 implies {
            let k = #[trigger] contract_of(d, 0, u);
            launched_right(d.devices, k) && k.body.len() == 0 && k.items == ex_const(1)
        } by {
            if u == 1 {
                lemma_false_kernel_launch(d.devices);
            } else {
                lemma_cut_launched(u);
            }
        }
        lemma_launches(d);
    }
    assert(plan_accesses_safe(d)) by {
        assert forall|args: Args, m: Mem, u: int|
            0 <= u < 3 && args_ok(d, 0, args) implies #[trigger] unit_fits(d, args, m, u) by {
            lemma_home_unit(args, m, u);
        }
        assert forall|u: int, j: int, u2: int, j2: int| #[trigger]
            plan_unordered(d, 0, u, j, u2, j2) implies u == 1 || u2 == 1 by {
            lemma_home_unordered(0, u, j, u2, j2);
        }
        lemma_kernel_conflicts(d);
    }
    assert(plans_have_contracts(d)) by {
        assert forall|u: int| 0 <= u < 3 implies d.contracts.contains_key(
            #[trigger] d.plans[0].units[u].contract,
        ) by {
            let k = contract_of(d, 0, u);
        }
    }
    assert(joints_plain(d)) by {
        lemma_home_joints();
    }
    lemma_home_comms();
}

/// The two collectives run on the same two GPUs, one launch on each.
proof fn lemma_home_comms()
    ensures
        collectives_call_every_device(home_deployment()),
{
    let d = home_deployment();
    lemma_home_plan();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies {
        let e = contract_of(d, q, u).events[j];
        one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> cut_gpus().contains(x))
    } by {
        assert(q == 0 && contract_of(d, 0, u) == home_contract(u as nat));
        lemma_cut_whole(contract_of(d, q, u).events[j], u as nat);
    }
    lemma_comms_whole(d, cut_gpus());
}

/// The two collectives state no fact, and their views read no word.
proof fn lemma_home_joints()
    ensures
        joints_plain(home_deployment()),
{
    let d = home_deployment();
    lemma_home_plan();
    reveal(joints_plain);
    reveal(joint_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() && contract_of(d, q, u).events[j].launches.len()
            > 1 implies joint_plain(d, q, contract_of(d, q, u).events[j]) by {
        assert(q == 0 && contract_of(d, 0, u) == home_contract(u as nat) && u != 1);
        lemma_no_index_words(cut_contract(u as nat).events[0].reads);
        lemma_no_index_words(cut_contract(u as nat).events[0].writes);
    }
}

/// The record's arguments fit, in the memory the run was given.
proof fn lemma_home_args(es: Seq<EventExecution>)
    ensures
        invocations_args_ok(home_deployment(), home_run(es)),
{
    lemma_home_plan();
    lemma_home_run(es);
    lemma_frame_args(home_deployment(), home_run(es));
}

/// No two calls are unordered.
proof fn lemma_home_apart(es: Seq<EventExecution>)
    ensures
        contracts_apart(home_deployment(), past_run(home_deployment(), home_run(es))),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_run(es);
    lemma_home_line(es);
    reveal(contracts_apart);
    assert forall|i: int, i2: int| 0 <= i < 3 && 0 <= i2 < 3 implies !#[trigger] ops_unordered(
        d,
        past_run(d, r),
        i,
        i2,
    ) by {
        lemma_past_hb(d, r, i, i2);
        lemma_past_hb(d, r, i2, i);
        if i < i2 {
            assert(hb(d, run_fences(r), r.trace, i, i2));
        }
        if i2 < i {
            assert(hb(d, run_fences(r), r.trace, i2, i));
        }
    }
}

/// Each GPU has one stream.
proof fn lemma_home_streams(es: Seq<EventExecution>)
    ensures
        at_most_two_streams(home_deployment(), home_run(es)),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_run(es);
    lemma_one_stream(d, r, 0);
}

/// **Every condition of the device rows holds of this run**, whatever the three calls did.
proof fn lemma_home_duties(es: Seq<EventExecution>)
    ensures
        engine_duties(home_deployment(), home_run(es)),
        forall|n: int| #[trigger]
            unordered_ops_apart_before(
                home_deployment(),
                past_run(home_deployment(), home_run(es)),
                n,
            ),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_seal();
    lemma_home_args(es);
    lemma_home_plain(es);
    lemma_plain_entries(d, r);
    lemma_one_record(d, r);
    lemma_home_entries(es);
    lemma_home_unstaged(es);
    lemma_home_order(es);
    lemma_home_edges(es);
    lemma_home_line(es);
    lemma_home_plan();
    lemma_cards_kept(d, r);
    assert(submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
    lemma_param_facts(d, r);
    lemma_home_apart(es);
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    lemma_home_streams(es);
}

/// The kernel's fact is false, and the collective before it asks none.
proof fn lemma_home_cut(es: Seq<EventExecution>)
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(es));
            &&& entry_facts_hold_below(d, past_run(d, r), 1)
            &&& forall|n: int| n >= 2 ==> !#[trigger] entry_facts_hold_below(d, past_run(d, r), n)
        }),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_plan();
    lemma_home_run(es);
    reveal(entry_facts_hold_below);
    assert(op_entry_facts_hold(d, past_run(d, r), 0)) by {
        assert(ev_of(d, r, 0) == cut_contract(0).events[0]);
    }
    assert(!op_entry_facts_hold(d, past_run(d, r), 1)) by {
        assert(ev_of(d, r, 1).int_pre[0] == never());
        lemma_never(past_mem(d, r, 1), cut_args());
    }
}

/// A collective of the run that stored on a device outside its two is not at home.
proof fn lemma_home_strayed(es: Seq<EventExecution>, i: int, x: Addr)
    requires
        i == 0 || i == 2,
        es[i].stores.contains(x),
        x.device != dev(1) && x.device != dev(2),
    ensures
        !collective_on_participants(home_deployment(), home_run(es), i),
{
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_plan();
    lemma_home_run(es);
    lemma_home_logs(es);
    reveal(collective_on_participants);
    assert(r.trace.ops[i].event == es[i] && op_ref(r.trace.ops[i]) == at(0, i as nat));
    assert(is_joint(d, r, i)) by {
        let k = contract_of(d, 0, i);
        assert(k == cut_contract(i as nat) && k.events[0].launches == cut_launches(i as nat));
        assert(k.events[0].launches[0].device == dev(1) && k.events[0].launches[1].device == dev(
            2,
        ));
        assert(!unit_host_built(d, 0, i));
    }
}

/// The part of call `e` on device `x` stored and loaded where `e` did, and changed nothing else.
proof fn lemma_part_within(e: EventExecution, x: DeviceId)
    requires
        same_outside(e.m0, e.m1, e.stores),
    ensures
        ({
            let q = part_event(EventExecution { m1: apply(e.m0, e), ..e }, x);
            q.m0 == e.m0 && q.loads.subset_of(e.loads) && q.stores.subset_of(e.stores)
                && same_outside(q.m0, q.m1, q.stores)
        }),
{
}

/// The first collective, when it kept its contract: it is at home, and each of its two parts kept
/// the contract on its own past.
proof fn lemma_home_first(es: Seq<EventExecution>)
    requires
        event_ok(cut_contract(0).events[0], cut_args(), es[0]),
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(es));
            &&& collective_on_participants(d, r, 0)
            &&& forall|x: DeviceId| op_event_ok(d, #[trigger] part_run(d, past_run(d, r), 0, x), 0)
        }),
{
    let (d, r, e) = (home_deployment(), home_run(es), es[0]);
    let p = past_run(d, r);
    lemma_home_plan();
    lemma_home_run(es);
    assert(contract_of(d, 0, 0) == cut_contract(0));
    assert(ev_of(d, r, 0) == cut_contract(0).events[0] && r.trace.ops[0].event == e);
    assert(ints_hold(cut_contract(0).events[0].int_pre, e.m0, cut_args()));
    assert(collective_on_participants(d, r, 0)) by {
        lemma_home_seal();
        lemma_home_args(es);
        lemma_home_plain(es);
        lemma_one_record(d, r);
        assert(device_trace_ops_wf(d, r.trace));
        lemma_collective_on_participants(d, r, 0);
    }
    assert(past_mem(d, r, 0) == e.m0);
    assert(p.trace.ops[0] == past_op(d, r, 0));
    assert forall|x: DeviceId| op_event_ok(d, #[trigger] part_run(d, p, 0, x), 0) by {
        assert(ev_of(d, p, 0) == ev_of(d, r, 0));
        assert(part_run(d, p, 0, x).trace.ops[0].event == part_event(p.trace.ops[0].event, x));
        lemma_part_within(e, x);
    }
}

/// **The guard of a collective's home is needed, and does its work.** On GPU 1's stream a
/// collective, a call with a false integer fact and a second collective ran one after the other.
/// The first collective kept its contract. The second stored on a device that takes no part in it
/// (`x`), as it may after a call that wrote anywhere, the library's own tables included. Every
/// condition of ours holds, and `device_safe` is true. Without `entry_facts_hold_below` its clause
/// on `collective_on_participants` would be false: the second collective is ordered before the end
/// of the run. The row is not silent on the run: of the first collective, before the false call,
/// both of its clauses ask what they ask of any.
proof fn control_collective_strays_after_a_false_call(
    e0: EventExecution,
    e1: EventExecution,
    e2: EventExecution,
    x: Addr,
)
    requires
        event_ok(cut_contract(0).events[0], cut_args(), e0),
        e2.stores.contains(x),
        x.device != dev(1) && x.device != dev(2),
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(seq![e0, e1, e2]));
            let p = past_run(d, r);
            &&& engine_duties(d, r)
            &&& op_before(d, r, 2, 3) && !collective_on_participants(d, r, 2)
                && !entry_facts_hold_below(d, p, 3)
            &&& op_before(d, r, 0, 1) && collective_on_participants(d, r, 0)
                && entry_facts_hold_below(d, p, 1)
            &&& device_safe(d, r)
        }),
{
    let es = seq![e0, e1, e2];
    let (d, r) = (home_deployment(), home_run(es));
    let p = past_run(d, r);
    lemma_home_duties(es);
    lemma_home_run(es);
    lemma_home_plain(es);
    lemma_home_forward();
    lemma_home_line(es);
    lemma_home_cut(es);
    lemma_home_strayed(es, 2, x);
    lemma_home_first(es);
    assert(hb(d, run_fences(r), r.trace, 0, 1));
    assert forall|i: int, n: int| #[trigger]
        op_before(d, r, i, n) && entry_facts_hold_below(d, p, n) implies i == 0 by {
        lemma_forward(d, r, i, n);
    }
    assert forall|i: int, y: DeviceId, n: int| #[trigger]
        part_before(d, r, i, y, n) && entry_facts_hold_below(d, p, n) implies i == 0 by {
        lemma_forward(d, r, i, n);
    }
    reveal(device_safe);
}

/// **The guard excuses only what comes after the false call.** In the same run the first collective
/// strayed, before any call with a false fact started: `device_safe` is false.
proof fn control_collective_strays_before_the_false_call(
    e0: EventExecution,
    e1: EventExecution,
    e2: EventExecution,
    x: Addr,
)
    requires
        e0.stores.contains(x),
        x.device != dev(1) && x.device != dev(2),
    ensures
        ({
            let (d, r) = (home_deployment(), home_run(seq![e0, e1, e2]));
            &&& engine_duties(d, r) && op_before(d, r, 0, 1) && entry_facts_hold_below(
                d,
                past_run(d, r),
                1,
            ) && !collective_on_participants(d, r, 0)
            &&& !device_safe(d, r)
        }),
{
    let es = seq![e0, e1, e2];
    let (d, r) = (home_deployment(), home_run(es));
    lemma_home_duties(es);
    lemma_home_run(es);
    lemma_home_forward();
    lemma_home_line(es);
    lemma_home_cut(es);
    lemma_home_strayed(es, 0, x);
    assert(hb(d, run_fences(r), r.trace, 0, 1));
    assert(op_before(d, r, 0, 1));
    reveal(device_safe);
}

} // verus!
