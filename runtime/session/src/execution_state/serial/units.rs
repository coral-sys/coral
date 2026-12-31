//! **Each kernel's unit met its contract, and each kernel's operation stayed in its event.**
use super::build::*;
use super::records::*;
use super::rows::*;
use super::scene::*;
use super::*;
use coral_spec::model::eval::*;
use coral_spec::execution::run::past_run::*;

verus! {

/// The first event of `e`'s unit.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where along read its body.
pub open(super) spec fn first_of(e: EventRef) -> EventRef {
    EventRef { local: 0, ..e }
}

/// The result that is given for `e`'s unit.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where join and values read its body.
pub open(super) spec fn result_of(c: SerialRunInputs, e: EventRef) -> UnitResult {
    c.given[(e.step, e.unit)]
}

/// The GPUs' bytes when `e`'s unit starts. Its result may depend on nothing else.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where values reads its body.
pub open(super) spec fn gpu_before(c: SerialRunInputs, mem0: Mem, e: EventRef) -> Mem {
    gpu_part(c.d, stand_at(c, mem0, place(events_of(c), first_of(e)) as nat))
}

/// **(a) Each given result is right where its unit starts**: it meets the unit's contract there,
/// and keeps to the contract's bytes. All ten rows need it. It speaks of the units that ran, at the
/// memories of this run, and of nothing else.
#[verifier::opaque]
pub open spec fn results_right(c: SerialRunInputs, mem0: Mem) -> bool {
    forall|e: EventRef| #[trigger]
        can_run(c.d, c.r)(e) && is_kernel_unit(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ) ==> did_right(
            c.sem,
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
            c.r.invocations[e.step as int].args,
            gpu_before(c, mem0, e),
            result_of(c, e),
        )
}

/// **(d) Each number that a given result computes is finite.** The ten rows do not need it: a
/// kernel may meet its contract by storing a NaN.
#[verifier::opaque]
pub open spec fn results_finite(c: SerialRunInputs, mem0: Mem) -> bool {
    forall|e: EventRef| #[trigger]
        can_run(c.d, c.r)(e) && is_kernel_unit(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ) ==> did_finite(
            c.sem,
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
            c.r.invocations[e.step as int].args,
            gpu_before(c, mem0, e),
            result_of(c, e),
        )
}

/// **With finite results, no kernel's unit of the run that computes something and whose facts held
/// stores a fault.**
pub proof fn lemma_no_stored_fault(c: SerialRunInputs, w: Run, mem0: Mem, e: EventRef, i: int)
    requires
        units_trace_setup(c, w, mem0) && results_finite(c, mem0),
        can_run(c.d, c.r)(e) && in_range(c.r.invocations, e),
        is_kernel_unit(c.d, c.r.invocations[e.step as int].plan, e.unit as int),
        contract_of(c.d, c.r.invocations[e.step as int].plan, e.unit as int).body.len() > 0,
        all_int_pre(
            contract_of(c.d, w.invocations[e.step as int].plan, e.unit as int),
            w.invocations[e.step as int].units[e.unit as int],
        ),
    ensures
        !output_nonfinite(
            c.sem.codecs,
            contract_of(c.d, w.invocations[e.step as int].plan, e.unit as int),
            w.invocations[e.step as int].units[e.unit as int],
            i,
        ),
{
    assert(over(c, w, mem0)) by {
        reveal(units_trace_setup);
    }
    assert(written_so(c.d, w) && ops_name_events(w) && w.invocations[e.step as int].plan
        == c.r.invocations[e.step as int].plan && w.invocations[e.step as int].args
        == c.r.invocations[e.step as int].args) by {
        reveal(over);
    }
    lemma_chained(c.d, w);
    lemma_unit_done(c, w, mem0, e);
    let (st, u, g) = (c.r.invocations[e.step as int], e.unit as int, gpu_before(c, mem0, e));
    assert(did_finite(c.sem, c.d, st.plan, u, st.args, g, result_of(c, e))) by {
        reveal(results_finite);
    }
    let ue = w.invocations[e.step as int].units[u];
    reveal(did_finite);
    assert(!output_nonfinite(
        c.sem.codecs,
        contract_of(c.d, st.plan, u),
        unit_at(st.args, result_of(c, e), entry(ue)),
        i,
    ));
}

/// The inner values of each kernel's unit are those of its given result. Nobody observes them, so a
/// run may be chosen to have them (`BodyValues`).
#[verifier::opaque]
pub open spec fn bodies_fit(c: SerialRunInputs, w: Run) -> bool {
    forall|k: int, u: int|
        0 <= k < w.invocations.len() && 0 <= u < w.invocations[k].units.len() && is_kernel_unit(
            c.d,
            w.invocations[k].plan,
            u,
        ) ==> (#[trigger] w.invocations[k].units[u]).body_values == c.given[(
            k as nat,
            u as nat,
        )].body
}

/// A unit that no host code does runs whole: if one of its events can run, all can. This holds of a
/// state whose last hand-over did not fail. One that failed half way may have left a unit in parts.
#[verifier::opaque]
pub open spec fn units_whole(c: SerialRunInputs) -> bool {
    forall|e: EventRef, e2: EventRef| #[trigger]
        can_run(c.d, c.r)(e) && #[trigger] in_range(c.r.invocations, e2) && e2.step == e.step
            && e2.unit == e.unit && !unit_host_built(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ) ==> can_run(c.d, c.r)(e2)
}

/// A unit with an upload has that event alone. The plan checks give this (`copies_ok`: a launch
/// that names a peer stands alone in its contract).
#[verifier::opaque]
pub open spec fn uploads_alone(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(
            d,
            q,
            u,
        ).events.len() && event_uploads(d, q, #[trigger] contract_of(d, q, u).events[j])
            ==> contract_of(d, q, u).events.len() == 1
}

/// The records' arguments are ones that their plans admit.
#[verifier::opaque]
pub open spec fn args_right(d: Deployment, r: Run) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan < d.plans.len()
            && args_ok(d, r.invocations[k].plan, r.invocations[k].args)
}

/// What the lemmas of this file require.
#[verifier::opaque]
pub open spec fn units_trace_setup(c: SerialRunInputs, w: Run, mem0: Mem) -> bool {
    &&& over(c, w, mem0) && uploads_staged(c.d, w) && uploads_staged(c.d, c.r) && args_right(
        c.d,
        c.r,
    )
    &&& units_whole(c) && uploads_alone(c.d) && bodies_fit(c, w) && results_right(c, mem0)
}

/// An upload in a run is one in its plan.
proof fn lemma_upload_plan(d: Deployment, r: Run, e: EventRef)
    ensures
        is_upload(d, r, e) == event_uploads(
            d,
            r.invocations[e.step as int].plan,
            event_of(d, r, e),
        ),
{
    reveal(is_upload);
    reveal(event_uploads);
}

/// The logs have no host entry and no staged bytes for a kernel's event.
pub(super) proof fn lemma_kernel_event(c: SerialRunInputs, e: EventRef)
    requires
        submitted_launches_ok(c.d, c.r) && is_event(c.d, c.r, e),
        is_kernel_unit(c.d, c.r.invocations[e.step as int].plan, e.unit as int),
    ensures
        work_for(c, e) is None && staged_for(c, e) is None,
{
    reveal(is_kernel_unit);
    reveal(work_for);
    reveal(staged_for);
    let k = contract_of(c.d, c.r.invocations[e.step as int].plan, e.unit as int);
    assert(event_of(c.d, c.r, e) == k.events[e.local as int]);
    assert forall|at: (DeviceId, int)| !host_entry(c, e, at) by {
        if host_entry(c, e, at) {
            lemma_logged_part(c.d, c.r, at.0, at.1, e);
            let l = choose|l: int|
                0 <= l < event_of(c.d, c.r, e).launches.len() && (#[trigger] event_of(
                    c.d,
                    c.r,
                    e,
                ).launches[l]).device == at.0;
            assert(is_host(c.d.devices, k.events[e.local as int].launches[l].device));
        }
    }
    assert forall|at: (DeviceId, int)| !is_staged_entry_of(c, e, at) by {
        if is_staged_entry_of(c, e, at) {
            assert(c.r.logs.contains_key(at.0) && 0 <= at.1 < c.r.logs[at.0].len());
            assert(c.r.logs[at.0][at.1] is Op && c.r.logs[at.0][at.1]->Op_at == e) by {
                reveal(entry_has);
            }
            assert(is_upload(c.d, c.r, e));
            lemma_upload_plan(c.d, c.r, e);
        }
    }
}

/// What `chain` says, event by event.
pub proof fn lemma_chain(xs: Seq<EventExecution>, m: Mem, n: nat)
    ensures
        chain(xs, m, n).len() == n,
        forall|j: int|
            0 <= j < n ==> #[trigger] chain(xs, m, n)[j] == moved(
                xs[j],
                if j == 0 {
                    m
                } else {
                    chain(xs, m, n)[j - 1].m1
                },
            ),
    decreases n,
{
    if n > 0 {
        lemma_chain(xs, m, (n - 1) as nat);
        let (a, b) = (chain(xs, m, n), chain(xs, m, (n - 1) as nat));
        assert forall|j: int| 0 <= j < n implies #[trigger] a[j] == moved(
            xs[j],
            if j == 0 {
                m
            } else {
                a[j - 1].m1
            },
        ) by {
            if j < n - 1 {
                assert(a[j] == b[j]);
                if j > 0 {
                    assert(a[j - 1] == b[j - 1]);
                }
            } else if j > 0 {
                assert(a[j - 1] == b[j - 1]);
            }
        }
    }
}

/// Records that each change memory as those of `xs` do are the chain.
proof fn lemma_is_chain(ys: Seq<EventExecution>, xs: Seq<EventExecution>, m: Mem)
    requires
        ys.len() == xs.len() && (ys.len() > 0 ==> ys[0].m0 == m),
        forall|j: int| 0 <= j < ys.len() ==> #[trigger] ys[j] == moved(xs[j], ys[j].m0),
        forall|j: int| 0 <= j < ys.len() - 1 ==> #[trigger] ys[j].m1 == ys[j + 1].m0,
    ensures
        ys == chain(xs, m, xs.len()),
{
    let z = chain(xs, m, xs.len());
    lemma_chain(xs, m, xs.len());
    assert forall|j: int| 0 <= j < ys.len() implies ys[j] == z[j] by {
        lemma_same_link(ys, xs, z, m, j);
    }
    assert(ys =~= z);
}

proof fn lemma_same_link(
    ys: Seq<EventExecution>,
    xs: Seq<EventExecution>,
    z: Seq<EventExecution>,
    m: Mem,
    j: int,
)
    requires
        ys.len() == xs.len() && z.len() == xs.len() && 0 <= j < ys.len() && ys[0].m0 == m,
        forall|j: int| 0 <= j < ys.len() ==> #[trigger] ys[j] == moved(xs[j], ys[j].m0),
        forall|j: int| 0 <= j < ys.len() - 1 ==> #[trigger] ys[j].m1 == ys[j + 1].m0,
        forall|j: int|
            0 <= j < z.len() ==> #[trigger] z[j] == moved(
                xs[j],
                if j == 0 {
                    m
                } else {
                    z[j - 1].m1
                },
            ),
    ensures
        ys[j] == z[j],
    decreases j,
{
    if j > 0 {
        lemma_same_link(ys, xs, z, m, j - 1);
        assert(ys[j - 1].m1 == ys[j - 1 + 1].m0);
    }
    assert(z[j] == moved(
        xs[j],
        if j == 0 {
            m
        } else {
            z[j - 1].m1
        },
    ));
    assert(ys[j] == moved(xs[j], ys[j].m0));
}

/// Event `e` of a kernel's unit changed memory as the given result says.
proof fn lemma_event_given(c: SerialRunInputs, w: Run, mem0: Mem, e: EventRef)
    requires
        units_trace_setup(c, w, mem0) && chained(c.d, w),
        can_run(c.d, c.r)(e) && in_range(c.r.invocations, e),
        is_kernel_unit(c.d, c.r.invocations[e.step as int].plan, e.unit as int),
    ensures
        rec(w, e) == moved(event_if_complete(result_of(c, e).events[e.local as int]), rec(w, e).m0),
        op_present(w, e),
{
    reveal(effect);
    assert(over(c, w, mem0)) by {
        reveal(units_trace_setup);
    }
    lemma_present(c, w, mem0, e);
    reveal(op_present);
    let i = choose|i: int| 0 <= i < w.trace.ops.len() && #[trigger] op_ref(w.trace.ops[i]) == e;
    let n = lemma_op_at(c, w, mem0, i);
    let es = events_of(c);
    assert(es[n] == e);
    lemma_records_are_ops(c, w, mem0);
    assert(rec_is_op(w, i));
    assert(submitted_launches_ok(c.d, c.r)) by {
        reveal(over);
    }
    lemma_kernel_event(c, e);
}

/// **A kernel's unit that ran is the record of its given result**, so it met its contract.
pub proof fn lemma_unit_done(c: SerialRunInputs, w: Run, mem0: Mem, e: EventRef)
    requires
        units_trace_setup(c, w, mem0) && chained(c.d, w),
        can_run(c.d, c.r)(e) && in_range(c.r.invocations, e),
        is_kernel_unit(c.d, c.r.invocations[e.step as int].plan, e.unit as int),
    ensures
        ({
            let (k, ue) = (
                contract_of(c.d, w.invocations[e.step as int].plan, e.unit as int),
                w.invocations[e.step as int].units[e.unit as int],
            );
            &&& meets(k, c.sem, ue)
            &&& forall|j: int|
                0 <= j < k.events.len() ==> inside(
                    k.events[j],
                    w.invocations[e.step as int].args,
                    #[trigger] ue.events[j],
                )
            &&& ue.events.len() == k.events.len() && ue.args == w.invocations[e.step as int].args
            &&& ue == unit_at(ue.args, result_of(c, e), entry(ue)) && gpu_part(c.d, entry(ue))
                == gpu_before(c, mem0, e)
        }),
{
    assert(over(c, w, mem0)) by {
        reveal(units_trace_setup);
    }
    lemma_over_events(c, w, mem0);
    let (st, rt, u) = (w.invocations[e.step as int], c.r.invocations[e.step as int], e.unit as int);
    assert(w.invocations.len() == c.r.invocations.len() && st.plan == rt.plan && st.args == rt.args
        && st.units.len() == rt.units.len() && st.units[u].events.len() == rt.units[u].events.len())
        by {
        reveal(over);
        assert(w.invocations[e.step as int].units[u].events.len()
            == c.r.invocations[e.step as int].units[u].events.len());
    }
    let (q, ue, did) = (st.plan, st.units[u], result_of(c, e));
    let k = contract_of(c.d, q, u);
    assert(invocation_shape_ok(c.d, st) && event_chain_ok(ue) && ue.args == st.args
        && ue.events.len() == k.events.len()) by {
        reveal(chained);
        lemma_unit_len(c.d, w, e);
    }
    let f = first_of(e);
    let g = gpu_part(c.d, stand_at(c, mem0, place(events_of(c), f) as nat));
    assert(did_right(c.sem, c.d, q, u, st.args, g, did)) by {
        reveal(units_trace_setup);
        reveal(results_right);
    }
    // The unit starts from the memory at which the result is right.
    let m = entry(ue);
    assert(gpu_part(c.d, m) == g) by {
        lemma_run_events(c.r.invocations, c.r.invocations.len());
        assert(in_range(c.r.invocations, f));
        assert(events_of(c).contains(f));
        let p = choose|p: int| 0 <= p < events_of(c).len() && events_of(c)[p] == f;
        lemma_place(events_of(c), p);
        lemma_replayed(c.d, w, c, mem0);
        lemma_record_stands(c, w, mem0, p as nat);
        assert(rec(w, f).m0 == m);
    }
    assert(did_at(c.sem, c.d, q, u, st.args, m, did) && did.events.len() == k.events.len()) by {
        reveal(did_right);
    }
    let z = unit_at(st.args, did, m);
    lemma_chain(did.events, m, did.events.len());
    assert forall|j: int| 0 <= j < ue.events.len() implies #[trigger] ue.events[j] == moved(
        did.events[j],
        ue.events[j].m0,
    ) by {
        let x = EventRef { local: j as nat, ..e };
        assert(in_range(c.r.invocations, x));
        assert(can_run(c.d, c.r)(x)) by {
            reveal(units_trace_setup);
            reveal(units_whole);
            reveal(is_kernel_unit);
        }
        lemma_event_given(c, w, mem0, x);
        assert(first_of(x) == f);
        assert(rec(w, x) == ue.events[j]);
        // A right result stores what it left in memory, so its effect is taken as it is.
        assert(inside(k.events[j], st.args, z.events[j])) by {
            reveal(did_at);
        }
        assert(event_if_complete(did.events[j]) == did.events[j]) by {
            reveal(inside);
            reveal(event_if_complete);
            assert forall|a: Addr| #[trigger]
                did.events[j].stores.contains(a) implies did.events[j].m1.bytes.contains_key(a) by {
                assert(z.events[j].stores.contains(a));
                assert(z.events[j].m1.bytes.contains_key(a));
            }
        }
    }
    lemma_is_chain(ue.events, did.events, m);
    assert(ue.body_values == did.body) by {
        reveal(units_trace_setup);
        reveal(bodies_fit);
        assert(w.invocations[e.step as int].units[u].body_values == c.given[(e.step, e.unit)].body);
    }
    assert(ue == z);
    reveal(did_at);
}

/// The record of a unit has its contract's events.
proof fn lemma_unit_len(d: Deployment, w: Run, e: EventRef)
    requires
        chained(d, w) && in_range(w.invocations, e),
    ensures
        w.invocations[e.step as int].units[e.unit as int].events.len() == contract_of(
            d,
            w.invocations[e.step as int].plan,
            e.unit as int,
        ).events.len(),
{
    reveal(chained);
}

proof fn lemma_replayed(d: Deployment, w: Run, c: SerialRunInputs, mem0: Mem)
    requires
        over(c, w, mem0) && c.d == d,
    ensures
        replayed(w),
{
    reveal(over);
    lemma_chained(d, w);
}

/// **What `device_ok` needs of all units, and `device_safe` of the kernels**: every kernel's unit
/// met its contract, every kernel's op stayed in its event, and a collective stayed on its devices.
pub proof fn lemma_kernels(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        units_trace_setup(c, w, mem0),
    ensures
        units_met(c.sem, c.d, w) && joints_home(c.d, w),
        forall|i: int|
            0 <= i < w.trace.ops.len() && !op_engine_built(c.d, #[trigger] w.trace.ops[i])
                ==> op_stayed(c.d, w, i),
{
    assert(over(c, w, mem0)) by {
        reveal(units_trace_setup);
    }
    assert(written_so(c.d, w) && ops_name_events(w)) by {
        reveal(over);
    }
    lemma_chained(c.d, w);
    assert forall|i: int|
        0 <= i < w.trace.ops.len() && !op_engine_built(
            c.d,
            #[trigger] w.trace.ops[i],
        ) implies op_stayed(c.d, w, i) && collective_on_participants(c.d, w, i) by {
        lemma_kernel_op(c, w, mem0, i);
    }
    assert(joints_home(c.d, w)) by {
        reveal(joints_home);
        assert forall|i: int|
            0 <= i < w.trace.ops.len() implies #[trigger] collective_on_participants(c.d, w, i) by {
            if op_engine_built(c.d, w.trace.ops[i]) {
                reveal(collective_on_participants);
            }
        }
    }
    reveal(units_met);
    assert forall|k: int, u: int|
        0 <= k < w.invocations.len() && 0 <= u < w.invocations[k].units.len() && !unit_engine_built(
            c.d,
            w,
            k,
            u,
        ) && unit_finished(w, k, u) implies meets(
        contract_of(c.d, w.invocations[k].plan, u),
        c.sem,
        #[trigger] w.invocations[k].units[u],
    ) by {
        assert(w.invocations[k].units[u].events.len() >= 1) by {
            reveal(chained);
        }
        assert(event_finished(w, k, u, 0)) by {
            reveal(unit_finished);
        }
        reveal(event_finished);
        let i = choose|i: int|
            0 <= i < w.trace.ops.len() && #[trigger] w.trace.ops[i].step == k && w.trace.ops[i].unit
                == u && w.trace.ops[i].local == 0 && finished(w.trace.ops[i]);
        assert(w.trace.ops[i].staged is None) by {
            reveal(unit_staged);
        }
        assert(w.trace.ops[i].plan == w.invocations[k].plan) by {
            reveal(ops_name_events);
        }
        lemma_kernel_op(c, w, mem0, i);
    }
}

/// **The unit of an op that the engine did not build is a kernel's.** An upload in it would be its
/// one event, and then this op would hold staged bytes.
proof fn lemma_no_upload(c: SerialRunInputs, w: Run, mem0: Mem, i: int)
    requires
        units_trace_setup(c, w, mem0),
        0 <= i < w.trace.ops.len() && !op_engine_built(c.d, w.trace.ops[i]),
    ensures
        ({
            let e = op_ref(w.trace.ops[i]);
            is_kernel_unit(c.d, c.r.invocations[e.step as int].plan, e.unit as int)
        }),
{
    assert(over(c, w, mem0)) by {
        reveal(units_trace_setup);
    }
    let n = lemma_op_at(c, w, mem0, i);
    let e = events_of(c)[n];
    let (q, u) = (c.r.invocations[e.step as int].plan, e.unit as int);
    let k = contract_of(c.d, q, u);
    assert(w.invocations[e.step as int].plan == q && in_range(c.r.invocations, e)
        && submitted_launches_ok(c.d, c.r)) by {
        reveal(over);
    }
    assert(is_kernel_unit(c.d, q, u)) by {
        reveal(is_kernel_unit);
        assert forall|j: int| 0 <= j < k.events.len() implies !event_uploads(
            c.d,
            q,
            #[trigger] k.events[j],
        ) by {
            if event_uploads(c.d, q, k.events[j]) {
                assert(k.events.len() == 1) by {
                    reveal(units_trace_setup);
                    reveal(uploads_alone);
                }
                assert(event_of(c.d, c.r, e) == k.events[j]);
                lemma_upload_plan(c.d, c.r, e);
                assert(uploads_staged(c.d, c.r)) by {
                    reveal(units_trace_setup);
                }
                lemma_upload_staged(c, e);
            }
        }
    }
}

/// What `lemma_kernels` says, for one op that the engine did not build.
proof fn lemma_kernel_op(c: SerialRunInputs, w: Run, mem0: Mem, i: int)
    requires
        units_trace_setup(c, w, mem0) && chained(c.d, w),
        0 <= i < w.trace.ops.len() && !op_engine_built(c.d, w.trace.ops[i]),
    ensures
        op_stayed(c.d, w, i) && collective_on_participants(c.d, w, i),
        meets(
            contract_of(
                c.d,
                w.invocations[w.trace.ops[i].step as int].plan,
                w.trace.ops[i].unit as int,
            ),
            c.sem,
            w.invocations[w.trace.ops[i].step as int].units[w.trace.ops[i].unit as int],
        ),
{
    assert(over(c, w, mem0)) by {
        reveal(units_trace_setup);
    }
    let n = lemma_op_at(c, w, mem0, i);
    let (o, e) = (w.trace.ops[i], events_of(c)[n]);
    let (q, u) = (c.r.invocations[e.step as int].plan, e.unit as int);
    let k = contract_of(c.d, q, u);
    assert(w.invocations[e.step as int].plan == q && in_range(c.r.invocations, e)
        && submitted_launches_ok(c.d, c.r)) by {
        reveal(over);
    }
    lemma_no_upload(c, w, mem0, i);
    lemma_unit_done(c, w, mem0, e);
    lemma_records_are_ops(c, w, mem0);
    assert(rec_is_op(w, i));
    let ue = w.invocations[e.step as int].units[u];
    assert(ue.events[e.local as int] == o.event);
    assert(inside(
        k.events[e.local as int],
        w.invocations[e.step as int].args,
        ue.events[e.local as int],
    ));
    assert(event_ok(
        k.events[e.local as int],
        w.invocations[e.step as int].args,
        ue.events[e.local as int],
    ));
    lemma_op_of_unit(c.d, w, i);
}

/// An op that kept its event and stored only in its bytes stayed in its contract, and a collective
/// stayed on its devices.
proof fn lemma_op_of_unit(d: Deployment, w: Run, i: int)
    requires
        0 <= i < w.trace.ops.len(),
        w.trace.ops[i].plan == w.invocations[w.trace.ops[i].step as int].plan,
        inside(
            ev_of(d, w, i),
            w.invocations[w.trace.ops[i].step as int].args,
            w.trace.ops[i].event,
        ),
        event_ok(
            ev_of(d, w, i),
            w.invocations[w.trace.ops[i].step as int].args,
            w.trace.ops[i].event,
        ),
        finished(w.trace.ops[i]),
    ensures
        op_stayed(d, w, i) && collective_on_participants(d, w, i),
{
    reveal(inside);
    reveal(collective_on_participants);
    let (o, e) = (w.trace.ops[i], ev_of(d, w, i));
    assert(event_of(d, w, op_ref(o)) == e);
    if e.launches.len() > 1 {
        assert forall|x: Addr| #[trigger] o.event.loads.contains(x) implies parts(
            d,
            w,
            op_ref(o),
        ).contains(x.device) by {
            assert(launched_on(e, x.device));
        }
        assert forall|x: Addr| #[trigger] o.event.stores.contains(x) implies parts(
            d,
            w,
            op_ref(o),
        ).contains(x.device) by {
            assert(launched_on(e, x.device));
        }
    }
}

/// An upload that was handed over holds staged bytes.
proof fn lemma_upload_staged(c: SerialRunInputs, e: EventRef)
    requires
        uploads_staged(c.d, c.r) && is_upload(c.d, c.r, e) && all_parts(c.d, c.r, e),
    ensures
        staged_for(c, e) is Some,
{
    reveal(staged_for);
    let x = choose|x: DeviceId| #[trigger] parts(c.d, c.r, e).contains(x);
    assert(part_logged(c.r.logs, (e, x)));
    reveal(part_logged);
    let n = choose|n: int| #[trigger] logged(c.r.logs, x, n, e);
    reveal(uploads_staged);
    reveal(entry_has);
    let s = c.r.logs[x][n];
    match s {
        Submission::Op { at, staged, .. } => {
            assert(staged is Some);
            assert(is_staged_entry_of(c, e, (x, n)));
        },
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            assert(!is_upload(c.d, c.r, at[j].0));
        },
        Submission::Saw { .. } => {},
    }
    let at = choose|at: (DeviceId, int)| is_staged_entry_of(c, e, at);
    assert(is_staged_entry_of(c, e, at));
}

} // verus!
