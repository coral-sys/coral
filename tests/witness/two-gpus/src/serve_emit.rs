//! **Each emission is backed by the run**: serving record `s`'s token is item 0 of the host's token
//! table at the record's exit (buffer 86, the plan's exit fact `readback_stored`), and the record's
//! host read (unit 26, on the machine's second host row) loaded exactly those bytes, after the
//! read-back (unit 25) stored them there (`emission_read`). The read also meets its contract
//! (`lemma_witness_deployment_read_meets`).
use crate::block::*;
use crate::buffers::*;
use crate::copy::*;
use crate::deploy::*;
use crate::full::*;
#[cfg(verus_keep_ghost)]
use crate::ingress_meets::lemma_read_meets;
use crate::local::*;
use crate::model::*;
use crate::one_item::*;
use crate::packed_rows::*;
use crate::sampler::*;
#[cfg(verus_keep_ghost)]
use crate::startup_bind::lemma_serve_plan_body;
use crate::serve_entry::*;
use crate::serve_meets_run::*;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::table::*;
use crate::token::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The host's token table in a serving record, at its own slot.
pub open spec fn tok_view() -> View {
    readback_view(wit_codec())
}

/// Serving record `s`'s host read: unit 26, its last event.
pub open spec fn rb_event(s: nat) -> nat {
    op_index(s, 26, 0)
}

/// The token table's points are row 0's one element, and each of its cells is buffer 86's eight
/// bytes.
pub proof fn lemma_tok_cells(s: nat, m: Mem, pt: Point)
    requires
        s == 1 || s == 2,
    ensures
        table_ok(run_args(s), b_readback(), 1),
        run_args(s).base[b_readback()] == run_addr(86),
        point_ok(m, run_args(s), tok_view(), pt) <==> row_point(1, 1, pt),
        point_ok(m, run_args(s), tok_view(), pt) ==> cell_addr(
            m,
            run_args(s),
            pt,
            table_cell(b_readback(), 8, 1),
        ) == Some(run_addr(86)),
{
    let args = run_args(s);
    lemma_run_ints(s);
    lemma_run_base(s);
    assert(run_buffer(b_readback()));
    lemma_table_point(m, args, b_readback(), 8, 1, sample_codecs(wit_codec()).long, 1, pt);
    if point_ok(m, args, tok_view(), pt) {
        lemma_table_cell(m, args, b_readback(), 8, 1, pt);
        assert(8 * pt[2] + (8 * 1) * pt[0] == 0);
        assert(addr_plus(run_addr(86), 0) == run_addr(86));
    }
}

/// The token table's index terms all evaluate, at any memory.
pub proof fn lemma_tok_defined(s: nat, m: Mem)
    requires
        s == 1 || s == 2,
    ensures
        view_defined(m, run_args(s), tok_view()),
{
    let (args, v) = (run_args(s), tok_view());
    lemma_run_base(s);
    assert(run_buffer(b_readback()));
    lemma_table_view(b_readback(), 8, 1, sample_codecs(wit_codec()).long);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
        &&& guards_defined(m, args, pt, v.guards)
        &&& eval_linear(args, pt, v.lane) is Some
        &&& forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                v.write_units[k],
            )) is Some
    } by {
        lemma_lin_const(args, pt, 0);
        lemma_table_cell(m, args, b_readback(), 8, 1, pt);
    }
}

/// The token table touches only buffer 86's bytes.
pub proof fn lemma_tok_inside(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        view_inside(run_args(s), tok_view(), buf_bytes(86)),
{
    let (args, v) = (run_args(s), tok_view());
    lemma_table_view(b_readback(), 8, 1, sample_codecs(wit_codec()).long);
    assert forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), buf_bytes(86).contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) implies buf_bytes(86).contains(x) by {
        lemma_tok_cells(s, m, pt);
    }
    assert(index_free(v));
    assert forall|m: Mem| #[trigger] view_defined(m, args, v) by {
        lemma_tok_defined(s, m);
    }
    lemma_view_inside(args, v, buf_bytes(86));
}

/// One direct edge between two events of a trace is happens-before.
pub proof fn lemma_hb_edge(d: Deployment, fences: Fences, t: DeviceTrace, i: int, j: int)
    requires
        0 <= i < t.ops.len(),
        0 <= j < t.ops.len(),
        hb_edge(d, fences, t.ops[i], t.ops[j]),
    ensures
        hb(d, fences, t, i, j),
{
    let path = seq![i, j];
    assert(path.len() >= 2 && path[0] == i && path.last() == j);
    assert(forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len());
    assert(forall|k: int|
        #![trigger path[k]]
        0 <= k < path.len() - 1 ==> hb_edge(d, fences, t.ops[path[k]], t.ops[path[k + 1]]));
}

/// The serving plan runs the host's read after the read-back.
proof fn lemma_readback_sync(g1: OperatorGraph, p: WeightCuts)
    ensures
        wit_d(g1, p).plans[1].sync.contains((25nat, 26nat)),
{
    lemma_witness_contract_of(g1, p, 1, 0);
    assert(wit_d(g1, p).plans[1].sync == serve_sync()) by {
        reveal(serve_plan);
    }
    assert(serve_sync().contains((25nat, 26nat)));
}

/// The read-back and the host's read meet: the one writes the host's token table, buffer 86, that
/// the other reads.
proof fn lemma_readback_meet(g1: OperatorGraph, p: WeightCuts)
    ensures
        events_meet(
            wit_d(g1, p).plans[1].frame,
            contract_of(wit_d(g1, p), 1, 25).events[0],
            contract_of(wit_d(g1, p), 1, 26).events[0],
        ),
{
    let (z, codec) = (run_shape(), wit_codec());
    crate::startup_conflicts::lemma_split_plans(g1, p, z, codec);
    crate::meet_table::lemma_shared_buf_meets(
        crate::startup_frames::SplitRun { reference_graph: g1, p, z, codec },
        1,
        25,
        0,
        26,
        0,
        86,
    );
}

/// In a serving record only the read-back writes the host's token table.
proof fn lemma_readback_writer(s: nat, i2: nat, bytes: ISet<Addr>)
    requires
        s == 1 || s == 2,
        bytes.subset_of(buf_bytes(86)),
        i2 < 64,
        op_record(i2) == s,
        !wit_stores(i2).disjoint(bytes),
    ensures
        op_unit(i2) == 25,
{
    lemma_op_pos(i2);
    let x = choose|x: Addr| wit_stores(i2).contains(x) && bytes.contains(x);
    let b = choose|b: nat| writes_at(i2, b) && #[trigger] in_buf(x, b);
    assert(in_buf(x, 86));
    lemma_we_bufs_apart(x, b, 86);
    assert(op_place(i2) == 26);
}

/// Every op of serving record `s` that stores into the token's bytes is the read-back, which the
/// read waits for (sync edge 25 to 26).
pub proof fn lemma_readback_after(
    g1: OperatorGraph,
    p: WeightCuts,
    s: nat,
    i2: int,
    bytes: ISet<Addr>,
)
    requires
        s == 1 || s == 2,
        bytes.subset_of(buf_bytes(86)),
        0 <= i2 < wit_run().trace.ops.len(),
        wit_run().trace.ops[i2].step == s,
        !wit_run().trace.ops[i2].event.stores.disjoint(bytes),
    ensures
        hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i2, rb_event(s) as int),
{
    let (d, r, j) = (wit_d(g1, p), wit_run(), rb_event(s) as int);
    lemma_wit_run();
    lemma_op_index(s, 26, 0);
    assert(r.trace.ops[i2] == wit_op(i2 as nat) && r.trace.ops[j] == wit_op(j as nat));
    lemma_readback_writer(s, i2 as nat, bytes);
    lemma_readback_sync(g1, p);
    lemma_readback_meet(g1, p);
    lemma_hb_edge(d, run_fences(r), r.trace, i2, j);
}

/// **The host read serving record `s`'s token** (`emission_read`).
pub proof fn lemma_readback_read(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        emission_read(wit_d(g1, p), wit_run(), wit_run().emitted[s - 1], tok_view()),
{
    let (d, r, j) = (wit_d(g1, p), wit_run(), rb_event(s));
    let em = r.emitted[s - 1];
    lemma_emission_fields(s);
    lemma_wit_run();
    lemma_we_rec(g1, p, s);
    lemma_op_index(s, 26, 0);
    let mx = invocation_exit(r.invocations[s as int]);
    assert(mx == wit_mem(j + 1));
    let bytes = view_footprint(mx, run_args(s), tok_view());
    assert(r.trace.ops[j as int] == wit_op(j));
    assert(op_ref(r.trace.ops[j as int]) == em.read);
    lemma_readback_launch(g1, p, s);
    lemma_readback_loads(s);
    lemma_readback_device(s, mx);
    lemma_tok_inside(s);
    lemma_inside_loads(mx, run_args(s), tok_view(), buf_bytes(86));
    assert forall|i2: int|
        0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == s
            && !r.trace.ops[i2].event.stores.disjoint(bytes) implies hb(
        d,
        run_fences(r),
        r.trace,
        i2,
        j as int,
    ) by {
        lemma_readback_after(g1, p, s, i2, bytes);
    }
}

/// The token's bytes are on the reading host's row.
proof fn lemma_readback_device(s: nat, m: Mem)
    requires
        s == 1 || s == 2,
    ensures
        forall|x: Addr| #[trigger]
            view_footprint(m, run_args(s), tok_view()).contains(x) ==> x.device == reader_id(),
{
    lemma_tok_inside(s);
    lemma_inside_loads(m, run_args(s), tok_view(), buf_bytes(86));
    assert(run_device(86) == reader_id());
    assert forall|x: Addr| #[trigger]
        view_footprint(m, run_args(s), tok_view()).contains(x) implies x.device == reader_id() by {
        assert(buf_bytes(86).contains(x));
    }
}

/// Unit 26's contract is the read's.
proof fn lemma_readback_contract()
    ensures
        wit_contract(1, 26) == read_contract(wit_codec()),
{
    lemma_serve_units(wit_codec());
    lemma_split_contract_at(wit_codec(), c_read());
    assert(serving_unit_index(14) == 26);
}

/// The read is one launch, on the machine's second host row.
pub proof fn lemma_readback_launch(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        event_of(wit_d(g1, p), wit_run(), EventRef { step: s, unit: 26, local: 0 }).launches.len()
            == 1,
        event_of(
            wit_d(g1, p),
            wit_run(),
            EventRef { step: s, unit: 26, local: 0 },
        ).launches[0].device == reader_id(),
        is_host(wit_d(g1, p).devices, reader_id()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let e = EventRef { step: s, unit: 26, local: 0 };
    lemma_wit_run();
    lemma_witness_contract_of(g1, p, 1, 26);
    lemma_readback_contract();
    lemma_we_rec(g1, p, s);
    assert(event_of(d, r, e) == wit_contract(1, 26).events[0]);
}

/// The read's loads hold the token's bytes, as the record's exit has them.
pub proof fn lemma_readback_loads(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        view_footprint(wit_mem(rb_event(s) + 1), run_args(s), tok_view()).subset_of(
            wit_loads(rb_event(s)),
        ),
        agree_on(
            wit_mem(rb_event(s)),
            wit_mem(rb_event(s) + 1),
            view_footprint(wit_mem(rb_event(s) + 1), run_args(s), tok_view()),
        ),
{
    let j = rb_event(s);
    let mx = wit_mem(j + 1);
    let bytes = view_footprint(mx, run_args(s), tok_view());
    lemma_op_index(s, 26, 0);
    lemma_tok_inside(s);
    lemma_inside_loads(mx, run_args(s), tok_view(), buf_bytes(86));
    assert(bytes.subset_of(wit_loads(j))) by {
        assert forall|x: Addr| bytes.contains(x) implies #[trigger] wit_loads(j).contains(x) by {
            assert(in_buf(x, 86));
            assert(op_record(j) == s && op_place(j) == 27);
            assert(reads_at(j, 86));
        }
    }
    lemma_witness_mem_step(j);
    assert(agree_on(wit_mem(j), mx, bytes)) by {
        assert forall|x: Addr| #[trigger] bytes.contains(x) implies (wit_mem(j).bytes.contains_key(
            x,
        ) <==> mx.bytes.contains_key(x)) && (wit_mem(j).bytes.contains_key(x) ==> wit_mem(
            j,
        ).bytes[x] == mx.bytes[x]) by {
            assert(in_buf(x, 86));
            if wit_stores(j).contains(x) {
                let b = choose|b: nat| writes_at(j, b) && #[trigger] in_buf(x, b);
                lemma_we_bufs_apart(x, b, 86);
                assert(op_record(j) == s && op_place(j) == 27);
            }
        }
    }
}

/// Serving record `s`'s exit names its token, 1, at the host's table, item 0, element 0.
pub proof fn lemma_tok_exit(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        point_ok(wit_mem(rb_event(s) + 1), run_args(s), tok_view(), seq![0int, 0int, 0int]),
        target_id(
            wit_mem(rb_event(s) + 1),
            run_args(s),
            run_names(s),
            item_target(n_token()),
            seq![0int, 0int, 0int],
        ) == Some((ValueId { step: StepId(s), node: n_token() }, 0int)),
        view_scalar(
            wit_codecs(),
            wit_mem(rb_event(s) + 1),
            run_args(s),
            tok_view(),
            seq![0int, 0int, 0int],
        ) == Some(Scalar::Finite(1real)),
{
    let (j, pt) = (rb_event(s), seq![0int, 0int, 0int]);
    let (m, args) = (wit_mem(j + 1), run_args(s));
    lemma_tok_cells(s, m, pt);
    lemma_witness_sample_codecs();
    lemma_we_int_slot(j + 1, 86);
    lemma_op_index(s, 26, 0);
    assert(sr_vals(j + 1, 86) == seq![1real]) by {
        reveal(sr_vals);
        assert(sr_vals(j + 1, 86) =~= seq![1real]);
    }
    lemma_table_holds(
        wit_codecs(),
        m,
        args,
        b_readback(),
        8,
        sample_codecs(wit_codec()).long,
        seq![1real],
    );
    reveal(row_stores);
    lemma_item_target(n_token());
    assert(names_at(run_names(s), item_target(n_token()), StepId(s)));
    lemma_we_target(m, args, run_names(s), item_target(n_token()), StepId(s), pt);
}

/// Serving record `s`'s emission: its value, output, record, exit index and host read.
pub proof fn lemma_emission_fields(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        wit_run().emitted.len() == 2,
        wit_run().emitted[s - 1] == (Emission {
            value: ValueId { step: StepId(s), node: n_token() },
            out: seq![1real],
            invocation: s,
            via: 4,
            read: EventRef { step: s, unit: 26, local: 0 },
        }),
{
    lemma_wit_run();
}

/// Serving record `s`'s step, the token's length and output node, and the exit fact its emission is
/// read through.
pub proof fn lemma_emission_head(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
        s == 1 || s == 2,
    ensures
        s < wit_run().invocations.len(),
        wit_run().invocations[s as int].steps.contains(StepId(s)),
        s < wit_run().step_graph.steps.len(),
        (optimized_graph(wit_d(g1, p)).lens)(ValueId { step: StepId(s), node: n_token() }) == 1,
        optimized_graph(wit_d(g1, p)).outputs.contains_key(
            wit_run().step_graph.steps[s as int].stage,
        ),
        optimized_graph(wit_d(g1, p)).outputs[wit_run().step_graph.steps[s as int].stage].len() > 0,
        optimized_graph(wit_d(g1, p)).outputs[wit_run().step_graph.steps[s as int].stage][0]
            == n_token(),
        exit_of(wit_d(g1, p), wit_run(), s as int).len() == 5,
        exit_of(wit_d(g1, p), wit_run(), s as int)[4] == (MemAssert::Stores {
            view: tok_view(),
            target: item_target(n_token()),
        }),
        item_target(n_token()).node == n_token(),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_run_step_graph();
    lemma_we_rec(g1, p, s);
    lemma_we_entries();
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
    assert(r.invocations[s as int].steps[0] == StepId(s));
    assert((optimized_graph(d).lens)(ValueId { step: StepId(s), node: n_x() }) == 1);
    assert(r.step_graph.steps[s as int].stage == split_stage());
    assert(optimized_graph(d).outputs[split_stage()] == seq![n_token()]);
    lemma_emission_exit(g1, p, s);
}

/// The serving plan's fifth exit fact stores the host's copy of the token.
proof fn lemma_plan_exit()
    ensures
        wit_plan(1).exit.len() == 5,
        wit_plan(1).exit[4] == readback_stored(wit_codec()),
{
    reveal(serve_plan);
}

/// Serving record `s`'s exit has five facts; the fifth stores the token.
pub proof fn lemma_emission_exit(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        exit_of(wit_d(g1, p), wit_run(), s as int).len() == 5,
        exit_of(wit_d(g1, p), wit_run(), s as int)[4] == (MemAssert::Stores {
            view: tok_view(),
            target: item_target(n_token()),
        }),
        item_target(n_token()).node == n_token(),
{
    lemma_wit_run();
    lemma_we_rec(g1, p, s);
    lemma_plan_exit();
    lemma_item_target(n_token());
}

/// Serving record `s`'s exit holds its token, 1, at item 0, element 0, of the host's table.
pub proof fn lemma_emission_points(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        point_ok(
            invocation_exit(wit_run().invocations[s as int]),
            wit_run().invocations[s as int].args,
            tok_view(),
            seq![0int, 0int, 0int],
        ),
        target_id(
            invocation_exit(wit_run().invocations[s as int]),
            wit_run().invocations[s as int].args,
            wit_run().invocations[s as int].names,
            item_target(n_token()),
            seq![0int, 0int, 0int],
        ) == Some((ValueId { step: StepId(s), node: n_token() }, 0int)),
        view_scalar(
            wit_codecs(),
            invocation_exit(wit_run().invocations[s as int]),
            wit_run().invocations[s as int].args,
            tok_view(),
            seq![0int, 0int, 0int],
        ) == Some(Scalar::Finite(1real)),
{
    lemma_we_rec(g1, p, s);
    lemma_tok_exit(g1, p, s);
    lemma_op_index(s, 26, 0);
    assert(invocation_exit(wit_run().invocations[s as int]) == wit_mem(rb_event(s) + 1));
}

/// Point `pt` of `view` holds the one element of emission `e`, under its name.
#[verifier::opaque]
pub open spec fn elem_at(
    cx: CodecEnv,
    st: PlanInvocation,
    view: View,
    target: TargetName,
    e: Emission,
    pt: Point,
) -> bool {
    &&& e.out.len() == 1
    &&& point_ok(invocation_exit(st), st.args, view, pt)
    &&& target_id(invocation_exit(st), st.args, st.names, target, pt) == Some((e.value, 0int))
    &&& view_scalar(cx, invocation_exit(st), st.args, view, pt) == Some(Scalar::Finite(e.out[0]))
}

/// `emission_backed` from its parts, for an emission of one element.
proof fn lemma_backed_from(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    e: Emission,
    view: View,
    target: TargetName,
    pt: Point,
)
    requires
        e.invocation < r.invocations.len(),
        r.invocations[e.invocation as int].steps.contains(e.value.step) && e.value.step.0
            < r.step_graph.steps.len(),
        e.out.len() == (optimized_graph(d).lens)(e.value),
        optimized_graph(d).outputs.contains_key(r.step_graph.steps[e.value.step.0 as int].stage),
        optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage].len() > 0,
        optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage][0]
            == e.value.node,
        e.via < exit_of(d, r, e.invocation as int).len(),
        exit_of(d, r, e.invocation as int)[e.via as int] == (MemAssert::Stores { view, target }),
        target.node == e.value.node,
        emission_read(d, r, e, view),
        elem_at(cx, r.invocations[e.invocation as int], view, target, e, pt),
    ensures
        emission_backed(cx, d, r, e),
{
    reveal(elem_at);
    let (k, s) = (e.invocation as int, e.value.step.0 as int);
    let st = r.invocations[k];
    assert(exists|i: int|
        0 <= i < optimized_graph(d).outputs[r.step_graph.steps[s].stage].len()
            && #[trigger] optimized_graph(d).outputs[r.step_graph.steps[s].stage][i]
            == e.value.node) by {
        assert(optimized_graph(d).outputs[r.step_graph.steps[s].stage][0] == e.value.node);
    }
    match exit_of(d, r, k)[e.via as int] {
        MemAssert::Stores { view: v, target: n } => {
            assert(v == view && n == target);
            assert forall|el: int| 0 <= el < e.out.len() implies #[trigger] element_backed(
                cx,
                st,
                v,
                n,
                e,
                el,
            ) by {
                assert(el == 0);
                assert(point_ok(invocation_exit(st), st.args, v, pt));
                reveal(element_backed);
            }
        },
        _ => {},
    }
}

/// The one element of serving record `s`'s token is read from the token table.
proof fn lemma_emission_elem(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        elem_at(
            wit_codecs(),
            wit_run().invocations[s as int],
            tok_view(),
            item_target(n_token()),
            wit_run().emitted[s - 1],
            seq![0int, 0int, 0int],
        ),
{
    lemma_emission_fields(s);
    lemma_emission_points(g1, p, s);
    reveal(elem_at);
}

/// **Serving record `s`'s emission is backed** (`emission_backed`).
pub proof fn lemma_witness_emission(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
        s == 1 || s == 2,
    ensures
        emission_backed(wit_codecs(), wit_d(g1, p), wit_run(), wit_run().emitted[s - 1]),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let em = r.emitted[s - 1];
    lemma_emission_fields(s);
    lemma_emission_head(g1, p, s);
    lemma_readback_read(g1, p, s);
    lemma_emission_elem(g1, p, s);
    lemma_backed_from(
        wit_codecs(),
        d,
        r,
        em,
        tok_view(),
        item_target(n_token()),
        seq![0int, 0int, 0int],
    );
}

// ---------------------------------------------------------------- The read's contract
/// **The host's read meets its contract on serving record `s`.**
pub proof fn lemma_witness_read_meets(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        meets(read_contract(wit_codec()), wit_sem(), wit_unit(s, 26)),
        no_item_faulted(wit_codecs(), read_contract(wit_codec()), wit_unit(s, 26)),
{
    let j = rb_event(s);
    lemma_op_index(s, 26, 0);
    lemma_witness_unit(s, 26);
    lemma_witness_mem_step(j);
    assert(op_record(j) == s && op_place(j) == 27);
    assert forall|x: Addr| #[trigger] wit_loads(j).contains(x) implies view_footprint(
        wit_mem(j),
        run_args(s),
        block_read(word_of(b_readback())),
    ).contains(x) by {
        let b = choose|b: nat| reads_at(j, b) && #[trigger] in_buf(x, b);
        lemma_tok_cells(s, wit_mem(j), seq![0int, 0int, 0int]);
        lemma_block_word(run_args(s), b_readback());
        lemma_block_covers(wit_mem(j), run_args(s), word_of(b_readback()), 8, x);
    }
    assert(wit_stores(j) =~= ISet::<Addr>::empty()) by {
        assert forall|x: Addr| !(#[trigger] wit_stores(j).contains(x)) by {
            if wit_stores(j).contains(x) {
                let b = choose|b: nat| writes_at(j, b) && #[trigger] in_buf(x, b);
            }
        }
    }
    lemma_read_meets(wit_codec(), wit_sem(), wit_unit(s, 26));
}

/// The same, for the deployment's unit 26.
pub proof fn lemma_witness_deployment_read_meets(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        meets(contract_of(wit_d(g1, p), 1, 26), wit_sem(), wit_unit(s, 26)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, 26), wit_unit(s, 26)),
{
    lemma_witness_contract_of(g1, p, 1, 26);
    lemma_readback_contract();
    lemma_witness_read_meets(s);
}

} // verus!
