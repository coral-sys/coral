//! The rows of a read, counted: the element that a key names, the rows below another, and that they
//! lie in the tensor's box.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::backed::{Returned, fact_of_plan, target_of, view_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::runs_subs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::allocation_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::lemma_listed_read_source;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::paired::lemma_listed_reads_copied_block;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{OpenCtx, lemma_opened_outputs, opened_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{OpenedPlans, outputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::outputs::{exit_sized, outputs_sized};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_host_reads_kept, lemma_reads_all, lemma_slot_home,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::emitted_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{lemma_session_runs, session_runs};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::lemma_target_of_key;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::{lemma_buffer_word, table_word};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_exits::{dim0_plus_c, index_for, picked_index};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::PicksAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_param::param_term;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::{lemma_read_some, lemma_read_used};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_read_listed_terms, lemma_reads_named_at, listed, reads_named,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::{
    OutputFact, dense_rows, lemma_offset_value, names_batch_token, output_fact_ok,
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::dense_rows::{holds_bytes, lemma_dense_rows, row_pt};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, sources_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::finite_val;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    Args, BufferId, DimId, ItemKey, Mem, MemAssert, ParamId, Point, Var, eval_affine, eval_linear,
    in_box, point_ok, sum_strides, sum_terms, sum_words, target_id, var_val, view_footprint,
    view_scalar,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    Deployment, args_ok, buffer_bytes, invocation_exit, events_touch_own_devices, optimized_graph,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Emission, Run, element_backed, emission_backed, event_of, exit_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use super::{
    OutputProofInputs, emission_read_opaque, row_below, row_shown, rows_through, session_says,
    tensor_read,
};
#[cfg(verus_keep_ghost)]
use super::super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::super::steps::lines::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// The session's clauses and verified startup give `session_says`.
pub(super) proof fn lemma_session_says<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
    ensures
        session_says(
            OutputProofInputs {
                path: s.path.view(),
                session: s.session(),
                written: s.written(),
                run: w,
                last_collected: k,
            },
        ),
{
    let (p, h) = (s.path.view(), s.session());
    assert(s.run_holds(w));
    s.path.lemma_view_opened();
    lemma_session_runs(h, s.path.startup().served().pe(), w.d, w.r);
    assert(w.r.emitted == h.emitted && w.d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(path_holds(p, w.d, w.r) && emitted_right(h, w, s.reads.collected()) && names_right(
        h,
        w,
        p.lists.2.len(),
    ) && sources_right(h, w)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(written_right(s.written()) && numbers_right(s.reads, p, s.fault is Some) && copies_ok(
        p.opened.1.raw,
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert(k < p.next) by {
        reveal(numbers_right);
    }
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_listed_number(p.host, p.sides, p.lists, w.d);
    assert(k < w.r.invocations.len()) by {
        reveal(runs_subs);
    }
    assert(names_honest(p.sides.ran()) && sources_apart(p.sides.ran()) && sources_unwritten(
        w.d,
        w.r,
        p.sides.ran(),
    ) && works_fit(w.d, w.r, p.sides.ran())) by {
        reveal(sources_right);
    }
    assert(readout_facts(p.opened.1.raw) && events_touch_own_devices(w.d) && links_ok(
        optimized_graph(w.d),
        h.links,
    )) by {
        reveal(startup_facts);
        reveal(rule_checked);
    }
    reveal(session_says);
}

// ---------------------------------------------------------------- What verified startup and the
// path give
/// **The exit fact states the whole output**: its rows are as long as the output node, and without
/// a pick table it has a row for each batch token of the record, by a parameter that the plan has.
pub(super) proof fn lemma_output_whole<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
    f: OutputFact,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len(),
        o.spec_plans()[p].spec_plan_invocation_kind() is Tokens
            || o.spec_plans()[p].spec_plan_invocation_kind() is RunsStep,
        output_fact_ok(c.deployment, p as nat, c.leaves.0.output, f),
    ensures
        forall|id: ValueId|
            id.node == c.leaves.0.output ==> f.n == #[trigger] (optimized_graph(c.deployment).lens)(
                id,
            ),
        o.spec_plans()[p].spec_table_places().picks is None ==> {
            &&& c.deployment.plans[p].exit[f.exit as int]->Stores_view.bounds[0] == param_term(
                c.keys.parts.token_count_param as nat,
            )
            &&& c.deployment.plans[p].frame.params.contains_key(
                ParamId(c.keys.parts.token_count_param as nat),
            )
        },
{
    let (a, po) = (c.deployment.plans[p].exit[f.exit as int], o.spec_plans()[p]);
    assert(f.exit < c.deployment.plans[p].exit.len() && a is Stores && a->Stores_target.node
        == c.leaves.0.output && names_batch_token(a->Stores_target) && a->Stores_view.bounds[2]
        == lin_c(f.n as int)) by {
        reveal(output_fact_ok);
        reveal(dense_rows);
    }
    lemma_opened_outputs::<B, K>(o, c, k);
    assert(exit_sized(
        c.deployment,
        c.leaves.0,
        p as nat,
        outputs::rows_counted(
            po.spec_plan_invocation_kind(),
            po.spec_table_places().picks,
            c.keys.parts.token_count_param,
        ),
        a,
    )) by {
        reveal(outputs_sized);
    }
    reveal(exit_sized);
}

/// **The slot of a listed host read is the block that its unit names**, all of it inside the
/// block's buffer.
pub(crate) proof fn lemma_read_source<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r),
        runs_subs(r, p.lists.2),
        readout_facts(p.opened.1.raw) && copies_ok(p.opened.1.raw) && events_touch_own_devices(d)
            && p.opened.1.raw.den() == d,
        0 <= q < p.lists.1.len(),
    ensures
        ({
            let (x, st) = (p.lists.1[q], r.invocations[p.lists.1[q].at.step as int]);
            let b = event_of(d, r, x.at).reads[0];
            &&& x.src.len() > 0
            &&& forall|m: Mem| x.src.addrs() == #[trigger] view_footprint(m, st.args, b)
            &&& x.src.addrs().subset_of(
                buffer_bytes(st.args, d.plans[st.plan as int].frame, b.cells[0].buffer),
            )
        }),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_host_reads_kept(p, d);
    lemma_reads_all(p, d);
    let (s, l, o, c) = (p.sides, p.lists, p.opened.0, p.opened.1);
    let n = l.1[q].at.step as int;
    lemma_read_some(s, (l.0, l.1), q);
    assert(0 <= n < l.0.len()) by {
        assert(reads_named(s, l.0, l.1)) by {
            reveal(listed);
        }
        lemma_reads_named_at(s, l.0, l.1, q);
        let i = lemma_read_listed_terms(s, l.0, l.1[q]);
        lemma_listed_number(p.host, s, l, d);
    }
    assert(l.0[n].ws == p.lists.0[n].ws);
    lemma_listed_reads_copied_block::<B, K>(c, s, p.host, o, l, q);
    lemma_listed_read_source::<B, K>(c.raw, r, s, p.host, o, l, q);
}

/// **The slot of a listed host read is one whole home that was made at open.**
pub(super) proof fn lemma_read_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
) -> (l: int)
    requires
        path_state(p, d),
        0 <= q < p.lists.1.len(),
    ensures
        0 <= l < p.homes.at_open().len(),
        p.lists.1[q].src.addrs() == allocation_bytes(p.homes.at_open()[l]),
{
    lemma_state(p, d);
    let u = lemma_read_used(p.sides, (p.lists.0, p.lists.1), q);
    lemma_slot_home(p.opened.1.raw, p.lists.0, p.homes.at_open(), p.lists.1[q].src.addrs(), u)
}

// ---------------------------------------------------------------- Terms
/// `c + pt[0]`.
pub(super) proof fn lemma_dim0(args: Args, pt: Point, c: int)
    requires
        pt.len() > 0,
    ensures
        eval_linear(args, pt, dim0_plus_c(c)) == Some(c + pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = seq![(1int, Var::Dim(DimId(0)))];
    assert(ts[0] == (1int, Var::Dim(DimId(0))));
    assert(var_val(args, pt, ts[0].1) == Some(pt[0]));
    assert(1 * pt[0] == pt[0]);
}

/// The index that reads the pick table: its value is the table's entry for output `pt[0]`.
proof fn lemma_picked_index_at(m: Mem, args: Args, t: PicksAt, pt: Point)
    requires
        pt.len() > 0,
    ensures
        eval_affine(m, args, pt, index_for(Some(t))) == table_word(m, args, t.at, t.kind, pt[0]),
{
    reveal_with_fuel(sum_words, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    let a = picked_index(t);
    lemma_dim0(args, pt, t.at.at as int);
    lemma_buffer_word(
        m,
        args,
        pt,
        dim0_plus_c(t.at.at as int),
        BufferIx(t.at.buf),
        t.kind,
        t.at.at + pt[0],
    );
    assert(eval_linear(args, pt, a.linear) == Some(0int) && a.words.len() == 1 && a.words[0].0
        == 1);
}

/// The index without a pick table: its value is `pt[0]` itself.
proof fn lemma_own_index_at(m: Mem, args: Args, pt: Point)
    requires
        pt.len() > 0,
    ensures
        eval_affine(m, args, pt, index_for(None)) == Some(pt[0]),
{
    reveal_with_fuel(sum_words, 1);
    lemma_dim0(args, pt, 0);
}

/// The index of an exit fact that names batch tokens, at a point of output `pt[0]`: the pick
/// table's entry, or `pt[0]` itself.
pub(super) proof fn lemma_index_at(m: Mem, args: Args, picks: Option<PicksAt>, pt: Point)
    requires
        pt.len() > 0,
    ensures
        eval_affine(m, args, pt, index_for(picks)) == match picks {
            Some(t) => table_word(m, args, t.at, t.kind, pt[0]),
            None => Some(pt[0]),
        },
{
    match picks {
        Some(t) => lemma_picked_index_at(m, args, t, pt),
        None => lemma_own_index_at(m, args, pt),
    }
}

/// A bound that is one parameter, or a constant.
pub(super) proof fn lemma_bound_at(args: Args, pt: Point, p: nat, c: int)
    ensures
        args.ints.contains_key(ParamId(p)) ==> eval_linear(args, pt, param_term(p)) == Some(
            args.ints[ParamId(p)],
        ),
        eval_linear(args, pt, lin_c(c)) == Some(c),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = param_term(p).terms;
    assert(ts.len() == 1 && ts[0] == (1int, Var::Param(ParamId(p))));
    if args.ints.contains_key(ParamId(p)) {
        assert(var_val(args, pt, ts[0].1) == Some(args.ints[ParamId(p)]));
        assert(1 * args.ints[ParamId(p)] == args.ints[ParamId(p)]);
    }
}

/// The first `i + 1` rows are a tensor of the same form, and its last row is row `i` of `t`.
pub(super) proof fn lemma_rows_through(t: TensorDataV, i: int)
    requires
        t.codec is Int && t.shape.len() == 2 && t.wf(),
        0 <= i < t.shape[0],
    ensures
        rows_through(t, i).codec == t.codec && rows_through(t, i).shape == seq![
            (i + 1) as nat,
            t.shape[1],
        ] && rows_through(t, i).wf(),
        rows_through(t, i).row(i) == t.row(i),
        rows_through(t, i).bytes.len() <= t.bytes.len(),
        rows_through(t, i).bytes == t.bytes.subrange(0, rows_through(t, i).bytes.len() as int),
{
    reveal(rows_through);
    let t1 = rows_through(t, i);
    let (w, n, s) = (t.cell_width() as int, t.shape[1] as int, t.shape[0] as int);
    let a = n * w;
    lemma_count(t.shape);
    lemma_count(t1.shape);
    assert(t.bytes.len() == s * a) by {
        lemma_mul_is_associative(s, n, w);
    }
    assert(0 <= a && 0 <= i * a && (i + 1) * a <= s * a && (i + 1) * a == i * a + a) by {
        lemma_mul_nonnegative(n, w);
        lemma_mul_nonnegative(i, a);
        lemma_mul_inequality(i + 1, s, a);
        lemma_mul_is_distributive_add_other_way(a, i, 1);
    }
    assert(t1.bytes.len() == (i + 1) * a);
    assert((i + 1) * a == ((i + 1) * n) * w) by {
        lemma_mul_is_associative(i + 1, n, w);
    }
    assert((s * a) / s == a && ((i + 1) * a) / (i + 1) == a) by {
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(a, s);
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(a, i + 1);
        vstd::arithmetic::mul::lemma_mul_is_commutative(a, s);
        vstd::arithmetic::mul::lemma_mul_is_commutative(a, i + 1);
    }
    assert(t1.row(i).shape =~= t.row(i).shape);
    assert(t1.row(i).bytes =~= t.row(i).bytes);
}

/// The elements of a two-axis shape.
pub(super) proof fn lemma_count(s: Seq<nat>)
    requires
        s.len() == 2,
    ensures
        coral_spec::model::value::numel(s) == s[0] * s[1],
{
    reveal_with_fuel(coral_spec::model::value::numel, 3);
    assert(s.drop_last().last() == s[0] && s.last() == s[1]);
    assert(s.drop_last().drop_last().len() == 0);
    assert(1 * s[0] == s[0]);
}

/// Every row up to `i` lies in the exit fact's box.
pub(super) proof fn lemma_rows_boxed(d: Deployment, r: Run, k: int, f: OutputFact, i: int)
    requires
        row_below(d, r, k, f, i),
        dense_rows(
            view_of(d, r, k, f),
            BufferId(f.buffer as nat),
            f.at as nat,
            f.n as nat,
            f.width as nat,
        ),
    ensures
        ({
            let v = view_of(d, r, k, f);
            forall|j: int, e: int|
                0 <= j <= i && 0 <= e < f.n ==> #[trigger] in_box(
                    r.invocations[k].args,
                    row_pt(j, e),
                    v.rank,
                    v.bounds,
                )
        }),
{
    let (v, args) = (view_of(d, r, k, f), r.invocations[k].args);
    assert(v.rank == 3 && v.bounds.len() == 3 && v.bounds[1] == lin_c(1) && v.bounds[2] == lin_c(
        f.n as int,
    )) by {
        reveal(dense_rows);
    }
    assert forall|j: int, e: int| 0 <= j <= i && 0 <= e < f.n implies #[trigger] in_box(
        args,
        row_pt(j, e),
        v.rank,
        v.bounds,
    ) by {
        let pt = row_pt(j, e);
        lemma_bound_at(args, pt, 0, 1);
        lemma_bound_at(args, pt, 0, f.n as int);
        assert(eval_linear(args, pt, v.bounds[0]) matches Some(c) && i < c);
    }
}

/// `tensor_read` holds of the rows as they came back, cut after the output's own.
pub(super) proof fn lemma_tensor_cut(cx: CodecEnv, d: Deployment, r: Run, e: Emission, o: Returned)
    requires
        fact_of_plan(cx, d, r, e.invocation as int, e.value.node, o),
        e.via == o.output_fact.exit,
        0 <= o.output_index < o.tensor.shape[0],
        o.tensor.row(o.output_index).meaning(cx) == Some(e.out),
    ensures
        tensor_read(cx, d, r, e, Returned { tensor: rows_through(o.tensor, o.output_index), ..o }),
{
    lemma_rows_through(o.tensor, o.output_index);
    reveal(tensor_read);
}

/// **An output that came back is the value of the step that its key names**, in a batch record and
/// in a record of one request.
pub(super) proof fn lemma_backed_by_key(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    e: Emission,
    o: Returned,
    row: int,
)
    requires
        0 <= e.invocation < r.invocations.len(),
        tensor_read(cx, d, r, e, o),
        args_ok(
            d,
            r.invocations[e.invocation as int].plan,
            r.invocations[e.invocation as int].args,
        ),
        row_shown(d, r, e.invocation as int, o.output_fact, o.output_index, e.value.step, row),
        holds_bytes(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            BufferId(o.output_fact.buffer as nat),
            o.output_fact.at as nat,
            o.tensor.bytes,
        ),
        o.output_fact.n == (optimized_graph(d).lens)(e.value),
        e.value.step.0 < r.step_graph.steps.len(),
        optimized_graph(d).outputs.contains_key(r.step_graph.steps[e.value.step.0 as int].stage),
        optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage] == seq![
            e.value.node,
        ],
        emission_read_opaque(d, r, e, view_of(d, r, e.invocation as int, o.output_fact)),
    ensures
        emission_backed(cx, d, r, e),
{
    reveal(tensor_read);
    let (t, f, i, k) = (o.tensor, o.output_fact, o.output_index, e.invocation as int);
    let st = r.invocations[k];
    let m = invocation_exit(st);
    let (v, x) = (view_of(d, r, k, f), target_of(d, r, k, f));
    reveal(output_fact_ok);
    assert(exit_of(d, r, k)[f.exit as int] == (MemAssert::Stores { view: v, target: x }));
    assert(row_below(d, r, k, f, i)) by {
        reveal(row_shown);
    }
    lemma_rows_boxed(d, r, k, f, i);
    assert(f.n > 0 && v.guards.len() == 0) by {
        reveal(dense_rows);
    }
    assert forall|j: int, el: int| 0 <= j < t.shape[0] && 0 <= el < t.shape[1] implies eval_linear(
        st.args,
        #[trigger] row_pt(j, el),
        v.cells[0].offset.linear,
    ) is Some by {
        lemma_offset_value(d, st.plan, e.value.node, f, st.args, row_pt(j, el));
    }
    lemma_dense_rows(cx, m, st.args, v, BufferId(f.buffer as nat), f.at as nat, t);
    assert(e.out == Seq::new(
        f.n as nat,
        |j: int| finite_val(view_scalar(cx, m, st.args, v, row_pt(i, j))),
    ));
    assert(st.steps.contains(e.value.step)) by {
        reveal(row_shown);
    }
    let named = row;
    assert forall|el: int| 0 <= el < e.out.len() implies #[trigger] element_backed(
        cx,
        st,
        v,
        x,
        e,
        el,
    ) by {
        assert(in_box(st.args, row_pt(i, el), v.rank, v.bounds));
        assert(view_scalar(cx, m, st.args, v, row_pt(i, el)) matches Some(Scalar::Finite(_)));
        lemma_element_by_key(cx, d, r, e, f, (i, named, el));
    }
    assert(optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage][0]
        == e.value.node);
    reveal(emission_read_opaque);
}

/// Element `el` of the output is what the exit fact states of the step that the key names.
pub(super) proof fn lemma_element_by_key(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    e: Emission,
    f: OutputFact,
    at: (int, int, int),
)
    requires
        0 <= e.invocation < r.invocations.len(),
        row_shown(d, r, e.invocation as int, f, at.0, e.value.step, at.1),
        names_batch_token(target_of(d, r, e.invocation as int, f)) && target_of(
            d,
            r,
            e.invocation as int,
            f,
        ).node == e.value.node,
        view_of(d, r, e.invocation as int, f).guards.len() == 0,
        0 <= at.2 < e.out.len(),
        ({
            let (st, v) = (
                r.invocations[e.invocation as int],
                view_of(d, r, e.invocation as int, f),
            );
            &&& in_box(st.args, row_pt(at.0, at.2), v.rank, v.bounds)
            &&& view_scalar(cx, invocation_exit(st), st.args, v, row_pt(at.0, at.2)) == Some(
                Scalar::Finite(e.out[at.2]),
            )
        }),
    ensures
        element_backed(
            cx,
            r.invocations[e.invocation as int],
            view_of(d, r, e.invocation as int, f),
            target_of(d, r, e.invocation as int, f),
            e,
            at.2,
        ),
{
    let (i, row, el) = at;
    let (k, pt) = (e.invocation as int, row_pt(i, el));
    let st = r.invocations[k];
    lemma_target_at(d, r, e, f, (i, row), el);
    assert(point_ok(invocation_exit(st), st.args, view_of(d, r, k, f), pt));
    lemma_backed_at(cx, d, r, e, f, el, pt);
}

/// The target of fact `f` at element `el` of output `i` names element `el` of the emitted value:
/// its group is that of batch tokens, and its index is the key of the step that `row_shown` names.
proof fn lemma_target_at(d: Deployment, r: Run, e: Emission, f: OutputFact, at: (int, int), el: int)
    requires
        0 <= e.invocation < r.invocations.len(),
        row_shown(d, r, e.invocation as int, f, at.0, e.value.step, at.1),
        names_batch_token(target_of(d, r, e.invocation as int, f)) && target_of(
            d,
            r,
            e.invocation as int,
            f,
        ).node == e.value.node,
    ensures
        ({
            let st = r.invocations[e.invocation as int];
            target_id(
                invocation_exit(st),
                st.args,
                st.names,
                target_of(d, r, e.invocation as int, f),
                row_pt(at.0, el),
            ) == Some((e.value, el))
        }),
{
    let k = e.invocation as int;
    let st = r.invocations[k];
    let (m, x, pt) = (invocation_exit(st), target_of(d, r, k, f), row_pt(at.0, el));
    let key = ItemKey { group: -2, index: at.1 };
    lemma_shown_key(d, r, k, f, (at.0, e.value.step, at.1), el);
    lemma_token_group(d, r, k, f, pt);
    lemma_target_of_key(m, st.args, st.names, x, pt, key);
}

/// Point `pt` is a witness of `element_backed`.
proof fn lemma_backed_at(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    e: Emission,
    f: OutputFact,
    el: int,
    pt: Point,
)
    requires
        0 <= e.invocation < r.invocations.len(),
        ({
            let (st, v, x) = (
                r.invocations[e.invocation as int],
                view_of(d, r, e.invocation as int, f),
                target_of(d, r, e.invocation as int, f),
            );
            &&& point_ok(invocation_exit(st), st.args, v, pt)
            &&& target_id(invocation_exit(st), st.args, st.names, x, pt) == Some((e.value, el))
            &&& view_scalar(cx, invocation_exit(st), st.args, v, pt) == Some(
                Scalar::Finite(e.out[el]),
            )
        }),
    ensures
        element_backed(
            cx,
            r.invocations[e.invocation as int],
            view_of(d, r, e.invocation as int, f),
            target_of(d, r, e.invocation as int, f),
            e,
            el,
        ),
{
    reveal(element_backed);
}

/// What `row_shown` says of the record's names and of its index at element `el` of output `i`.
proof fn lemma_shown_key(
    d: Deployment,
    r: Run,
    k: int,
    f: OutputFact,
    shown: (int, StepId, int),
    el: int,
)
    requires
        row_shown(d, r, k, f, shown.0, shown.1, shown.2),
    ensures
        ({
            let (st, key) = (r.invocations[k], ItemKey { group: -2, index: shown.2 });
            &&& st.names.contains_key(key) && st.names[key] == shown.1
            &&& eval_affine(
                invocation_exit(st),
                st.args,
                row_pt(shown.0, el),
                target_of(d, r, k, f).index,
            ) == Some(shown.2)
        }),
{
    reveal(row_shown);
}

/// The group of a batch-token target is -2 at every point.
proof fn lemma_token_group(d: Deployment, r: Run, k: int, f: OutputFact, pt: Point)
    requires
        names_batch_token(target_of(d, r, k, f)),
    ensures
        eval_affine(
            invocation_exit(r.invocations[k]),
            r.invocations[k].args,
            pt,
            target_of(d, r, k, f).group,
        ) == Some(-2int),
{
    lemma_bound_at(r.invocations[k].args, pt, 0, -2);
    reveal_with_fuel(sum_words, 1);
}

} // verus!
