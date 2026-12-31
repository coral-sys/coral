//! **An output that the GPUs keep for the next record has its source** (`lemma_kept_entry`): for
//! each point of an entry fact about kept outputs, the last record before it whose plan writes them
//! left the value, by its exit fact about the same cells.
//!
//! The list by which the reader names the outputs is that record's own picks, so there is such a
//! record if the list has an entry (`kept_sourced::lemma_last_keeper`).
//!
//! That record's plan computes the output, so it leaves it where the reader's fact reads it, under
//! its own steps' names (`lemma_writer_fact`). The buffer has one home in every plan
//! (`lemma_one_home`), and no plan between the two writes there
//! (`kept_sourced::lemma_picks_untouched`).
//!
//! Both facts name entry `i` by one step (`lemma_names_one`): `(-4, i)` in the reader, and in the
//! writer the last batch token of the `i`-th batched request that emits. Both count as many
//! entries: the reader's box by the length of the list, the writer's by the batched requests that
//! emit (`lemma_box`).
#[cfg(verus_keep_ghost)]
use {
    super::last_picks::{lemma_entry_tied, lemma_picked_len},
    super::kept_outputs_run::*,
    super::kept_sourced::{lemma_last_keeper, lemma_picks_untouched},
    super::names::{step_across::batch_over, SubmittedAs},
    super::buffer_part_sources::entry_data,
    super::sources::{one_place, output_tied, outputs_kept},
    super::weights_sourced::{
        fixed_agree, lemma_fact_stays, lemma_fixed_agree, lemma_linear_one, weights_ready,
        RunUpToInvocation,
    },
    coral_runtime_table_checks::batch::Batch,
    coral_runtime_table_checks::frame_names::frame_names,
    coral_runtime_table_checks::staged_facts::record_exits::placed_plain,
    coral_runtime_table_checks::staged_facts::record_picks::{
        output_count_before, gives, lemma_nth_output, output_token,
    },
    coral_runtime_table_checks::staged_facts::rows_param::param_term,
    coral_plan_ir::data::*,
    coral_plan_dataflow::kept_picks::*,
    coral_plan_dataflow::kept_stated::same_cells,
    coral_plan_dataflow::kept_whole::{linear_of_point, off_host, term_of_point},
    coral_plan_units::key_forms::{is_const, is_var, KeyParts},
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::unfinished_physical,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- One record
/// Finished record `m` runs a plan of the deployment, its arguments fit it, and its facts are the
/// plan's data.
proof fn lemma_record(dx: DeploymentData, w: RunUpToInvocation, m: int)
    requires
        weights_ready(dx, w) && 0 <= m <= w.last_record,
    ensures
        w.r.invocations[m].plan < dx.plans@.len()
            && dx.den().plans[w.r.invocations[m].plan as int].frame
            == dx.plans@[w.r.invocations[m].plan as int].frame.den(),
        args_ok(dx.den(), w.r.invocations[m].plan, w.r.invocations[m].args),
        entry_of(dx.den(), w.r, m).len() == dx.plans@[w.r.invocations[m].plan as int].entry@.len(),
        exit_of(dx.den(), w.r, m).len() == dx.plans@[w.r.invocations[m].plan as int].exit@.len(),
        forall|e: int|
            0 <= e < entry_of(dx.den(), w.r, m).len() ==> #[trigger] entry_of(dx.den(), w.r, m)[e]
                == entry_data(dx, w.r, m, e).den(),
        forall|y: int|
            0 <= y < exit_of(dx.den(), w.r, m).len() ==> #[trigger] exit_of(dx.den(), w.r, m)[y]
                == dx.plans@[w.r.invocations[m].plan as int].exit@[y].den(),
{
    let p = w.r.invocations[m].plan as int;
    assert(invocation_args_ok(dx.den(), w.r.invocations[m])) by {
        reveal(weights_ready);
        reveal(unfinished_physical);
    }
    assert(dx.den().plans[p] == dx.plans@[p].den());
    reveal(PlanData::den);
}

/// A bound that counts parameter `c` of record `m`'s plan is that parameter's term, and the
/// record's arguments have it.
proof fn lemma_counted(dx: DeploymentData, w: RunUpToInvocation, m: int, bound: Linear, c: u64)
    requires
        weights_ready(dx, w) && 0 <= m <= w.last_record,
        counts_param(
            bound,
            c as nat,
            dx.plans@[w.r.invocations[m].plan as int].frame.params@.len(),
        ),
    ensures
        bound == param_term(c as nat) && w.r.invocations[m].args.ints.contains_key(
            ParamId(c as nat),
        ),
{
    let f = dx.plans@[w.r.invocations[m].plan as int].frame;
    lemma_record(dx, w, m);
    assert(f.den().params.contains_key(ParamId(c as nat))) by {
        reveal(FrameData::den);
    }
    assert(bound.terms =~= param_term(c as nat).terms && bound.stride_terms =~= param_term(
        c as nat,
    ).stride_terms);
}

/// **A record that reads the kept outputs counts them by the parameter `prev`**, as many as the
/// list has, and names them by the list.
proof fn lemma_reader(dx: DeploymentData, w: RunUpToInvocation, x: KeptOutputsRun, at: (int, int))
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
    ensures
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. }
            && view.bounds.len() > 0 && view.bounds[0] == param_term(x.key_params.prev as nat),
        w.r.invocations[at.0].args.ints.contains_key(ParamId(x.key_params.prev as nat))
            && w.r.invocations[at.0].args.ints[ParamId(x.key_params.prev as nat)] == x.before(
            at.0,
        ).len(),
        x.kinds[at.0] matches SubmittedAs::Tokens(b) && batch_over(
            w.r.invocations[at.0].names,
            b,
            frame_names(b.den(), StepId(0)),
            x.before(at.0),
        ),
{
    let q = w.r.invocations[at.0].plan as int;
    assert(reader_counts(w.r, x, at.0) && kept_named(w.r, x, at.0)) by {
        reveal(kept_records_match);
    }
    reveal(reader_counts);
    lemma_record(dx, w, at.0);
    lemma_followed(dx, x.key_params, q, at.1, q);
    reveal(pick_form);
    lemma_counted(
        dx,
        w,
        at.0,
        entry_data(dx, w.r, at.0, at.1).den()->Stores_view.bounds[0],
        x.key_params.prev,
    );
}

/// The entry fact's cells lie at fixed places: no word names one.
proof fn lemma_pick_plain(d: Deployment, v: coral_spec::execution::memory::View)
    requires
        cells_fixed(d, v.cells, v.rank),
    ensures
        placed_plain(v),
{
    reveal(cells_fixed);
    reveal(placed_plain);
    assert forall|c: int| 0 <= c < v.cells.len() implies (#[trigger] v.cells[c]).offset.words.len()
        == 0 by {
        assert(term_of_point(d, v.cells[c].offset, v.rank));
    }
}

/// The writer's exit fact is about the same cells, so no word names their place in it either.
proof fn lemma_same_plain(a1: MemAssert, a0: MemAssert)
    requires
        same_cells(a1, a0),
        a1 matches MemAssert::Stores { view, .. } && placed_plain(view),
    ensures
        a0 matches MemAssert::Stores { view, .. } && placed_plain(view),
{
    reveal(placed_plain);
}

/// **At output `i` of record `m`, exit fact `y` about the record's own batch tokens has the batch
/// token of that output**, which is output `o.1` of batched request `o.0`.
proof fn lemma_writer(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    m: int,
    y: int,
    b: Batch,
    pt: Point,
) -> (o: (int, int))
    requires
        weights_ready(dx, w) && kept_records_match(dx, w.r, x, w.last_record),
        0 <= m <= w.last_record && x.kinds[m] == SubmittedAs::Tokens(b),
        0 <= y < exit_of(dx.den(), w.r, m).len(),
        exit_of(dx.den(), w.r, m)[y] matches MemAssert::Stores { view, target } && is_const(
            target.group,
            -2,
        ) && placed_plain(view),
        pt.len() > 0 && 0 <= pt[0] < b.output_steps_before(b.requests@.len() as int).len(),
    ensures
        b.wf() && batch_over(
            w.r.invocations[m].names,
            b,
            frame_names(b.den(), StepId(0)),
            x.before(m),
        ),
        gives(b, o.0, o.1) && output_count_before(b, o.0) + o.1 == pt[0],
        exit_of(dx.den(), w.r, m)[y] matches MemAssert::Stores { target, .. } && eval_affine(
            invocation_exit(w.r.invocations[m]),
            w.r.invocations[m].args,
            pt,
            target.index,
        ) == Some(output_token(b, o.0, o.1)),
{
    let d = dx.den();
    assert(kept_named(w.r, x, m) && writer_says(d, w.r, x, m)) by {
        reveal(kept_records_match);
    }
    lemma_picked_len(b, b.requests@.len() as int);
    let o = lemma_nth_output(b, pt[0], b.requests@.len() as int);
    assert(index_says(d, w.r, m, y, b, o, pt)) by {
        reveal(writer_says);
    }
    o
}

/// The writer's exit fact `y`, whose names come from a table, counts the parameter `picks`, which
/// is the number of outputs of record `m`.
proof fn lemma_counts_picks(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    m: int,
    b: Batch,
    bound: Linear,
)
    requires
        weights_ready(dx, w) && kept_records_match(dx, w.r, x, w.last_record),
        0 <= m <= w.last_record && x.kinds[m] == SubmittedAs::Tokens(b),
        counts_param(
            bound,
            x.key_params.picks as nat,
            dx.plans@[w.r.invocations[m].plan as int].frame.params@.len(),
        ),
    ensures
        counts_emitting(w.r, m, b, bound, x.key_params.picks),
{
    lemma_counted(dx, w, m, bound, x.key_params.picks);
    assert(kept_named(w.r, x, m) && writer_says(dx.den(), w.r, x, m)) by {
        reveal(kept_records_match);
    }
    reveal(writer_says);
}

/// Exit fact `y`, which names output `i` by batch token `i`, counts the parameter `rows`: each
/// batch token of record `m` gives one output.
proof fn lemma_counts_rows(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    m: int,
    y: int,
    b: Batch,
    bound: Linear,
)
    requires
        weights_ready(dx, w) && kept_records_match(dx, w.r, x, w.last_record),
        0 <= m <= w.last_record && x.kinds[m] == SubmittedAs::Tokens(b),
        0 <= y < exit_of(dx.den(), w.r, m).len(),
        exit_of(dx.den(), w.r, m)[y] matches MemAssert::Stores { view, target } && is_const(
            target.group,
            -2,
        ) && placed_plain(view) && is_var(target.index, Var::Dim(DimId(0))),
        counts_param(
            bound,
            x.key_params.token_count_param as nat,
            dx.plans@[w.r.invocations[m].plan as int].frame.params@.len(),
        ),
    ensures
        counts_emitting(w.r, m, b, bound, x.key_params.token_count_param),
{
    lemma_counted(dx, w, m, bound, x.key_params.token_count_param);
    assert(kept_named(w.r, x, m) && writer_says(dx.den(), w.r, x, m)) by {
        reveal(kept_records_match);
    }
    reveal(writer_says);
}

/// The bound is parameter `c`, whose value for record `m` is the number of its outputs.
spec fn counts_emitting(r: Run, m: int, b: Batch, bound: Linear, c: u64) -> bool {
    bound == param_term(c as nat) && r.invocations[m].args.ints.contains_key(ParamId(c as nat))
        && r.invocations[m].args.ints[ParamId(c as nat)] == output_count_before(
        b,
        b.requests@.len() as int,
    )
}

/// **The writer's fact counts its entries by the record's own outputs**: by its picks if a table
/// names them, and by its batch tokens if each of them gives one.
proof fn lemma_writer_counts(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    m: int,
    y: int,
    b: Batch,
    a: MemAssert,
) -> (c: u64)
    requires
        weights_ready(dx, w) && kept_records_match(dx, w.r, x, w.last_record),
        0 <= m <= w.last_record && x.kinds[m] == SubmittedAs::Tokens(b),
        0 <= y < dx.plans@[w.r.invocations[m].plan as int].exit@.len(),
        leaves_pick(
            a,
            dx.plans@[w.r.invocations[m].plan as int].exit@[y].den(),
            x.key_params,
            dx.plans@[w.r.invocations[m].plan as int].frame.params@.len(),
        ),
        a matches MemAssert::Stores { view, .. } && placed_plain(view),
    ensures
        dx.plans@[w.r.invocations[m].plan as int].exit@[y].den() matches MemAssert::Stores {
            view,
            ..
        } && view.bounds.len() > 0 && counts_emitting(w.r, m, b, view.bounds[0], c),
{
    lemma_record(dx, w, m);
    let a0 = dx.plans@[w.r.invocations[m].plan as int].exit@[y].den();
    assert(exit_of(dx.den(), w.r, m)[y] == a0);
    reveal(leaves_pick);
    lemma_same_plain(a, a0);
    let bound = a0->Stores_view.bounds[0];
    if is_var(a0->Stores_target.index, Var::Dim(DimId(0))) && counts_param(
        bound,
        x.key_params.token_count_param as nat,
        dx.plans@[w.r.invocations[m].plan as int].frame.params@.len(),
    ) {
        lemma_counts_rows(dx, w, x, m, y, b, bound);
        x.key_params.token_count_param
    } else {
        lemma_counts_picks(dx, w, x, m, b, bound);
        x.key_params.picks
    }
}

// ---------------------------------------------------------------- One point, both records
/// A parameter's term is its value.
proof fn lemma_param_value(args: Args, pt: Point, p: nat)
    requires
        args.ints.contains_key(ParamId(p)),
    ensures
        eval_linear(args, pt, param_term(p)) == Some(args.ints[ParamId(p)]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(param_term(p).terms[0] == (1int, Var::Param(ParamId(p))));
}

/// **A point in the reader's box is in the writer's**: the first bounds are parameters `p.0` and
/// `p.1` with one value, the others are the same and fixed.
proof fn lemma_box(
    d: Deployment,
    bs: (Seq<Linear>, Seq<Linear>),
    args: (Args, Args),
    p: (u64, u64),
    rank: nat,
    pt: Point,
)
    requires
        fixed_agree(d, args.0, args.1),
        bounds_fixed(d, bs.0, rank) && same_bounds_after_first(bs.0, bs.1) && bs.0.len() > 0,
        bs.0[0] == param_term(p.0 as nat) && bs.1[0] == param_term(p.1 as nat),
        args.0.ints.contains_key(ParamId(p.0 as nat)) && args.1.ints.contains_key(
            ParamId(p.1 as nat),
        ),
        args.0.ints[ParamId(p.0 as nat)] == args.1.ints[ParamId(p.1 as nat)],
        in_box(args.0, pt, rank, bs.0),
    ensures
        in_box(args.1, pt, rank, bs.1),
        pt.len() > 0 && 0 <= pt[0] < args.0.ints[ParamId(p.0 as nat)],
{
    lemma_param_value(args.0, pt, p.0 as nat);
    lemma_param_value(args.1, pt, p.1 as nat);
    reveal(same_bounds_after_first);
    assert(eval_linear(args.0, pt, bs.0[0]) is Some);
    assert forall|i: int|
        #![trigger eval_linear(args.1, pt, bs.1[i])]
        0 <= i < rank implies match eval_linear(args.1, pt, bs.1[i]) {
        Some(n) => 0 <= pt[i] < n,
        None => false,
    } by {
        assert(eval_linear(args.0, pt, bs.0[i]) is Some);
        if i > 0 {
            assert(linear_of_point(d, bs.0[i], rank)) by {
                reveal(bounds_fixed);
            }
            lemma_linear_one(d, bs.0[i], args.0, args.1, pt);
        }
    }
}

/// The element that both facts name is one number, whatever the two memories.
proof fn lemma_element(d: Deployment, a: Affine, r1: (Mem, Args), r0: (Mem, Args), pt: Point)
    requires
        term_of_point(d, a, pt.len()),
        fixed_agree(d, r1.1, r0.1),
    ensures
        eval_affine(r1.0, r1.1, pt, a) is Some && eval_affine(r1.0, r1.1, pt, a) == eval_affine(
            r0.0,
            r0.1,
            pt,
            a,
        ),
{
    lemma_linear_one(d, a.linear, r1.1, r0.1, pt);
    reveal_with_fuel(sum_words, 1);
}

/// The form of an entry fact about kept outputs (`pick_form`), and what each plan does to those
/// outputs.
proof fn lemma_followed(dx: DeploymentData, n: KeyParts, q: int, e: int, p: int)
    requires
        picks_followed(dx, n),
        0 <= q < dx.plans@.len() && 0 <= e < dx.plans@[q].entry@.len() && 0 <= p < dx.plans@.len(),
        kept_pick(dx.plans@[q].entry@[e].den()),
    ensures
        pick_form(dx, n, q, dx.plans@[q].entry@[e]),
        pick_kept_by(dx, n, p, dx.plans@[q].entry@[e]),
        keeps_outputs(dx, p) ==> computes_value(dx, p, dx.plans@[q].entry@[e]),
{
    reveal(picks_followed);
    assert(pick_followed(dx, n, q, e) && computes_all_kept_or_none(dx, p));
    reveal(pick_followed);
    reveal(computes_all_kept_or_none);
    assert(kept_at(dx, q, e)) by {
        reveal(kept_at);
    }
}

/// **Both facts name entry `pt[0]` by one step.** `b`: the writer's batch. `y`: its exit fact about
/// the reader's cells.
pub(crate) proof fn lemma_names_one(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
    jy: (int, int),
    b: Batch,
    pt: Point,
)
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 <= jy.0 < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
        x.kinds[jy.0] == SubmittedAs::Tokens(b) && x.before(at.0) == b.output_steps_before(
            b.requests@.len() as int,
        ),
        0 <= jy.1 < dx.plans@[w.r.invocations[jy.0].plan as int].exit@.len(),
        leaves_pick(
            entry_data(dx, w.r, at.0, at.1).den(),
            dx.plans@[w.r.invocations[jy.0].plan as int].exit@[jy.1].den(),
            x.key_params,
            dx.plans@[w.r.invocations[jy.0].plan as int].frame.params@.len(),
        ),
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && in_box(
            w.r.invocations[at.0].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        ({
            let (sk, sj) = (w.r.invocations[at.0], w.r.invocations[jy.0]);
            &&& exit_of(dx.den(), w.r, jy.0)[jy.1] matches MemAssert::Stores {
                view: v0,
                target: t0,
            } && entry_of(dx.den(), w.r, at.0)[at.1] matches MemAssert::Stores { target: t1, .. }
                && {
                // The writer's box has the point, since it counts as many outputs as the reader's.
                &&& in_box(sj.args, pt, v0.rank, v0.bounds) && target_id(
                    invocation_exit(sj),
                    sj.args,
                    sj.names,
                    t0,
                    pt,
                ) is Some
                &&& target_id(invocation_entry(sk), sk.args, sk.names, t1, pt) == target_id(
                    invocation_exit(sj),
                    sj.args,
                    sj.names,
                    t0,
                    pt,
                )
            }
        }),
{
    let d = dx.den();
    let (sk, sj) = (w.r.invocations[at.0], w.r.invocations[jy.0]);
    let (a1, a0) = (
        entry_data(dx, w.r, at.0, at.1).den(),
        dx.plans@[sj.plan as int].exit@[jy.1].den(),
    );
    lemma_record(dx, w, at.0);
    lemma_record(dx, w, jy.0);
    lemma_fixed_agree(d, sk.plan, sk.args, sj.plan, sj.args);
    lemma_followed(dx, x.key_params, sk.plan as int, at.1, sj.plan as int);
    lemma_reader(dx, w, x, at);
    let own = x.kinds[at.0]->Tokens_0;
    lemma_picked_len(b, b.requests@.len() as int);
    assert(same_cells(a1, a0) && (a1 matches MemAssert::Stores { view, .. } && cells_fixed(
        d,
        view.cells,
        view.rank,
    ))) by {
        reveal(leaves_pick);
        reveal(pick_form);
    }
    lemma_pick_plain(d, a1->Stores_view);
    lemma_same_plain(a1, a0);
    let c = lemma_writer_counts(dx, w, x, jy.0, jy.1, b, a1);
    if let (
        MemAssert::Stores { view: v1, target: t1 },
        MemAssert::Stores { view: v0, target: t0 },
    ) = (a1, a0) {
        assert(is_const(t0.group, -2) && v0.rank == v1.rank && same_bounds_after_first(
            v1.bounds,
            v0.bounds,
        ) && t1.node == t0.node && t1.element == t0.element) by {
            reveal(leaves_pick);
        }
        assert(is_var(t1.index, Var::Dim(DimId(0))) && term_of_point(d, t1.element, v1.rank)
            && bounds_fixed(d, v1.bounds, v1.rank)) by {
            reveal(pick_form);
        }
        lemma_box(
            d,
            (v1.bounds, v0.bounds),
            (sk.args, sj.args),
            (x.key_params.prev, c),
            v1.rank,
            pt,
        );
        lemma_element(
            d,
            t1.element,
            (invocation_entry(sk), sk.args),
            (invocation_exit(sj), sj.args),
            pt,
        );
        let o = lemma_writer(dx, w, x, jy.0, jy.1, b, pt);
        lemma_entry_tied(
            (own, b),
            (sk.names, sj.names),
            x.before(jy.0),
            (invocation_entry(sk), sk.args, t1),
            (invocation_exit(sj), sj.args, t0),
            pt,
            o,
        );
    } else {
        reveal(leaves_pick);
    }
}

// ---------------------------------------------------------------- The source
/// **The last record that wrote the kept outputs left what the reader's fact reads**: the reader's
/// list was made of that record's picks.
proof fn lemma_writer_fact(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
) -> (jy: (int, int))
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
        x.before(at.0).len() > 0,
    ensures
        0 <= jy.0 < at.0 && forall|i: int| jy.0 < i < at.0 ==> !#[trigger] (x.keeps)(i),
        x.kinds[jy.0] matches SubmittedAs::Tokens(b) && x.before(at.0) == b.output_steps_before(
            b.requests@.len() as int,
        ),
        0 <= jy.1 < dx.plans@[w.r.invocations[jy.0].plan as int].exit@.len(),
        leaves_pick(
            entry_data(dx, w.r, at.0, at.1).den(),
            dx.plans@[w.r.invocations[jy.0].plan as int].exit@[jy.1].den(),
            x.key_params,
            dx.plans@[w.r.invocations[jy.0].plan as int].frame.params@.len(),
        ),
{
    let j = lemma_last_keeper(x, at.0);
    let p = w.r.invocations[j].plan as int;
    let a = entry_data(dx, w.r, at.0, at.1);
    lemma_record(dx, w, at.0);
    lemma_record(dx, w, j);
    lemma_followed(dx, x.key_params, w.r.invocations[at.0].plan as int, at.1, p);
    assert((x.keeps)(j) == keeps_outputs(dx, p)) by {
        reveal(kept_records_match);
    }
    assert(pick_left(dx, x.key_params, p, a)) by {
        reveal(pick_kept_by);
    }
    reveal(pick_left);
    let y = choose|y: int|
        0 <= y < dx.plans@[p].exit@.len() && leaves_pick(
            a.den(),
            #[trigger] dx.plans@[p].exit@[y].den(),
            x.key_params,
            dx.plans@[p].frame.params@.len(),
        );
    (j, y)
}

/// **Both records have the cells' buffers at one address**, whether or not the fact's box has a
/// point.
proof fn lemma_one_home(dx: DeploymentData, w: RunUpToInvocation, at: (int, int), j: int)
    requires
        weights_ready(dx, w),
        0 <= j <= w.last_record && 0 <= at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        off_host(dx, w.r.invocations[at.0].plan as int, entry_data(dx, w.r, at.0, at.1)),
    ensures
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && one_place(
            view.cells,
            w.r.invocations[at.0].args,
            w.r.invocations[j].args,
        ),
{
    let q = w.r.invocations[at.0].plan as int;
    lemma_record(dx, w, at.0);
    lemma_fact_stays(dx, w, (q, at.1), at.0, j);
    reveal(AssertData::den);
    reveal(ViewData::den);
    if let AssertData::Stores { view, .. } = dx.plans@[q].entry@[at.1] {
        assert forall|c: int| 0 <= c < view.den().cells.len() implies (
        #[trigger] view.den().cells[c]).buffer == BufferId(view.cells@[c].buffer.0 as nat) by {}
        reveal(one_place);
    }
}

/// **The two facts are tied**: entry fact `at.1` of record `at.0`, about kept outputs, and an exit
/// fact of the last record that wrote them.
pub(crate) proof fn lemma_kept_entry(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
) -> (jy: (int, int))
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
        x.before(at.0).len() > 0,
    ensures
        outputs_kept(dx.den(), w.r, at, jy),
{
    let d = dx.den();
    let jy = lemma_writer_fact(dx, w, x, at);
    let (sk, sj) = (w.r.invocations[at.0], w.r.invocations[jy.0]);
    let (a1, a0) = (
        entry_data(dx, w.r, at.0, at.1).den(),
        dx.plans@[sj.plan as int].exit@[jy.1].den(),
    );
    lemma_record(dx, w, at.0);
    lemma_record(dx, w, jy.0);
    lemma_followed(dx, x.key_params, sk.plan as int, at.1, sj.plan as int);
    assert(off_host(dx, sk.plan as int, entry_data(dx, w.r, at.0, at.1))) by {
        reveal(pick_form);
    }
    lemma_one_home(dx, w, at, jy.0);
    assert(same_cells(a1, a0) && (a1 matches MemAssert::Stores { view: v1, .. } && v1.guards.len()
        == 0 && linear_of_point(d, v1.lane, v1.rank) && cells_fixed(d, v1.cells, v1.rank)) && (
    a0 matches MemAssert::Stores { view: v0, .. } && v0.guards.len() == 0)) by {
        reveal(pick_form);
        reveal(leaves_pick);
    }
    if let (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) = (a1, a0) {
        assert forall|pt: Point| #[trigger] in_box(sk.args, pt, v1.rank, v1.bounds) implies in_box(
            sj.args,
            pt,
            v0.rank,
            v0.bounds,
        ) && output_tied(d, w.r, at, jy, pt) by {
            lemma_names_one(dx, w, x, at, jy, x.kinds[jy.0]->Tokens_0, pt);
            lemma_picks_untouched(dx, w, x, at, jy.0, pt);
            reveal(output_tied);
        }
        reveal(cells_fixed);
        reveal(outputs_kept);
    }
    jy
}

} // verus!
