//! **The old positions that a copy's units name belong to its request** (`lemma_copy_read`), which
//! the proof of the names asks of a record that brings no block (`olds_counted`).
//!
//! It follows from three statements. The session's clause of its copies says of each fact at a
//! copy's start that its items are steps which the record names (`copies_right`). Verified startup
//! says of the plan that a unit counts its items as one of these facts counts its own
//! (`olds_named`). And the record's names are those of its one batched request (`named_as`), so
//! what they name is a position of that request.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use {
    super::super::copies_written::{
        copies_right, restored_values_were_offloaded, copy_fits, finds_offloaded_value,
        page_copied, row_named, said_of, state_copied, OffloadedValue, PageCopyFact, StateCopyFact,
    },
    super::serving_names::{lemma_kind_known, serving_at},
    super::serving_pages::lemma_ground,
    coral_runtime_execution::session::{
        names::{
            in_session::{kept_for, lemma_recorded_lines},
            items::olds_counted,
            join::unit_at,
            lemma_named_lines, named_as, runs_none,
            words_there::copy_read,
        },
        copied_values_sourced::{page_named, state_named},
        opened_ok::lemma_copy_olds,
        opened_plans::olds::{olds_by, olds_named},
        path::groups::lemma_path,
        session_run::lemma_records_are,
    },
    coral_runtime_table_checks::{
        batch::Batch,
        frame_names::{frame_names, lemma_frame_key},
    },
    coral_plan_ir::data::{AssertData, ViewData},
    coral_plan_units::key_forms::old_key,
    coral_plan_dataflow::{
        host_copies::{same_copied_value, names_by},
        page_copies::{
            by_param, position_by_param_only, page_by_params, device_page_form, copies_page_of,
            param, sum_of,
        },
        recurrent_state_copies::{device_state_form, state_by_params, copies_state_of},
    },
    coral_runtime_plugin::plugin::checkpoint::served::Checkpoint,
    coral_theorems::execution::run::unfinished_run::lemma_finished_invocations,
    coral_theorems::execution::run::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::item_count,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use coral_runtime_execution::session::names::SubmittedAs;
use vstd::prelude::*;

verus! {

/// The key that a fact of a copy, or a unit of it, names for its item `i`: the two parameters and
/// `i`.
proof fn lemma_row_key(m: Mem, args: Args, t: (Affine, Affine), of: (u64, u64), i: int)
    requires
        t.0.linear == sum_of(0, seq![(1int, param(of.0))]) && t.0.words.len() == 0,
        t.1.linear == sum_of(0, seq![(1int, param(of.1)), (1int, Var::Dim(DimId(0)))])
            && t.1.words.len() == 0,
        args.ints.contains_key(ParamId(of.0 as nat)) && args.ints.contains_key(
            ParamId(of.1 as nat),
        ),
    ensures
        eval_affine(m, args, seq![i], t.0) == Some(args.ints[ParamId(of.0 as nat)]),
        eval_affine(m, args, seq![i], t.1) == Some(args.ints[ParamId(of.1 as nat)] + i),
{
    let (g, x, pt) = (t.0.linear, t.1.linear, seq![i]);
    let (batch_index, first) = (args.ints[ParamId(of.0 as nat)], args.ints[ParamId(of.1 as nat)]);
    assert(var_val(args, pt, param(of.0)) == Some(batch_index) && var_val(args, pt, param(of.1))
        == Some(first) && var_val(args, pt, Var::Dim(DimId(0))) == Some(i));
    assert(g.terms.len() == 1 && g.terms[0] == (1int, param(of.0)) && x.terms.len() == 2
        && x.terms[0] == (1int, param(of.1)) && x.terms[1] == (1int, Var::Dim(DimId(0))));
    let (c, c0, c1) = (g.terms[0].0, x.terms[0].0, x.terms[1].0);
    assert(c == 1 && c * batch_index == 1int * batch_index);
    assert(c0 == 1 && c0 * first == 1int * first);
    assert(c1 == 1 && c1 * i == 1int * i);
    assert(sum_terms(args, pt, g.terms, 0) == Some(0int) && sum_terms(args, pt, x.terms, 0) == Some(
        0int,
    ));
    assert(sum_terms(args, pt, g.terms, 1) == Some(0int + c * batch_index));
    assert(sum_terms(args, pt, x.terms, 1) == Some(0int + c0 * first));
    assert(sum_terms(args, pt, x.terms, 2) == Some(first + c1 * i));
    assert(sum_strides(args, pt, g.stride_terms, 0) == Some(0int) && sum_strides(
        args,
        pt,
        x.stride_terms,
        0,
    ) == Some(0int));
    assert(sum_words(m, args, pt, t.0.words, 0) == Some(0int) && sum_words(
        m,
        args,
        pt,
        t.1.words,
        0,
    ) == Some(0int));
    assert(eval_linear(args, pt, g) == Some(batch_index) && eval_linear(args, pt, x) == Some(
        first + i,
    ));
}

/// **What a copy finds at its start, by the record's numbers**: entry fact `y` of record `n` names
/// its items by the two parameters `of` and has no guard, and each of its items is a step that the
/// record names.
spec fn fact_names_copied_steps(a: MemAssert, st: PlanInvocation, of: (u64, u64)) -> bool {
    a matches MemAssert::Stores { view, target } && {
        &&& view.guards.len() == 0 && view.bounds.len() > 0
        &&& target.group.linear == sum_of(0, seq![(1int, param(of.0))]) && target.group.words.len()
            == 0
        &&& target.index.linear == sum_of(0, seq![(1int, param(of.1)), (1int, Var::Dim(DimId(0)))])
            && target.index.words.len() == 0
        &&& st.args.ints.contains_key(ParamId(of.0 as nat)) && st.args.ints.contains_key(
            ParamId(of.1 as nat),
        )
        &&& forall|i: int|
            0 <= i < view.bounds[0].constant ==> #[trigger] st.names.contains_key(
                ItemKey {
                    group: st.args.ints[ParamId(of.0 as nat)],
                    index: st.args.ints[ParamId(of.1 as nat)] + i,
                },
            )
    }
}

/// The fact is about a page, a state, or a value in the host's memory: what the session says of a
/// copy's facts (`copies_right`).
pub(super) open spec fn copied_value(a: AssertData) -> bool {
    page_by_params(a) || state_by_params(a) || position_by_param_only(a)
}

/// A fact that names its batched request by a parameter, and has a bound, is one of the three.
proof fn lemma_copied_value(a: AssertData)
    requires
        by_param(a) && a.den()->Stores_view.bounds.len() > 0,
    ensures
        copied_value(a),
{
    if let AssertData::Stores { view, .. } = a {
        assert(a.den()->Stores_view == view.den()) by {
            reveal(AssertData::den);
        }
        assert(view.den().bounds.len() == view.bounds@.len()) by {
            reveal(ViewData::den);
        }
    }
    reveal(page_by_params);
    reveal(state_by_params);
    reveal(position_by_param_only);
}

/// So every fact that names its batched request by a parameter is about a page, a state, or what an
/// earlier copy left in the host's memory (`copies_right`).
proof fn lemma_fact_rows<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    ny: (int, int),
) -> (of: (u64, u64))
    requires
        serving_at(s, w, k, ck),
        0 < ny.0 <= k && s.kinds@[ny.0] is Copies,
        0 <= ny.1 < s.session().opened.1.raw.plans@[w.r.invocations[ny.0].plan as int].entry@.len(),
        copied_value(
            s.session().opened.1.raw.plans@[w.r.invocations[ny.0].plan as int].entry@[ny.1],
        ),
    ensures
        fact_names_copied_steps(
            s.session().opened.1.raw.plans@[w.r.invocations[ny.0].plan as int].entry@[ny.1].den(),
            w.r.invocations[ny.0],
            of,
        ),
{
    let (n, y) = ny;
    let (z, r) = (s.copied(), w.r);
    let (e, st) = (said_of(z.records[n]), r.invocations[n]);
    let a = z.raw.plans@[e.plan].entry@[y];
    lemma_ground(s, w, k, ck);
    lemma_path(s.path.view(), w.d, r);
    lemma_records_are(s.path.view().lists.2, r);
    assert(e.plan == st.plan && e.ints == st.args.ints && e.names == st.names
        && z.kinds[n] is Copies);
    assert(copy_fits(z, n, e) && restored_values_were_offloaded(z, n, e)) by {
        reveal(ExecutionState::state_holds);
        reveal(copies_right);
    }
    if position_by_param_only(a) {
        reveal(restored_values_were_offloaded);
        let f = choose|f: OffloadedValue| #[trigger] finds_offloaded_value(z, n, e, y, f);
        reveal(finds_offloaded_value);
        reveal(same_copied_value);
        reveal(names_by);
        let of = (f.ka.row, f.ka.first);
        assert forall|i: int|
            0 <= i
                < a.den()->Stores_view.bounds[0].constant implies #[trigger] st.names.contains_key(
            ItemKey {
                group: st.args.ints[ParamId(of.0 as nat)],
                index: st.args.ints[ParamId(of.1 as nat)] + i,
            },
        ) by {
            assert(row_named(e, f.ka, i) is Some);
        }
        of
    } else {
        reveal(copy_fits);
        if page_by_params(a) {
            let f = choose|f: PageCopyFact| #[trigger] page_copied(z, n, e, y, f);
            reveal(page_copied);
            reveal(copies_page_of);
            reveal(device_page_form);
            reveal(page_named);
            let of = (f.copy_params.row, f.copy_params.first);
            let pr = z.caches[f.cache].rows_per_page;
            assert forall|i: int|
                0 <= i
                    < a.den()->Stores_view.bounds[0].constant implies #[trigger] st.names.contains_key(

                ItemKey {
                    group: st.args.ints[ParamId(of.0 as nat)],
                    index: st.args.ints[ParamId(of.1 as nat)] + i,
                },
            ) by {
                vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                    pr as int,
                    f.page,
                    1,
                );
                vstd::arithmetic::mul::lemma_mul_nonnegative(f.page, pr as int);
                assert((f.page + 1) * pr == f.page * pr + pr && 0 <= f.page * pr);
                assert(st.names.contains_key(ItemKey { group: 0, index: f.page * pr + i }));
            }
            of
        } else {
            let f = choose|f: StateCopyFact| #[trigger] state_copied(z, n, e, y, f);
            reveal(state_copied);
            reveal(copies_state_of);
            reveal(device_state_form);
            reveal(state_named);
            let of = (f.copy_params.row, f.copy_params.first);
            assert forall|i: int|
                0 <= i
                    < a.den()->Stores_view.bounds[0].constant implies #[trigger] st.names.contains_key(

                ItemKey {
                    group: st.args.ints[ParamId(of.0 as nat)],
                    index: st.args.ints[ParamId(of.1 as nat)] + i,
                },
            ) by {
                assert(i == 0);
            }
            of
        }
    }
}

/// No fact that names its batched request by a parameter has a guard.
pub(super) proof fn lemma_by_param_guards<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, ny: (int, int))
    requires
        serving_at(s, w, k, ck),
        0 < ny.0 <= k && s.kinds@[ny.0] is Copies,
        0 <= ny.1 < s.session().opened.1.raw.plans@[w.r.invocations[ny.0].plan as int].entry@.len(),
        copied_value(
            s.session().opened.1.raw.plans@[w.r.invocations[ny.0].plan as int].entry@[ny.1],
        ),
    ensures
        s.session().opened.1.raw.plans@[w.r.invocations[ny.0].plan as int].entry@[ny.1].den()->Stores_view.guards.len()
            == 0,
{
    let of = lemma_fact_rows(s, w, k, ck, ny);
}

/// **The items of a copy's units are positions of its request** (`copy_read`): the plan counts a
/// unit's items as one of its facts counts its own (`olds_named`), what the fact names is a step of
/// the record's names, and those are the steps of its one batched request.
pub(super) proof fn lemma_copy_read<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    n: int,
    b: Batch,
)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k && s.kinds@[n] == SubmittedAs::Copies(b),
    ensures
        b.wf() && copy_read(s.session().fixed_at_startup.sem.codecs, w.d, w.r, n, b),
{
    let (h, d, r, cx) = (s.session(), w.d, w.r, s.session().fixed_at_startup.sem.codecs);
    let (raw, q, st) = (h.opened.1.raw, r.invocations[n].plan as int, r.invocations[n]);
    assert(n != 0) by {
        lemma_ground(s, w, k, ck);
        lemma_path(s.path.view(), d, r);
        lemma_records_are(s.path.view().lists.2, r);
        lemma_recorded_lines(h, r, k);
    }
    lemma_kind_known(s, w, k, ck, n);
    lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
    assert(st.names == frame_names(b.den(), StepId(0)));
    assert(olds_named(raw, q)) by {
        lemma_ground(s, w, k, ck);
        lemma_copy_olds::<B, K>(h.opened.0, h.opened.1, h.host.0, q);
    }
    assert(args_ok(d, st.plan, st.args) && st.units.len() == d.plans[q].units.len()) by {
        lemma_finished_invocations(d, r, k);
        assert(invocation_physical(d, st));
        reveal(invocation_physical);
        assert(invocation_args_ok(d, st) && invocation_shape_ok(d, st));
    }
    assert(b.den().len() == 1) by {
        reveal(runs_none);
        b.lemma_batch();
    }
    assert forall|u: int| 0 <= u < st.units.len() implies olds_counted(
        (#[trigger] unit_at(cx, d, r, n, u)).at(),
        SubmittedAs::Tokens(b),
    ) by {
        lemma_unit_counted(s, w, k, ck, (n, u), b);
    }
    reveal(copy_read);
}

/// `lemma_copy_read` for one unit.
proof fn lemma_unit_counted<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    nu: (int, int),
    b: Batch,
)
    requires
        serving_at(s, w, k, ck),
        0 < nu.0 <= k && s.kinds@[nu.0] is Copies && b.den().len() == 1,
        w.r.invocations[nu.0].names == frame_names(b.den(), StepId(0)),
        olds_named(s.session().opened.1.raw, w.r.invocations[nu.0].plan as int)
            && s.session().opened.1.raw.den() == w.d,
        args_ok(w.d, w.r.invocations[nu.0].plan, w.r.invocations[nu.0].args),
        0 <= nu.1 < w.d.plans[w.r.invocations[nu.0].plan as int].units.len(),
    ensures
        olds_counted(
            unit_at(s.session().fixed_at_startup.sem.codecs, w.d, w.r, nu.0, nu.1).at(),
            SubmittedAs::Tokens(b),
        ),
{
    let (raw, st, q) = (
        s.session().opened.1.raw,
        w.r.invocations[nu.0],
        w.r.invocations[nu.0].plan as int,
    );
    let x = unit_at(s.session().fixed_at_startup.sem.codecs, w.d, w.r, nu.0, nu.1);
    let (g, i0) = (x.binding.item_group, x.binding.item_index);
    assert(x.binding == plan_unit(w.d, q as nat, nu.1).binding && x.contract == contract_of(
        w.d,
        q as nat,
        nu.1,
    ) && x.args == st.args);
    reveal(olds_counted);
    if old_key(g, i0) {
        assert(exists|y: int| #[trigger] olds_by(raw, q, nu.1, y)) by {
            reveal(olds_named);
        }
        let y = choose|y: int| #[trigger] olds_by(raw, q, nu.1, y);
        let a = raw.plans@[q].entry@[y].den();
        lemma_copied_value(raw.plans@[q].entry@[y]);
        let of = lemma_fact_rows(s, w, k, ck, (nu.0, y));
        let (batch_index, first) = (
            st.args.ints[ParamId(of.0 as nat)],
            st.args.ints[ParamId(of.1 as nat)],
        );
        assert(g.linear.terms[0] == (1int, param(of.0)));
        assert(0 <= batch_index);
        assert forall|i: int| #[trigger]
            eval_affine(x.memory, x.args, seq![i], g) == Some(batch_index) by {
            lemma_row_key(x.memory, x.args, (g, i0), of, i);
        }
        assert(item_count(x.memory, x.args, x.contract) == x.contract.items.linear.constant) by {
            reveal_with_fuel(sum_terms, 1);
            reveal_with_fuel(sum_strides, 1);
            reveal_with_fuel(sum_words, 1);
        }
        // The fact's first item has a name, so its batched request is the one that the record
        // names.
        assert(batch_index == 0) by {
            assert(st.names.contains_key(ItemKey { group: batch_index, index: first + 0 }));
            lemma_frame_key(b.den(), StepId(0), ItemKey { group: batch_index, index: first + 0 });
        }
        assert forall|i: int| 0 <= i < item_count(x.memory, x.args, x.contract) implies (
        #[trigger] eval_affine(x.memory, x.args, seq![i], i0) matches Some(v) && 0 <= v
            < b.den()[0].chain.len()) by {
            lemma_row_key(x.memory, x.args, (g, i0), of, i);
            let key = ItemKey { group: batch_index, index: first + i };
            assert(st.names.contains_key(key));
            lemma_frame_key(b.den(), StepId(0), key);
        }
    }
}

} // verus!
