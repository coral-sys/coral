//! **What the exit facts of a batch record say at its end of the outputs that they state**
//! (`lemma_own_rows`). This is about each fact that names the record's own batch tokens at a place
//! that no word names, including one about an output that stays on the GPUs. The parent module
//! shows it of the outputs that the host reads, and has the parts of the proof.
use super::*;
use vstd::prelude::*;
use vstd::view::View as _;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
// `vstd::view::View` is the trait that gives `@`. `execution::memory::View` hides its name.

verus! {

/// Any exit fact of the record about batch tokens, at a place that no word names, has the index
/// that the plan's places say. This includes a fact that states an output kept on the GPU.
proof fn lemma_own_form<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    y: int,
    b: Batch,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] == SubmittedAs::Tokens(b),
        0 <= y < exit_of(z.run.d, z.run.r, n).len(),
        exit_of(z.run.d, z.run.r, n)[y] matches MemAssert::Stores { view, target } && is_const(
            target.group,
            -2,
        ) && placed_plain(view),
    ensures
        ({
            let at =
                z.path.opened.0.spec_plans()[z.run.r.invocations[n].plan as int].spec_table_places();
            &&& exit_of(z.run.d, z.run.r, n)[y]->Stores_target.index == index_for(at.picks)
            &&& at.picks is None ==> at.every_step
        }),
{
    let st = z.run.r.invocations[n];
    let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
    lemma_plan_known(z, n);
    let a = z.run.d.plans[st.plan as int].exit[y];
    let g = a->Stores_target.group;
    assert(batch_token_group(g)) by {
        assert(g.words =~= Seq::empty() && g.linear.terms =~= Seq::empty() && g.linear.stride_terms
            =~= Seq::empty());
    }
    assert(exit_picked(a, at.picks, at.every_step)) by {
        reveal(places_opened);
        reveal(exits_picked);
    }
}

/// **Any exit fact of the record about batch tokens, at a place that no word names, names each
/// output by its token index**, also a fact that states an output kept on the GPU.
proof fn lemma_own_row<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    y: int,
    b: Batch,
    o: (int, int),
    pt: Point,
)
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] == SubmittedAs::Tokens(b),
        0 <= y < exit_of(z.run.d, z.run.r, n).len(),
        exit_of(z.run.d, z.run.r, n)[y] matches MemAssert::Stores { view, target } && is_const(
            target.group,
            -2,
        ) && placed_plain(view),
        gives(b, o.0, o.1),
        pt.len() > 0 && pt[0] == output_count_before(b, o.0) + o.1,
    ensures
        index_says(z.run.d, z.run.r, n, y, b, o, pt),
{
    let st = z.run.r.invocations[n];
    let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
    lemma_record_named(z, n);
    lemma_own_form(z, n, y, b);
    lemma_form_says(z, n, b, o);
    assert(eval_affine(invocation_exit(st), st.args, pt, index_for(at.picks)) == Some(
        output_token(b, o.0, o.1),
    ));
}

/// **Where an exit fact names output `i` by token index `i` itself, every batch token gives an
/// output**, so the parameter that counts batch tokens is the number of outputs too.
proof fn lemma_rows_are_outputs<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    y: int,
    b: Batch,
)
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] == SubmittedAs::Tokens(b),
        0 <= y < exit_of(z.run.d, z.run.r, n).len(),
        exit_of(z.run.d, z.run.r, n)[y] matches MemAssert::Stores { view, target } && is_const(
            target.group,
            -2,
        ) && placed_plain(view) && is_var(target.index, Var::Dim(DimId(0))),
    ensures
        param_is(
            z.run.r.invocations[n].args.ints,
            z.path.opened.1.keys.parts.token_count_param,
            output_count_before(b, b.requests@.len() as int),
        ),
{
    let st = z.run.r.invocations[n];
    let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
    let (made, block) = lemma_block_there(z, n);
    lemma_own_form(z, n, y, b);
    assert(at.picks is None) by {
        if let Some(t) = at.picks {
            assert(picked_index(t).words.len() == 1);
        }
    }
    assert(steps_all_give(b)) by {
        reveal(block_there);
        reveal(block_checked);
        reveal(tokens_are_outputs);
    }
    lemma_record_named(z, n);
    let len = b.requests@.len() as int;
    lemma_each_one(b, len);
    b.lemma_batch();
    lemma_batch_len(b.den(), b.den().len() as int);
    lemma_plan_known(z, n);
    reveal(params_opened);
    reveal(rows_counted);
}

/// **A batch record at its end**: the parameter that the keys count outputs with is the number of
/// its outputs, if its plan has that parameter. And each exit fact that names the record's own
/// batch tokens, at a place that no word names, names each output by its own token index
/// (`kept_outputs_run::writer_says`).
pub(in crate::execution_state::proved) proof fn lemma_own_rows<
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
        read_at(s, w, k),
        startup_facts(s, ck),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        0 <= n <= k,
        s.kinds@[n] == SubmittedAs::Tokens(b),
    ensures
        param_is(
            w.r.invocations[n].args.ints,
            s.path.view().opened.1.keys.parts.picks,
            output_count_before(b, b.requests@.len() as int),
        ),
        forall|y: int|
            0 <= y < exit_of(w.d, w.r, n).len() && (#[trigger] exit_of(
                w.d,
                w.r,
                n,
            )[y] matches MemAssert::Stores { view, target } && is_const(target.group, -2)
                && placed_plain(view) && is_var(target.index, Var::Dim(DimId(0)))) ==> param_is(
                w.r.invocations[n].args.ints,
                s.path.view().opened.1.keys.parts.token_count_param,
                output_count_before(b, b.requests@.len() as int),
            ),
        forall|y: int, o: (int, int), pt: Point|
            #![trigger index_says(w.d, w.r, n, y, b, o, pt)]
            0 <= y < exit_of(w.d, w.r, n).len() && (exit_of(
                w.d,
                w.r,
                n,
            )[y] matches MemAssert::Stores { view, target } && is_const(target.group, -2)
                && placed_plain(view)) && gives(b, o.0, o.1) && pt.len() > 0 && pt[0]
                == output_count_before(b, o.0) + o.1 ==> index_says(w.d, w.r, n, y, b, o, pt),
{
    let z = OutputProofInputs {
        path: s.path.view(),
        session: s.session(),
        written: s.written(),
        run: w,
        last_collected: k,
    };
    lemma_session_lines(s, w, k, ck);
    lemma_session_says(s, w, k, ck);
    lemma_ops_met(s, w, k, ck);
    assert(world_did(z)) by {
        reveal(world_did);
    }
    lemma_plan_known(z, n);
    assert(param_is(
        w.r.invocations[n].args.ints,
        z.path.opened.1.keys.parts.picks,
        output_count_before(b, b.requests@.len() as int),
    )) by {
        reveal(params_opened);
        reveal(rows_counted);
    }
    assert forall|y: int|
        0 <= y < exit_of(w.d, w.r, n).len() && (#[trigger] exit_of(
            w.d,
            w.r,
            n,
        )[y] matches MemAssert::Stores { view, target } && is_const(target.group, -2)
            && placed_plain(view) && is_var(target.index, Var::Dim(DimId(0)))) implies param_is(
        w.r.invocations[n].args.ints,
        s.path.view().opened.1.keys.parts.token_count_param,
        output_count_before(b, b.requests@.len() as int),
    ) by {
        lemma_rows_are_outputs(z, n, y, b);
    }
    assert forall|y: int, o: (int, int), pt: Point|
        #![trigger index_says(w.d, w.r, n, y, b, o, pt)]
        0 <= y < exit_of(w.d, w.r, n).len() && (exit_of(w.d, w.r, n)[y] matches MemAssert::Stores {
            view,
            target,
        } && is_const(target.group, -2) && placed_plain(view)) && gives(b, o.0, o.1) && pt.len() > 0
            && pt[0] == output_count_before(b, o.0) + o.1 implies index_says(
        w.d,
        w.r,
        n,
        y,
        b,
        o,
        pt,
    ) by {
        lemma_own_row(z, n, y, b, o, pt);
    }
}

} // verus!
