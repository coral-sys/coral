//! **What the session says of the outputs that its GPUs keep**
//! (`kept_outputs_run::kept_records_match`), for its finished records: each token record names them
//! by the list as it stood when the record started, and each plan that reads them counts as many as
//! the list has. `kept_picked` proves what the writer's exit facts name at its end.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::copies_read::lemma_pick_no_copy;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
#[cfg(verus_keep_ghost)]
use super::kept_picked::{kept_run, lemma_writer_says};
#[cfg(verus_keep_ghost)]
use super::serving_names::{lemma_session_ground, serving_at};
use super::super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_plans::{lemma_feed_param, lemma_feed_plan};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_outputs_run::{
    kept_named, kept_records_match, reader_counts, writer_says, KeptOutputsRun,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    feeds::fed_as_linked,
    in_session::{
        kept_for, kinds_opened_to, lemma_kinds_lines, lemma_recorded_lines, names_recorded,
    },
    items::record_kind,
    lemma_named_lines, named_as,
    plan_takes::plan_takes,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{
    lemma_opened_keys, lemma_opened_plan, opened_ok, plan_ok,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_args_fit;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::path_state;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::buffer_part_sources::entry_data;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_runtime_execution::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::{block_checked, params_counted, InvocationCheckInputs},
    record_open::places_opened,
    record_open_feed::feed_opened,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::{keeps_outputs, kept_pick, picks_followed};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::name_facts;
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The session's records
/// Record `m` is named as its batched requests are, with the kept outputs of the list, and its plan
/// opened to its kind.
proof fn lemma_named_and_kind<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    w: Served,
    next: nat,
    k: nat,
    m: int,
)
    requires
        names_right(h, w, next) && k < next,
        0 <= m <= k && m < h.lists.2.len(),
    ensures
        named_as(h.lists.2[m], m, h.kinds[m], kept_for(h, m)),
        record_kind(h.kinds[m])
            == h.opened.0.spec_plans()[h.lists.2[m].plan as int].spec_plan_invocation_kind(),
{
    assert(names_recorded(h, w.r, k) && kinds_opened_to(h, k)) by {
        reveal(names_right);
    }
    lemma_recorded_lines(h, w.r, k);
    lemma_kinds_lines(h, k);
}

/// Every plan leaves the kept outputs where the plans' facts read them, by verified startup's own
/// plans and keys.
proof fn lemma_picks_opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>)
    requires
        startup_facts(s, ck),
    ensures
        picks_followed(s.path.view().opened.1.raw, s.path.view().opened.1.keys.parts),
{
    s.path.lemma_view_opened();
    reveal(startup_facts);
}

/// The plan of listed record `m` is one of the opened ones, and opened as `plan_ok` says; it fits
/// the kind that it opened to.
proof fn lemma_listed_plan<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, m: int)
    requires
        path_state(p, d) && opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0),
        p.opened.1.raw.den() == d,
        0 <= m < p.lists.2.len(),
    ensures
        ({
            let (o, c, q) = (p.opened.0, p.opened.1, p.lists.2[m].plan as int);
            &&& c.deployment == d && q < c.raw.plans@.len() && input_bounds_ok(c.raw) && name_facts(
                c.raw,
                c.keys,
            )
            &&& plan_ok::<B, K>(o.spec_plans()[q], c, p.host.0, o.spec_hosts(), q)
            &&& plan_takes(d, c.keys.parts, q as nat, o.spec_plans()[q].spec_plan_invocation_kind())
        }),
{
    let (o, c, q) = (p.opened.0, p.opened.1, p.lists.2[m].plan as int);
    lemma_opened_keys::<B, K>(o, c, p.host.0);
    lemma_args_fit(p, d, m);
    assert(c.raw.den() == c.deployment && o.spec_plans().len() == c.raw.plans@.len()) by {
        reveal(opened_ok);
    }
    lemma_opened_plan::<B, K>(o, c, p.host.0, q);
}

/// What the session says of record `m`'s plan: it opened as `plan_ok` says, and fits the record's
/// kind.
proof fn lemma_plan_opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int)
    requires
        serving_at(s, w, k, ck),
        0 <= m <= k,
    ensures
        ({
            let (p, x, q) = (s.path.view(), s.written(), w.r.invocations[m].plan as int);
            let (c, po) = (p.opened.1, p.opened.0.spec_plans()[q]);
            &&& m < x.kinds.len() && x.kinds == s.kinds@ && x.lists == p.lists && x.opened
                == p.opened.0.spec_plans()
            &&& p.lists.2[m].plan == q && p.lists.2[m].args == w.r.invocations[m].args
                && p.lists.2[m].names == w.r.invocations[m].names
            &&& 0 <= q < c.raw.plans@.len() && c.raw.den() == w.d && c.deployment == w.d
                && input_bounds_ok(c.raw) && name_facts(c.raw, c.keys)
            &&& picks_followed(c.raw, c.keys.parts)
            &&& plan_ok::<B, K>(po, c, p.host.0, p.opened.0.spec_hosts(), q)
            &&& plan_takes(w.d, c.keys.parts, q as nat, record_kind(s.kinds@[m]))
            &&& named_as(p.lists.2[m], m, s.kinds@[m], kept_for(s.session(), m))
        }),
{
    let p = s.path.view();
    lemma_session_ground(s, w, k, ck);
    lemma_records_are(p.lists.2, w.r);
    lemma_named_and_kind(s.session(), w, p.lists.2.len(), k, m);
    lemma_listed_plan(p, w.d, m);
    lemma_picks_opened(s, ck);
}

/// Record `m` names the kept outputs by the list as it stood when it started.
proof fn lemma_named_by_list<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int)
    requires
        serving_at(s, w, k, ck),
        0 <= m <= k,
    ensures
        kept_named(w.r, kept_run(s), m),
{
    lemma_plan_opened(s, w, k, ck, m);
    lemma_named_lines(s.path.view().lists.2[m], m, s.kinds@[m], kept_for(s.session(), m));
}

/// **A record whose plan reads kept outputs counts as many as the list has**: its feed table was
/// checked under that count, and its plan is one that computes tokens.
proof fn lemma_counts_list<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int, e: int)
    requires
        serving_at(s, w, k, ck),
        0 < m <= k,
        0 <= e < s.session().opened.1.raw.plans@[w.r.invocations[m].plan as int].entry@.len(),
        kept_pick(entry_data(s.session().opened.1.raw, w.r, m, e).den()),
    ensures
        reader_counts(w.r, kept_run(s), m),
{
    let (p, x, g, q) = (
        s.path.view(),
        s.written(),
        s.handle.steps().schema(),
        w.r.invocations[m].plan as int,
    );
    let (c, at) = (p.opened.1, p.opened.0.spec_plans()[q].spec_table_places());
    lemma_plan_opened(s, w, k, ck, m);
    assert(feed_opened(c.raw, q, at.feed)) by {
        reveal(plan_ok);
        reveal(places_opened);
    }
    lemma_feed_param(c.raw, c.keys.parts, q, e, at.feed);
    let f = at.feed->Some_0;
    lemma_feed_plan(c.raw, c.keys, q, f, record_kind(s.kinds@[m]));
    lemma_pick_no_copy(s, w, k, ck, m, e);
    assert(s.kinds@[m] is Tokens);
    assert(feed_table_checked(x, g, m)) by {
        assert(s.state_holds());
        reveal(ExecutionState::state_holds);
        reveal(feed_tables_checked);
        assert(x.kinds[m] is Tokens);
    }
    let (made, block) = choose|made: InvocationCheckInputs, block: Seq<u8>| #[trigger]
        feed_table_valid_for_block(x, g, m, made, block);
    assert(params_counted(made)) by {
        reveal(block_checked);
    }
    assert(made.fed->Some_0.prev.len() == x.kept_at(m).len()) by {
        reveal(fed_as_linked);
    }
    assert(ints_den(made.params) == w.r.invocations[m].args.ints);
    reveal(reader_counts);
}

/// `kept_records_match`, put together from its four lines.
proof fn lemma_kept_records_match_of(dx: DeploymentData, r: Run, x: KeptOutputsRun, k: nat)
    requires
        k < x.kinds.len(),
        forall|m: int|
            0 <= m <= k ==> #[trigger] (x.keeps)(m) == keeps_outputs(
                dx,
                r.invocations[m].plan as int,
            ),
        forall|m: int| 0 <= m <= k ==> #[trigger] kept_named(r, x, m),
        forall|m: int| 0 <= m <= k ==> #[trigger] writer_says(dx.den(), r, x, m),
        forall|m: int, e: int|
            0 < m <= k && 0 <= e < dx.plans@[r.invocations[m].plan as int].entry@.len()
                && kept_pick((#[trigger] entry_data(dx, r, m, e)).den()) ==> reader_counts(r, x, m),
    ensures
        kept_records_match(dx, r, x, k),
{
    reveal(kept_records_match);
}

/// **`kept_records_match` of the session.**
pub(super) proof fn lemma_kept_records_match<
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
        serving_at(s, w, k, ck),
    ensures
        kept_records_match(s.session().opened.1.raw, w.r, kept_run(s), k),
{
    let (raw, x) = (s.session().opened.1.raw, kept_run(s));
    lemma_plan_opened(s, w, k, ck, k as int);
    assert forall|m: int| 0 <= m <= k implies #[trigger] (x.keeps)(m) == keeps_outputs(
        raw,
        w.r.invocations[m].plan as int,
    ) by {
        lemma_plan_opened(s, w, k, ck, m);
        reveal(plan_ok);
    }
    assert forall|m: int| 0 <= m <= k implies #[trigger] kept_named(w.r, x, m) by {
        lemma_named_by_list(s, w, k, ck, m);
    }
    assert forall|m: int| 0 <= m <= k implies #[trigger] writer_says(raw.den(), w.r, x, m) by {
        lemma_writer_says(s, w, k, ck, m);
    }
    assert forall|m: int, e: int|
        0 < m <= k && 0 <= e < raw.plans@[w.r.invocations[m].plan as int].entry@.len() && kept_pick(
            (#[trigger] entry_data(raw, w.r, m, e)).den(),
        ) implies reader_counts(w.r, x, m) by {
        lemma_counts_list(s, w, k, ck, m, e);
    }
    lemma_kept_records_match_of(raw, w.r, x, k);
}

} // verus!
