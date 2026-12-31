//! **What records that copy back brought into the pages** (`pages_came`), from what the session
//! keeps of each (`restored_by_record::restore_fits`), for any later reader of the pages.
//!
//! Only a plan that copies names a page by its record's numbers (`names_no_number`, checked at
//! verified startup), so a record of any other kind has its new steps by its tables or has none.
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::{clauses::*, restored_by_record::*, copies_written::*};
#[cfg(verus_keep_ghost)]
use super::{
    serving_names::serving_at,
    serving_left::lemma_stepless_reads_none,
    serving_paged::{left_of, no_cells, paged_run, paged_there},
    serving_pages::{lemma_ground, lemma_paging, lemma_plan_kind, paging_of},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::readers::only_reads,
    page_restore::{page_came, pages_came, pages_unit},
    path::groups::{lemma_path, lemma_state},
    session_run::lemma_records_are,
    sources::has_new,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{store_served::names_no_number, unit_restore::record_header};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::padded;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restored_unit::by_number,
    page_copies::{lemma_says_number, says_page, CopyAt},
    kept_named::reads_pages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::pages::pool_read;
use coral_plan_ir::data::AssertData;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use vstd::prelude::*;

verus! {

/// Record `m` is a copy that the session keeps, or its plan names no place by a number for what it
/// leaves in a buffer.
pub(super) proof fn lemma_copy_or_none<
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
        0 <= m <= k && m < w.r.invocations.len(),
    ensures
        ({
            let (z, dx, st) = (s.copied(), s.path.view().opened.1.raw, w.r.invocations[m]);
            &&& z.raw == dx && m < z.records.len() && m < s.kinds@.len()
            &&& said_of(z.records[m]).plan == st.plan as int && said_of(z.records[m]).ints
                == st.args.ints && said_of(z.records[m]).names == st.names
            &&& if s.kinds@[m] is Copies {
                copy_fits(z, m, said_of(z.records[m]))
            } else {
                names_no_number(dx, st.plan as int)
            }
        }),
{
    let (p, o, r) = (s.path.view(), s.session(), w.r);
    let z = s.copied();
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    lemma_plan_kind(o, r, k, m);
    assert(copies_right(z) && plans_right(p.opened.1.raw, p.opened.0.spec_plans())) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(copies_right);
    reveal(plans_right);
    if s.kinds@[m] is Copies {
        assert(z.kinds[m] is Copies);
    }
}

/// **Every record that names a page of cache `i` by its numbers brought it back, and so did one
/// with new steps and no table**: for a reader after record `n`, with entry fact `of.1` of plan
/// `of.0`, about a value in the pages.
pub(super) proof fn lemma_pages_came<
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
    at: (int, int),
    n: int,
    of: (int, int),
)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k && k < w.r.invocations.len() && paged_there(s.path.view().opened.1.raw, of),
        0 <= at.1 < s.path.view().pools.len() && at.0 == table_of(s.path.view().stores, at.1) && 0
            <= at.0 < s.path.view().tables.len(),
    ensures
        pages_came(
            s.path.view().opened.1.raw,
            w.r,
            paged_run(paging_of(s, w, k, at.0)),
            n,
            s.path.view().opened.1.raw.plans@[of.0].entry@[of.1],
            s.path.view().pools[at.1].0,
        ),
{
    let (p, r, z, (e, i)) = (s.path.view(), w.r, s.copied(), at);
    let (dx, c, g) = (p.opened.1.raw, p.pools[i].0, paging_of(s, w, k, e));
    let (run, a) = (paged_run(g), dx.plans@[of.0].entry@[of.1]);
    lemma_paging(s, w, k, ck, e);
    assert(z.caches[i] == c && z.of[i] == e);
    assert(pool_read(dx)) by {
        reveal(pool_read);
        reveal(reads_pages);
        assert(reads_pages(dx, of.0));
    }
    assert forall|m: int, b: CopyAt|
        0 <= m < n && #[trigger] says_page(
            dx,
            r.invocations[m].plan as int,
            a,
            c,
            b,
        ) implies exists|q: int| #[trigger]
        page_came(
            record_header(r.invocations[m]),
            pages_unit(run, c),
            b,
            run.records[m].taken,
            q,
        ) by {
        lemma_copy_or_none(s, w, k, ck, m);
        lemma_says_number(dx, r.invocations[m].plan as int, a, c, b);
        reveal(names_no_number);
        let said = said_of(z.records[m]);
        assert(restore_fits(z, m, said)) by {
            reveal(copy_fits);
        }
        reveal(restore_fits);
        assert(says_page(z.raw, said.plan, a, z.caches[i], b));
        let q = choose|q: int| #[trigger] page_came(said, unit_of_cache(z, i), b, took(z, m), q);
        assert(said == record_header(r.invocations[m]));
        lemma_took(s, w, k, e, m);
        // It copies, so its plan reads no page and its rows stand as it took them.
        assert(s.kinds@[m] is Copies);
        lemma_stepless_reads_none(g, m);
        assert(unit_of_cache(z, i) == pages_unit(run, c));
    }
    assert forall|m: int|
        0 <= m < n && has_new((#[trigger] run.records[m]).taken, run.store) && !reads_pages(
            dx,
            r.invocations[m].plan as int,
        ) implies by_number(dx, r.invocations[m].plan as int, c.layout.pool.0) by {
        lemma_copy_or_none(s, w, k, ck, m);
        lemma_took(s, w, k, e, m);
        if s.kinds@[m] is Copies {
            assert(restore_fits(z, m, said_of(z.records[m]))) by {
                reveal(copy_fits);
            }
            reveal(restore_fits);
            assert(unit_of_cache(z, i) == pages_unit(run, c));
            assert(by_number(z.raw, said_of(z.records[m]).plan, z.caches[i].layout.pool.0));
        } else {
            lemma_kind_new(s, w, k, ck, (e, run.store), m);
        }
    }
    reveal(pages_came);
}

/// What record `m` took, as the readers of the pages count it.
proof fn lemma_took<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, e: int, m: int)
    requires
        0 <= m <= k,
    ensures
        ({
            let (t, l) = (paged_run(paging_of(s, w, k, e)).records[m].taken, took(s.copied(), m));
            // A record of a plan that only reads the pages took the same and left none of it.
            &&& t == l || t.requests.len() == 0 && l.requests.len() == 0 || t == l.reading() && m
                < w.r.invocations.len() && only_reads(
                s.path.view().opened.1.raw,
                w.r.invocations[m].plan as int,
            )
            &&& forall|g: int| #[trigger] has_new(t, g) ==> has_new(l, g)
        }),
{
    let l = s.handle.taken();
    let t = padded(l, k + 1 as int, no_cells())[m];
    let g = paging_of(s, w, k, e);
    assert(paged_run(g).records[m].taken == left_of(g)[m] && s.copied().taken == l);
    assert(left_of(g)[m] == t || left_of(g)[m] == t.reading() && m < w.r.invocations.len()
        && only_reads(g.x.raw, w.r.invocations[m].plan as int));
    reveal(has_new);
}

/// A record of another kind that has a new step in some store ran a plan that reads pages. `of`: a
/// block table, and that store.
proof fn lemma_kind_new<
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
    of: (int, int),
    m: int,
)
    requires
        serving_at(s, w, k, ck) && 0 <= of.0 < s.path.view().tables.len() && pool_read(
            s.path.view().opened.1.raw,
        ),
        0 <= m <= k && k < w.r.invocations.len() && !(s.kinds@[m] is Copies),
        has_new(took(s.copied(), m), of.1),
    ensures
        reads_pages(s.path.view().opened.1.raw, w.r.invocations[m].plan as int),
{
    let x = s.written();
    lemma_paging(s, w, k, ck, of.0);
    assert(plans_right(x.raw, x.opened) && written_right(x) && x.lists.2[m].plan
        == w.r.invocations[m].plan && m < x.kinds.len() && x.kinds == s.kinds@ && x.taken
        == s.handle.taken()) by {
        reveal(super::serving_paged::paging_base);
    }
    assert(took(s.copied(), m).requests.len() > 0) by {
        reveal(has_new);
    }
    if x.kinds[m] is Tokens || x.kinds[m] is OneRequest {
        lemma_steps_read_pages(x, m);
    } else {
        reveal(written_right);
        assert(x.taken[m].requests.len() == 0);
    }
}

} // verus!
