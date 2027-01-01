//! **In a deployment with a page pool, every plan whose records run steps of requests reads pages**
//! (`pages_opened`).
//!
//! The step table enters the cells of every record with batched requests as written, whatever its
//! plan. A plan that states no paged value at its entry may store none. Its record would then mark
//! cells that nothing wrote, and the request's next record would read what an earlier request left
//! there. Verified startup refuses such a plan by its number (`OpenRefusal::NoPages`).
//!
//! Three more facts of the plans ensure that one record reads the pages as another wrote them. Each
//! has a refusal of its own.
//!
//! Every plan writes pages with as many rows as any plan reads (`rows_alike`,
//! `OpenRefusal::PagedValueLayout`). If pages of 8 rows were written and pages of 16 read, position
//! 8 would be written to page 1 and read in page 0.
//!
//! A plan whose records run no step, or compute an auxiliary input, writes no row of the pages
//! (`stores_no_rows`, `OpenRefusal::StoresRows`), since the step table says nothing of its records
//! and nobody would know of the row. A plan that only proposes may keep rows of its own, by the
//! same page numbers: the plan verifier has found that it writes into no allocation where any plan
//! finds a value (`proposals::keeps_apart`), and the pages are such an allocation. None of these
//! plans states a paged value at its entry (`OpenRefusal::ReadsPages`): their records take no
//! pages, so nothing would say what the lengths and starts hold by which the fact counts its rows.
//!
//! Each page table by which a plan reads or writes pages is one that an integer entry fact of the
//! plan reads (`tables_stated`, `OpenRefusal::TableUnstated`, `OpenRefusal::CacheTableUnstated`).
//! The homes of such buffers are compared over all plans
//! (`homes::kept::kept_allocation_ranges_ok`), so the plan reads the table that the updates write,
//! and no other bytes. With two GPUs each has a table, and a plan may write a GPU's pages without
//! stating a paged value there.
//!
//! A plan that restores a page finds it by its record's numbers. Only a plan that copies may name a
//! page in this way (`names_no_number`, `OpenRefusal::NamesPages`): for the record of any other
//! plan, the step table says which cells it wrote, by its batched requests.
//!
//! A plan has cells only if some plan reads pages (`cells_in_pool`, also `OpenRefusal::NoPages`).
//! The pools of the deployment are those of the paged entry facts, so without such a fact nothing
//! would tie the pages of a record's block to the pages that its requests took.
#[cfg(verus_keep_ghost)]
use super::super::homes::kept::entry_word_buffer;
use super::OpenRefusal;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::kind_stepless;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_served::names_no_number;
use coral_runtime_table_checks::frame_names::kind::{stepless, InvocationKind};
use coral_runtime_table_checks::staged_facts::apart_kv::{read_kv_ids, may_name_slots};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::{keeps_apart, proposals_apart, proposes};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::names_slots;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    apart_kv::{kv_fact, lemma_kv_same, KvIds},
    exit_lens::{exits_read_cache_lengths, lemma_exits_read_cache_lengths, lemma_lens_named},
    record_open::{
        apart_at, apart_in, cells_everywhere, cells_opened, cells_alike, cells_placed, apart_of,
        places_opened,
    },
    record_params::InvocationParams,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{event_at, events_in};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{cells_den, ViewData};
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData};
use coral_plan_dataflow::restored_unit_check::any_number_x;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::kept_named::{named_x, page_key_x};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_covers::{lemma_paged_word, lemma_same_paged, paged},
    kept_named::{
        cells_load, entry_placed, found_by_page, kept_placed, lemma_one_places,
        named_by_cached_position, page_word, reads_pages, PageKey,
    },
    kept_stated::{affine_word_in, fact_word_in, guarded_word_in, same_cells, states},
};
use vstd::prelude::*;

verus! {

/// Some plan of `d` states a paged value at its entry.
#[verifier::opaque]
pub open spec fn pool_read(d: DeploymentData) -> bool {
    exists|q: int| 0 <= q < d.plans@.len() && #[trigger] reads_pages(d, q)
}

/// Entry fact `f` of plan `q` is about a paged value and finds its rows by page as `key` says.
// verus-lint: allow(no-new-open-spec): two bounds and two opaque facts
pub open spec fn finds_pages(d: DeploymentData, q: int, f: int, key: PageKey) -> bool {
    &&& 0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len()
    &&& paged(d.plans@[q].entry@[f]) && found_by_page(d.plans@[q].entry@[f].den(), key)
}

/// **Plan `p` writes pages with as many cells as any plan reads**: in every cache fact of its
/// events, a page has as many cells as the rows of a page stand for in every paged entry fact of
/// any plan, `n` for each row.
#[verifier::opaque]
pub open spec fn rows_alike(d: DeploymentData, p: int) -> bool {
    forall|ids: KvIds, q: int, f: int, key: PageKey, n: int| #[trigger]
        apart_in(d, p, ids) && #[trigger] finds_pages(d, q, f, key)
            && #[trigger] named_by_cached_position(d.plans@[q].entry@[f].den(), n) ==> ids.cells
            == n * key.rows
}

/// **No event of plan `p` states a cache fact.** That such a plan writes no row of the pages also
/// needs that every write to the pages goes by the slots of a cache fact of its event
/// (`kept_cache_writes::cache_writes_at_slots`), which the plan verifier checks.
#[verifier::opaque]
pub open spec fn stores_no_rows(d: DeploymentData, p: int) -> bool {
    forall|u: int, j: int, i: int|
        0 <= u < d.plans@[p].units@.len() && 0 <= j
            < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[j].int_pre@.len()
            ==> !names_slots(
            (
            #[trigger] d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[j].int_pre@[i]).den(),
        )
}

/// **Plan `p` states an integer fact at its entry about each page table by which it reads pages**,
/// and about each one by which one of its events writes them, the table of its cache fact.
#[verifier::opaque]
pub open spec fn tables_stated(d: DeploymentData, p: int) -> bool {
    &&& forall|f: int, key: PageKey| #[trigger]
        finds_pages(d, p, f, key) ==> exists|g: int| #[trigger]
            entry_word_buffer(d, p, g, key.table)
    &&& forall|ids: KvIds| #[trigger]
        apart_in(d, p, ids) ==> exists|g: int| #[trigger] entry_word_buffer(d, p, g, ids.block.0)
}

/// **The pages of plan `p` fit those of the other plans**: they have as many rows, and the plan
/// finds them by tables that its entry facts read.
// verus-lint: allow(no-new-open-spec): two opaque facts of the plans
pub open spec fn pages_fit(d: DeploymentData, p: int) -> bool {
    rows_alike(d, p) && tables_stated(d, p)
}

/// The records of a plan of kind `k` take no row of the pages: they run no step, or only the steps
/// that compute auxiliary inputs.
// verus-lint: allow(no-new-open-spec): a case split
pub open spec fn takes_no_page(k: InvocationKind) -> bool {
    kind_stepless(k) || k is TakesValue
}

/// No record of a plan with parameters `x` takes a row of the pages: it has no parameters, or its
/// kind takes none (`takes_no_page`).
// verus-lint: allow(no-new-open-spec): a case split
pub open spec fn record_takes_no_page(x: Option<InvocationParams>) -> bool {
    x matches Some(x) ==> takes_no_page(x.kind)
}

/// **Plan `p` of `d`, whose integer parameters are `x`, reads pages** if any plan does and its
/// records run steps of requests. `None`: no record of the plan runs a step. The plan writes pages
/// with the rows that every plan reads, and states a fact about each table by which it finds pages.
/// If its records take no row of the pages, it reads none, and writes none that any plan finds.
// verus-lint: allow(no-new-open-spec): opaque facts of the plans
pub open spec fn pages_opened(d: DeploymentData, p: int, x: Option<InvocationParams>) -> bool {
    &&& (x matches Some(x) && !(x.kind is TakesValue)) && pool_read(d) ==> reads_pages(d, p)
    &&& record_takes_no_page(x) ==> !reads_pages(d, p) && (stores_no_rows(d, p) || keeps_apart(
        d,
        p,
    ))
    &&& pages_fit(d, p)
}

/// **A plan with the places `t` has cells only where some plan of `d` reads pages.**
// verus-lint: allow(no-new-open-spec): one field against an opaque fact of the plans
pub open spec fn cells_in_pool(d: DeploymentData, t: InvocationPlaces) -> bool {
    t.cells@.len() > 0 ==> pool_read(d)
}

// ---------------------------------------------------------------- What it gives
/// **A plan that reads pages has the cells of a store, and a page of each of its stores has as many
/// cells as the rows of a page stand for in any paged entry fact.** `t`: the plan's places, as
/// verified startup read them.
pub proof fn lemma_page_rows(
    d: DeploymentData,
    p: int,
    t: InvocationPlaces,
    at: (int, int),
    key: PageKey,
    n: int,
)
    requires
        rows_alike(d, p),
        places_opened(d, p, t),
        kept_placed(d),
        0 <= p < d.plans@.len() && reads_pages(d, p),
        finds_pages(d, at.0, at.1, key) && named_by_cached_position(
            d.plans@[at.0].entry@[at.1].den(),
            n,
        ),
    ensures
        t.cells@.len() > 0 && forall|e: int|
            0 <= e < t.cells@.len() ==> (#[trigger] t.cells@[e]).at.cells == n * key.rows,
{
    reveal(reads_pages);
    let x = choose|x: int|
        0 <= x < d.plans@[p].entry@.len() && paged(#[trigger] d.plans@[p].entry@[x]);
    let a = d.plans@[p].entry@[x];
    assert(entry_placed(d, p, x)) by {
        reveal(kept_placed);
    }
    assert(states(d, p, a)) by {
        reveal(entry_placed);
    }
    reveal(states);
    let y = choose|y: int|
        0 <= y < d.plans@[p].exit@.len() && same_cells(
            a.den(),
            #[trigger] d.plans@[p].exit@[y].den(),
        );
    lemma_same_paged(a, d.plans@[p].exit@[y]);
    assert(exits_read_cache_lengths(d, p, t.requests_param)) by {
        reveal(places_opened);
    }
    let (g, ids) = lemma_exits_read_cache_lengths(d, p, t.requests_param, y);
    lemma_lens_named(d, p, d.plans@[p].exit@[y], g, ids, t.requests_param);
    lemma_fact_rows(d, p, t, ids);
    assert(ids.cells == n * key.rows) by {
        reveal(rows_alike);
    }
}

/// Whether plan `p` states a paged value at its entry.
pub(in crate::session) fn reads_pages_at(d: &DeploymentData, p: usize) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r == reads_pages(*d, p as int),
{
    proof {
        reveal(reads_pages);
    }
    let es = &d.plans[p].entry;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            p < d.plans@.len(),
            *es == d.plans@[p as int].entry,
            x <= es@.len(),
            forall|i: int| 0 <= i < x ==> !paged(#[trigger] es@[i]),
        decreases es@.len() - x,
    {
        if paged_x(&es[x]) {
            proof {
                reveal(reads_pages);
            }
            return true;
        }
        x += 1;
    }
    false
}

/// Whether any plan of `d` states a paged value at its entry (`pool_read`).
pub fn reads_pool(d: &DeploymentData) -> (r: bool)
    ensures
        r == pool_read(*d),
{
    proof {
        reveal(pool_read);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < q ==> !#[trigger] reads_pages(*d, i),
        decreases d.plans@.len() - q,
    {
        if reads_pages_at(d, q) {
            proof {
                reveal(pool_read);
            }
            return true;
        }
        q += 1;
    }
    false
}

/// Whether plan `p` may be opened: its records run no step of a request (`runs` is false), no plan
/// reads pages (`pool`, from `reads_pool`), or it reads pages itself.
pub fn check_pages(d: &DeploymentData, p: usize, pool: bool, runs: bool) -> (r: bool)
    requires
        p < d.plans@.len(),
        pool == pool_read(*d),
    ensures
        r == (runs && pool_read(*d) ==> reads_pages(*d, p as int)),
{
    !runs || !pool || reads_pages_at(d, p)
}

/// Whether one of the terms `s` loads a word of buffer `b`.
fn among_words(s: &[AffineData], b: u64) -> (r: bool)
    ensures
        r ==> exists|k: int| 0 <= k < s@.len() && affine_word_in(#[trigger] s@[k], b),
{
    let mut k: usize = 0;
    while k < s.len()
        invariant
            k <= s@.len(),
        decreases s@.len() - k,
    {
        if loads_word(&s[k], b) {
            return true;
        }
        k += 1;
    }
    false
}

/// Whether term `a` loads a word of buffer `b`.
fn loads_word(a: &AffineData, b: u64) -> (r: bool)
    ensures
        r ==> affine_word_in(*a, b),
{
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            w <= a.words@.len(),
        decreases a.words@.len() - w,
    {
        if a.words[w].1.buffer.0 == b {
            proof {
                reveal(affine_word_in);
            }
            return true;
        }
        w += 1;
    }
    false
}

/// Whether integer fact `a` reads a word of buffer `b`.
fn reads_word(a: &AssertData, b: u64) -> (r: bool)
    ensures
        r ==> fact_word_in(*a, b),
{
    proof {
        reveal(guarded_word_in);
    }
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => loads_word(conclusion, b) || among_words(
            guards,
            b,
        ),
        AssertData::Distinct { guards, value, .. } => loads_word(value, b) || among_words(
            guards,
            b,
        ),
        AssertData::Apart { left, right } => {
            loads_word(&left.value, b) || among_words(&left.guards, b) || loads_word(
                &right.value,
                b,
            ) || among_words(&right.guards, b)
        },
    }
}

/// In every cache fact of plan `p`, a page has as many cells as in each store of its places `t`.
proof fn lemma_fact_rows(d: DeploymentData, p: int, t: InvocationPlaces, ids: KvIds)
    requires
        places_opened(d, p, t),
        apart_in(d, p, ids),
    ensures
        t.cells@.len() > 0 && forall|e: int|
            0 <= e < t.cells@.len() ==> (#[trigger] t.cells@[e]).at.cells as int == ids.cells,
{
    reveal(apart_in);
    reveal(places_opened);
    reveal(cells_everywhere);
    reveal(AssertData::den);
    let us = d.plans@[p].units@;
    let (u, j, i) = choose|u: int, j: int, i: int|
        0 <= u < us.len() && 0 <= j < d.contracts@[us[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[us[u].contract.0 as int].events@[j].int_pre@.len() && (
        #[trigger] d.contracts@[us[u].contract.0 as int].events@[j].int_pre@[i]).den() == kv_fact(
            ids,
        );
    lemma_kv_same(ids, ids);
    assert(apart_at(d, p, t.cells@, t.requests_param, u, j, i));
    reveal(apart_at);
    let e = choose|e: int|
        0 <= e < t.cells@.len() && apart_of(
            d,
            p,
            #[trigger] t.cells@[e],
            t.requests_param,
            (u, j, i),
        );
    reveal(apart_of);
    let (x, c) = choose|x: KvIds, c: StagedCopy|
        kv_fact(x) == kv_fact(ids) && #[trigger] cells_opened(d, p, t.cells@[e].at, x, c);
    reveal(cells_alike);
    lemma_kv_same(ids, x);
    reveal(cells_opened);
    reveal(cells_placed);
}

/// Two keys by which one paged fact finds its rows have the same rows and the same table.
proof fn lemma_one_key(a: AssertData, x: PageKey, y: PageKey)
    requires
        paged(a),
        found_by_page(a.den(), x) && found_by_page(a.den(), y),
    ensures
        x.rows == y.rows && x.table == y.table,
{
    reveal(found_by_page);
    reveal(cells_load);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let c = lemma_paged_word(a);
    let cs = a.den()->Stores_view.cells;
    assert(cs.len() > 0);
    assert(page_word(x) == page_word(y)) by {
        assert(cs[0].offset.words[0].1 == page_word(x));
        assert(cs[0].offset.words[0].1 == page_word(y));
    }
}

/// Checks `rows_alike`: the cells of a page in plan `p`'s stores, by its places `t`, against every
/// paged entry fact. It refuses with the fact that reads other pages.
fn check_rows(d: &DeploymentData, p: usize, t: &InvocationPlaces) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
        places_opened(*d, p as int, *t),
    ensures
        r is Ok ==> rows_alike(*d, p as int),
{
    if t.cells.is_empty() {
        proof {
            reveal(rows_alike);
            assert forall|ids: KvIds| !#[trigger] apart_in(*d, p as int, ids) by {
                if apart_in(*d, p as int, ids) {
                    lemma_fact_rows(*d, p as int, *t, ids);
                }
            }
        }
        return Ok(());
    }
    let c = &t.cells[0].at;
    let positions = c.cells as i64;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            positions == c.cells,
            forall|q2: int, f: int, key: PageKey, n: int|
                q2 < q && #[trigger] finds_pages(*d, q2, f, key)
                    && #[trigger] named_by_cached_position(d.plans@[q2].entry@[f].den(), n) ==> n
                    * key.rows == positions,
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut f: usize = 0;
        while f < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                f <= es@.len(),
                forall|q2: int, f2: int, key: PageKey, n: int|
                    q2 < q && #[trigger] finds_pages(*d, q2, f2, key)
                        && #[trigger] named_by_cached_position(d.plans@[q2].entry@[f2].den(), n)
                        ==> n * key.rows == positions,
                forall|f2: int, key: PageKey, n: int|
                    f2 < f && #[trigger] finds_pages(*d, q as int, f2, key)
                        && #[trigger] named_by_cached_position(es@[f2].den(), n) ==> n * key.rows
                        == positions,
            decreases es@.len() - f,
        {
            if paged_x(&es[f]) {
                let (found, each) = (page_key_x(&es[f]), named_x(&es[f]));
                let same = match (&found, each) {
                    (Some(k), Some(n)) => match k.rows.checked_mul(n as i64) {
                        Some(cells) => cells == positions,
                        None => false,
                    },
                    _ => false,
                };
                if !same {
                    return Err(OpenRefusal::PagedValueLayout { plan: p, reader: q, fact: f });
                }
                proof {
                    assert forall|key: PageKey, n: int| #[trigger]
                        finds_pages(*d, q as int, f as int, key)
                            && #[trigger] named_by_cached_position(es@[f as int].den(), n) implies n
                        * key.rows == positions by {
                        lemma_one_key(es@[f as int], key, found->Some_0);
                        lemma_one_places(es@[f as int].den(), n, each->Some_0 as int);
                        vstd::arithmetic::mul::lemma_mul_is_commutative(n, key.rows as int);
                    }
                }
            }
            f += 1;
        }
        q += 1;
    }
    proof {
        reveal(rows_alike);
        assert forall|ids: KvIds, q: int, f: int, key: PageKey, n: int| #[trigger]
            apart_in(*d, p as int, ids) && #[trigger] finds_pages(*d, q, f, key)
                && #[trigger] named_by_cached_position(
                d.plans@[q].entry@[f].den(),
                n,
            ) implies ids.cells == n * key.rows by {
            lemma_fact_rows(*d, p as int, *t, ids);
        }
    }
    Ok(())
}

/// Checks that plan `p` reads no row of the pages and writes none, by its places `t`: a plan
/// without cells states no cache fact. A plan that only proposes (`own`) may write, since the rows
/// are its own.
fn check_no_rows(d: &DeploymentData, p: usize, t: &InvocationPlaces, own: bool) -> (r: Result<
    (),
    OpenRefusal,
>)
    requires
        p < d.plans@.len(),
        places_opened(*d, p as int, *t),
    ensures
        r is Ok ==> !reads_pages(*d, p as int) && (own || stores_no_rows(*d, p as int)),
{
    let stores = !own && !t.cells.is_empty();
    if stores {
        return Err(OpenRefusal::StoresRows { plan: p });
    }
    let reads = reads_pages_at(d, p);
    if reads {
        return Err(OpenRefusal::ReadsPages { plan: p });
    }
    if own {
        return Ok(());
    }
    proof {
        reveal(places_opened);
        reveal(cells_everywhere);
        reveal(apart_at);
        reveal(stores_no_rows);
        let us = d.plans@[p as int].units@;
        assert forall|u: int, j: int, i: int|
            0 <= u < us.len() && 0 <= j < d.contracts@[us[u].contract.0 as int].events@.len() && 0
                <= i
                < d.contracts@[us[u].contract.0 as int].events@[j].int_pre@.len() implies !names_slots(
        (#[trigger] d.contracts@[us[u].contract.0 as int].events@[j].int_pre@[i]).den()) by {
            assert(apart_at(*d, p as int, t.cells@, t.requests_param, u, j, i));
        }
    }
    Ok(())
}

/// Whether an integer entry fact of plan `p` reads a word of buffer `b`.
fn states_table(d: &DeploymentData, p: usize, b: u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> exists|g: int| #[trigger] entry_word_buffer(*d, p as int, g, b),
{
    let es = &d.plans[p].entry;
    let mut g: usize = 0;
    while g < es.len()
        invariant
            p < d.plans@.len(),
            *es == d.plans@[p as int].entry,
            g <= es@.len(),
        decreases es@.len() - g,
    {
        if reads_word(&es[g], b) {
            assert(entry_word_buffer(*d, p as int, g as int, b));
            return true;
        }
        g += 1;
    }
    false
}

/// If `a` is a cache fact, an integer entry fact of plan `p` reads its page table.
#[verifier::opaque]
spec fn cache_stated(d: DeploymentData, p: int, a: AssertData) -> bool {
    forall|ids: KvIds|
        a.den() == #[trigger] kv_fact(ids) ==> exists|g: int| #[trigger]
            entry_word_buffer(d, p, g, ids.block.0)
}

/// Whether plan `p` states the table of fact `a`, or `a` is no cache fact.
fn check_cache_stated(d: &DeploymentData, p: usize, a: &AssertData) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> cache_stated(*d, p as int, *a),
{
    proof {
        reveal(cache_stated);
        assert forall|ids: KvIds| a.den() == #[trigger] kv_fact(ids) implies names_slots(
            a.den(),
        ) by {
            lemma_kv_same(ids, ids);
        }
    }
    if !may_name_slots(a) {
        return true;
    }
    match read_kv_ids(a) {
        Some(k) => {
            proof {
                assert forall|ids: KvIds| a.den() == #[trigger] kv_fact(ids) implies ids.block
                    == k.block by {
                    lemma_kv_same(ids, k);
                }
            }
            states_table(d, p, k.block.0)
        },
        None => false,
    }
}

/// Plan `p` states the table of every cache fact of the events of unit `u`.
#[verifier::opaque]
spec fn unit_stated(d: DeploymentData, p: int, u: int) -> bool {
    forall|j: int, i: int|
        0 <= j < events_in(d, p, u) && 0 <= i < event_at(d, p, u, j).int_pre@.len()
            ==> cache_stated(d, p, #[trigger] event_at(d, p, u, j).int_pre@[i])
}

/// Checks that plan `p` states the table of every cache fact of its events. It refuses with the
/// first unit for which it does not.
fn check_cache_tables(d: &DeploymentData, p: usize) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> forall|u: int, j: int, i: int|
            0 <= u < d.plans@[p as int].units@.len() && 0 <= j < events_in(*d, p as int, u) && 0
                <= i < event_at(*d, p as int, u, j).int_pre@.len() ==> cache_stated(
                *d,
                p as int,
                #[trigger] event_at(*d, p as int, u, j).int_pre@[i],
            ),
{
    let us = &d.plans[p].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            p < d.plans@.len(),
            *us == d.plans@[p as int].units,
            u <= us@.len(),
            forall|w: int| 0 <= w < u ==> #[trigger] unit_stated(*d, p as int, w),
        decreases us@.len() - u,
    {
        let c = us[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return Err(OpenRefusal::CacheTableUnstated { plan: p, unit: u });
        }
        let es = &d.contracts[c as usize].events;
        let mut j: usize = 0;
        while j < es.len()
            invariant
                p < d.plans@.len(),
                u < d.plans@[p as int].units@.len(),
                c == d.plans@[p as int].units@[u as int].contract.0 && c < d.contracts@.len(),
                *es == d.contracts@[c as int].events,
                j <= es@.len(),
                forall|k: int, i: int|
                    0 <= k < j && 0 <= i < es@[k].int_pre@.len() ==> cache_stated(
                        *d,
                        p as int,
                        #[trigger] es@[k].int_pre@[i],
                    ),
            decreases es@.len() - j,
        {
            let fs = &es[j].int_pre;
            let mut i: usize = 0;
            while i < fs.len()
                invariant
                    p < d.plans@.len(),
                    i <= fs@.len(),
                    forall|k: int| 0 <= k < i ==> cache_stated(*d, p as int, #[trigger] fs@[k]),
                decreases fs@.len() - i,
            {
                let stated = check_cache_stated(d, p, &fs[i]);
                if !stated {
                    return Err(OpenRefusal::CacheTableUnstated { plan: p, unit: u });
                }
                i += 1;
            }
            assert(es@[j as int].int_pre@ == fs@);
            j += 1;
        }
        proof {
            assert forall|k: int, i: int|
                0 <= k < events_in(*d, p as int, u as int) && 0 <= i < event_at(
                    *d,
                    p as int,
                    u as int,
                    k,
                ).int_pre@.len() implies cache_stated(
                *d,
                p as int,
                #[trigger] event_at(*d, p as int, u as int, k).int_pre@[i],
            ) by {
                assert(event_at(*d, p as int, u as int, k) == es@[k]);
            }
            assert(unit_stated(*d, p as int, u as int)) by {
                reveal(unit_stated);
            }
        }
        u += 1;
    }
    proof {
        assert forall|w: int, j: int, i: int|
            0 <= w < d.plans@[p as int].units@.len() && 0 <= j < events_in(*d, p as int, w) && 0
                <= i < event_at(*d, p as int, w, j).int_pre@.len() implies cache_stated(
            *d,
            p as int,
            #[trigger] event_at(*d, p as int, w, j).int_pre@[i],
        ) by {
            assert(unit_stated(*d, p as int, w));
            reveal(unit_stated);
        }
    }
    Ok(())
}

/// `tables_stated`, from the entry facts and the facts of the events.
proof fn lemma_tables_stated(d: DeploymentData, p: int)
    requires
        forall|f: int, key: PageKey| #[trigger]
            finds_pages(d, p, f, key) ==> exists|g: int| #[trigger]
                entry_word_buffer(d, p, g, key.table),
        forall|u: int, j: int, i: int|
            0 <= u < d.plans@[p].units@.len() && 0 <= j < events_in(d, p, u) && 0 <= i < event_at(
                d,
                p,
                u,
                j,
            ).int_pre@.len() ==> cache_stated(d, p, #[trigger] event_at(d, p, u, j).int_pre@[i]),
    ensures
        tables_stated(d, p),
{
    reveal(tables_stated);
    reveal(apart_in);
    let us = d.plans@[p].units@;
    assert forall|ids: KvIds| #[trigger] apart_in(d, p, ids) implies exists|g: int| #[trigger]
        entry_word_buffer(d, p, g, ids.block.0) by {
        let (u, j, i) = choose|u: int, j: int, i: int|
            0 <= u < us.len() && 0 <= j < d.contracts@[us[u].contract.0 as int].events@.len() && 0
                <= i < d.contracts@[us[u].contract.0 as int].events@[j].int_pre@.len() && (
            #[trigger] d.contracts@[us[u].contract.0 as int].events@[j].int_pre@[i]).den()
                == kv_fact(ids);
        assert(event_at(d, p, u, j).int_pre@[i]
            == d.contracts@[us[u].contract.0 as int].events@[j].int_pre@[i]);
        assert(cache_stated(d, p, event_at(d, p, u, j).int_pre@[i]));
        reveal(cache_stated);
    }
}

/// Checks `tables_stated`. It refuses with the first paged entry fact whose table no integer entry
/// fact of the plan reads, or the first unit that writes pages by such a table.
fn check_tables(d: &DeploymentData, p: usize) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> tables_stated(*d, p as int),
{
    let es = &d.plans[p].entry;
    let mut f: usize = 0;
    while f < es.len()
        invariant
            p < d.plans@.len(),
            *es == d.plans@[p as int].entry,
            f <= es@.len(),
            forall|f2: int, key: PageKey|
                f2 < f && #[trigger] finds_pages(*d, p as int, f2, key) ==> exists|g: int|
                 #[trigger]
                    entry_word_buffer(*d, p as int, g, key.table),
        decreases es@.len() - f,
    {
        if paged_x(&es[f]) {
            let Some(k) = page_key_x(&es[f]) else {
                return Err(OpenRefusal::TableUnstated { plan: p, fact: f });
            };
            let stated = states_table(d, p, k.table);
            if !stated {
                return Err(OpenRefusal::TableUnstated { plan: p, fact: f });
            }
            proof {
                assert forall|key: PageKey| #[trigger]
                    finds_pages(*d, p as int, f as int, key) implies exists|g: int| #[trigger]
                    entry_word_buffer(*d, p as int, g, key.table) by {
                    lemma_one_key(es@[f as int], key, k);
                }
            }
        }
        f += 1;
    }
    check_cache_tables(d, p)?;
    proof {
        lemma_tables_stated(*d, p as int);
    }
    Ok(())
}

/// **Checks what the pages require of plan `p`** besides `check_pages`. `kind`: what its records
/// do. `t`: its places. `pool`: whether any plan reads pages (`reads_pool`).
pub fn check_page_facts(
    d: &DeploymentData,
    p: usize,
    t: &InvocationPlaces,
    kind: InvocationKind,
    pool: bool,
) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
        places_opened(*d, p as int, *t),
        pool == pool_read(*d),
        proposals_apart(*d) && (kind is Proposes ==> proposes(*d, p as int)),
    ensures
        r is Ok ==> cells_in_pool(*d, *t) && rows_alike(*d, p as int) && tables_stated(*d, p as int)
            && (takes_no_page(kind) ==> !reads_pages(*d, p as int) && (stores_no_rows(*d, p as int)
            || keeps_apart(*d, p as int))),
        r is Ok ==> kind is Copies || names_no_number(*d, p as int),
{
    let there = pool || t.cells.is_empty();
    if !there {
        return Err(OpenRefusal::NoPages { plan: p });
    }
    check_rows(d, p, t)?;
    check_tables(d, p)?;
    let named = !matches!(kind, InvocationKind::Copies) && any_number_x(d, p, &mut 0);
    if named {
        return Err(OpenRefusal::NamesPages { plan: p });
    }
    proof {
        reveal(names_no_number);
    }
    if stepless(kind) || matches!(kind, InvocationKind::TakesValue) {
        check_no_rows(d, p, t, matches!(kind, InvocationKind::Proposes))?;
        proof {
            reveal(proposals_apart);
        }
    }
    Ok(())
}

} // verus!
