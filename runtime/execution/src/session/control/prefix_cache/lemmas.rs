//! Proofs for inserting prefix pages and reusing the cached pages of a hit.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::marks::{lemma_way_to, way_to};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::held::pass_positions_stay;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// The pages of a mark that waits belong to its request slot alone, so the cache has none of them.
pub(super) proof fn lemma_offered_pages_uncached<C: PrefixMarks>(
    c: C,
    s: Stores,
    q: usize,
    k: usize,
    given: Seq<u32>,
)
    requires
        given.len() == c.stores_per_mark() && forall|e: int|
            0 <= e < c.stores_per_mark() ==> #[trigger] given[e] == s.store(e).list(
                q as int,
            )[k as int],
        pools_right(s, maps(c)) && c.stores_per_mark() <= s.count() && no_front_released(
            s,
            c.stores_per_mark(),
        ),
        s.inv() && q < s.request_slot_holders().len() && s.request_slot_holders()[q as int] is Some
            && s.request_slot_holders()[q as int]->0.holder_id >= 0,
        forall|e: int|
            0 <= e < c.stores_per_mark() ==> #[trigger] s.may_wait(
                PageToOffer { request_slot: q, page_index: k },
                e,
            ),
    ensures
        forall|e: int|
            0 <= e < c.stores_per_mark() ==> !c.cached(e).contains_key(#[trigger] given[e] as int),
{
    reveal(pools_right);
    reveal(pool_right);
    reveal(no_front_released);
    assert forall|e: int| 0 <= e < c.stores_per_mark() implies !c.cached(e).contains_key(
        #[trigger] given[e] as int,
    ) by {
        assert(s.may_wait(PageToOffer { request_slot: q, page_index: k }, e));
        assert(maps(c)[e] == c.cached(e) && pool_right(s.store(e).pool(), maps(c)[e]));
        s.lemma_request_slot(e, q as int);
        reveal(holds_pages);
        assert(s.store(e).first(q as int) == 0);
        let p = s.store(e).list(q as int)[k as int] as int;
        assert(0 <= p < s.store(e).pool().pages());
        assert(!s.store(e).pool().owner(p).holders().contains(cache_holder()));
    }
}

/// If the request slot's page before the offered one belongs to a mark, the cache has it in every
/// store.
pub(super) proof fn lemma_cached_parent_in_all_stores<C: PrefixMarks>(
    c: C,
    s: Stores,
    m: PageToOffer,
    w: Seq<u8>,
)
    requires
        c.inv() && c.stores_per_mark() <= s.count() && no_front_released(s, c.stores_per_mark())
            && pools_right(s, maps(c)),
        m.page_index > 0 ==> has_pages(c, s, m.request_slot as int, w, m.page_index - 1),
        s.inv() && m.request_slot < s.request_slot_holders().len(),
    ensures
        forall|e: int| 0 <= e < c.stores_per_mark() ==> #[trigger] s.reaches(m, e),
        m.page_index > 0 ==> forall|e: int|
            0 <= e < c.stores_per_mark() ==> c.cached(e).contains_key(
                #[trigger] s.store(e).list(m.request_slot as int)[m.page_index - 1] as int,
            ),
{
    reveal(has_pages);
    reveal(pools_right);
    reveal(pool_right);
    reveal(no_front_released);
    assert(forall|e: int|
        0 <= e < c.stores_per_mark() ==> #[trigger] s.store(e).first(m.request_slot as int) == 0);
    if m.page_index > 0 {
        let n = s.store(0).list(m.request_slot as int)[m.page_index - 1] as int;
        c.lemma_end(n);
        assert forall|e: int| 0 <= e < c.stores_per_mark() implies s.reaches(m, e) && c.cached(
            e,
        ).contains_key(
            #[trigger] s.store(e).list(m.request_slot as int)[m.page_index - 1] as int,
        ) by {
            assert(c.marks_by_page()[n].pages[e] == s.store(e).list(
                m.request_slot as int,
            )[m.page_index - 1]);
            assert(c.cached(e).contains_key(c.marks_by_page()[n].pages[e]));
            assert(maps(c)[e] == c.cached(e) && pool_right(s.store(e).pool(), maps(c)[e]));
        }
    }
}

/// **After the tree took the page and the pools keep it, they agree**, and so do the units if they
/// hold its state for the cache.
pub(super) proof fn lemma_insert_preserves_pool_agreement<C: PrefixMarks>(
    c: C,
    d: C,
    s: (Stores, Option<RecurrentStatePool>),
    t: (Stores, Option<RecurrentStatePool>),
    m: PageToOffer,
    w: Seq<u8>,
    x: PrefixMarkFacts,
)
    requires
        c.inv() && 0 < c.stores_per_mark() <= s.0.count() && d.stores_per_mark()
            == c.stores_per_mark() && t.0.count() == s.0.count() && no_front_released(
            s.0,
            c.stores_per_mark(),
        ) && s.0.inv() && m.request_slot < s.0.request_slot_holders().len(),
        pools_right(s.0, maps(c)) && (s.1 matches Some(u) ==> states_right(u, c.cached(0))),
        (m.page_index + 1) * c.page_token_bytes() == w.len(),
        m.page_index > 0 ==> has_pages(c, s.0, m.request_slot as int, w, m.page_index - 1),
        x.pages == Seq::new(
            c.stores_per_mark() as nat,
            |e: int| s.0.store(e).list(m.request_slot as int)[m.page_index as int] as int,
        ) && x.fact.step is Some,
        x.recurrent_state ==> forall|p: int| #[trigger]
            c.cached(0).contains_key(p) ==> c.cached(0)[p].state_step != Some((x.fact.step->0).0),
        forall|e: int|
            0 <= e < c.stores_per_mark() ==> #[trigger] d.cached(e) == c.cached(e).insert(
                x.pages[e],
                entry_of(parent_mark(d.marks_by_page(), x.pages[0]), x, e),
            ) && d.marks_by_page() == c.marks_by_page().insert(x.pages[0], x),
        x.before == (if m.page_index > 0 {
            Some(s.0.store(0).list(m.request_slot as int)[m.page_index - 1] as int)
        } else {
            None
        }),
        forall|e: int| 0 <= e < c.stores_per_mark() ==> #[trigger] s.0.may_wait(m, e),
        forall|e: int|
            0 <= e < c.stores_per_mark() ==> marked_page_shared(
                s.0.store(e),
                #[trigger] t.0.store(e),
                m,
            ),
        t.1 is Some == s.1 is Some,
        (s.1, t.1) matches (Some(u), Some(v)) ==> (v == u && !x.recurrent_state) || claimed_now(
            u,
            v,
            (x.fact.step->0).0,
        ) && x.recurrent_state,
    ensures
        pools_right(t.0, maps(d)) && (t.1 matches Some(u) ==> states_right(u, d.cached(0))),
{
    let (s, su, t, tu) = (s.0, s.1, t.0, t.1);
    reveal(has_pages);
    reveal(pools_right);
    reveal(no_front_released);
    reveal(holds_pages);
    let q = m.request_slot as int;
    assert(forall|e: int| 0 <= e < c.stores_per_mark() ==> #[trigger] s.store(e).first(q) == 0);
    lemma_cached_parent_in_all_stores(c, s, m, w);
    let ahead = parent_mark(d.marks_by_page(), x.pages[0]);
    assert(d.cached(0) == c.cached(0).insert(x.pages[0], entry_of(ahead, x, 0)));
    assert(s.may_wait(m, 0));
    s.lemma_request_slot(0, q);
    if m.page_index > 0 {
        // The page before is another one of the request slot's list, so its mark is unchanged.
        let b = s.store(0).list(q)[m.page_index - 1] as int;
        assert(b != x.pages[0]);
        assert(ahead == Some(c.marks_by_page()[b]));
    } else {
        assert(ahead is None);
    }
    assert forall|e: int| 0 <= e < d.stores_per_mark() implies pool_right(
        #[trigger] t.store(e).pool(),
        maps(d)[e],
    ) by {
        let (a, b, p, y) = (
            s.store(e).pool(),
            t.store(e).pool(),
            x.pages[e],
            entry_of(ahead, x, e),
        );
        assert(s.may_wait(m, e) && marked_page_shared(s.store(e), t.store(e), m));
        assert(maps(c)[e] == c.cached(e) && pool_right(a, maps(c)[e]) && maps(d)[e] == d.cached(e));
        s.lemma_request_slot(e, q);
        assert(s.store(e).first(q) == 0);
        if m.page_index > 0 {
            assert(y.parent_page == Some(s.store(e).list(q)[m.page_index - 1] as int));
        }
        lemma_offered(a, b, c.cached(e), p, y);
    }
    if let (Some(u), Some(v)) = (su, tu) {
        reveal(claimed_now);
        let (a, b, p, y) = (
            s.store(0).pool(),
            t.store(0).pool(),
            x.pages[0],
            entry_of(ahead, x, 0),
        );
        assert(s.may_wait(m, 0) && marked_page_shared(s.store(0), t.store(0), m));
        assert(maps(c)[0] == c.cached(0) && pool_right(a, maps(c)[0]));
        assert(s.reaches(m, 0));
        assert(s.store(0).first(q) == 0);
        if m.page_index > 0 {
            assert(y.parent_page == Some(s.store(0).list(q)[m.page_index - 1] as int));
        }
        lemma_page_comes(a, u, c.cached(0), b, v, p, y);
    }
}

/// `has_pages` still holds after a lookup.
pub(super) proof fn lemma_has_same<C: PrefixMarks>(
    d: C,
    c: C,
    s: Stores,
    q: int,
    text: Seq<u8>,
    i: int,
)
    requires
        d.same(&c) && has_pages(c, s, q, text, i),
    ensures
        has_pages(d, s, q, text, i),
{
    reveal(has_pages);
    d.lemma_same(&c);
}

/// `has_pages` for a mark of the tree that has these tokens and pages.
pub(super) proof fn lemma_mark_has_request_slot_pages<C: PrefixMarks>(
    d: C,
    t: Stores,
    q: int,
    w: Seq<u8>,
    i: int,
    x: PrefixMarkFacts,
)
    requires
        0 < d.stores_per_mark() && has_token_ids(
            d.marks_by_page(),
            Some(t.store(0).list(q)[i] as int),
            w.subrange(0, (i + 1) * d.page_token_bytes()),
        ) && d.marks_by_page()[t.store(0).list(q)[i] as int] == x,
        forall|e: int|
            0 <= e < d.stores_per_mark() ==> i < (#[trigger] t.store(e)).list(q).len() && x.pages[e]
                == t.store(e).list(q)[i],
    ensures
        has_pages(d, t, q, w, i),
{
    reveal(has_pages);
}

/// The mark that was just inserted ends the request slot's tokens and has its page of every store.
pub(super) proof fn lemma_inserted_mark_has_request_slot_pages<C: PrefixMarks>(
    d: C,
    s: Stores,
    t: Stores,
    m: PageToOffer,
    w: Seq<u8>,
    x: PrefixMarkFacts,
)
    requires
        x.fact.token_ids == Some(w) && d.marks_by_page().contains_key(x.pages[0])
            && d.marks_by_page()[x.pages[0]] == x && 0 < d.stores_per_mark() <= s.count()
            && no_front_released(s, d.stores_per_mark()) && (m.page_index + 1)
            * d.page_token_bytes() == w.len(),
        x.pages == Seq::new(
            d.stores_per_mark() as nat,
            |e: int| s.store(e).list(m.request_slot as int)[m.page_index as int] as int,
        ),
        t.unchanged_except(s, -1) && m.request_slot < s.request_slot_holders().len(),
        forall|e: int| 0 <= e < d.stores_per_mark() ==> #[trigger] s.may_wait(m, e),
    ensures
        has_pages(d, t, m.request_slot as int, w, m.page_index as int),
{
    reveal(Stores::slots_unchanged_except);
    reveal(no_front_released);
    let (i, q) = (m.page_index as int, m.request_slot as int);
    assert(w.subrange(0, (i + 1) * d.page_token_bytes()) =~= w);
    assert forall|e: int| 0 <= e < d.stores_per_mark() implies i < (#[trigger] t.store(e)).list(
        q,
    ).len() && x.pages[e] == t.store(e).list(q)[i] by {
        assert(s.may_wait(m, e));
        assert(s.store(e).first(q) == 0);
        assert(t.store(e).list(q) == s.store(e).list(q));
    }
    assert(x.pages[0] == t.store(0).list(q)[i]);
    lemma_mark_has_request_slot_pages(d, t, q, w, i, x);
}

/// `Stores::unchanged_except` holds between equal stores.
pub(super) proof fn lemma_same_stores(s: Stores)
    ensures
        s.unchanged_except(s, -1),
{
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(moves_on);
    reveal(pass_positions_stay);
}

/// The number of stores is unchanged.
pub(super) proof fn lemma_as_many(was: Stores, now: Stores)
    requires
        now.unchanged_except(was, -1),
    ensures
        now.count() == was.count(),
{
    reveal(Stores::slots_unchanged_except);
}

/// `units_stand` and `same_states` hold between equal units.
pub(in crate::session::control) proof fn lemma_units_same(u: Option<RecurrentStatePool>, q: int)
    ensures
        units_stand(u, u, q) && same_states(u, u),
{
    reveal(RecurrentStatePool::unchanged_except);
    reveal(RecurrentStatePool::same_unjudged_units);
    reveal(RecurrentStatePool::same_offers);
    reveal(RecurrentStatePool::no_state_new);
}

/// `units_stand` is transitive for one request slot `q`.
pub(super) proof fn lemma_units_twice(
    a: Option<RecurrentStatePool>,
    b: Option<RecurrentStatePool>,
    c: Option<RecurrentStatePool>,
    q: int,
)
    requires
        units_stand(a, b, q) && units_stand(b, c, q),
    ensures
        units_stand(a, c, q),
{
    if let (Some(x), Some(y), Some(z)) = (a, b, c) {
        z.lemma_but_twice(y, x, q);
        reveal(RecurrentStatePool::unchanged_except);
        reveal(RecurrentStatePool::no_state_new);
    }
}

/// **If only its holder names a step, no page of the cache has its state**: a step that was free
/// belongs to no mark. That another mark has the same tokens does not matter.
pub(super) proof fn lemma_new_state<C: PrefixMarks>(c: C, line: Lineage, t: StepHandle)
    requires
        c.inv() && c.stores_per_mark() > 0 && line.fact(t) is Some && !line.is_claimed(t)
            && line.fact(t)->0.step is Some,
        forall|f: StepFact| #[trigger]
            c.kept(f) ==> f.step is Some && all_handles_claimed(line, f.step->0),
    ensures
        forall|f: StepFact| #[trigger] c.kept(f) ==> f.step != line.fact(t)->0.step,
        forall|p: int| #[trigger]
            c.cached(0).contains_key(p) ==> c.cached(0)[p].state_step != Some(
                (line.fact(t)->0.step->0).0,
            ),
{
    let own = line.fact(t)->0.step;
    assert forall|f: StepFact| #[trigger] c.kept(f) implies f.step != own by {
        reveal(all_handles_claimed);
    }
    assert forall|p: int| #[trigger] c.cached(0).contains_key(p) implies c.cached(0)[p].state_step
        != Some((own->0).0) by {
        let n = c.lemma_page_end(0, p);
        c.lemma_end(n);
        assert(c.kept(c.marks_by_page()[n].fact));
        assert(c.cached(0)[p] == entry_of(
            parent_mark(c.marks_by_page(), n),
            c.marks_by_page()[n],
            0,
        ));
    }
}

/// **The mark at index `i` of a way ends the first `i + 1` pages of the way's token sequence.**
pub(super) proof fn lemma_path_mark_matches_prefix<C: PrefixMarks>(
    c: C,
    last: Option<int>,
    text: Seq<u8>,
    found: int,
    i: int,
)
    requires
        c.inv() && 0 <= found <= text.len() && has_token_ids(
            c.marks_by_page(),
            last,
            text.subrange(0, found),
        ) && 0 <= i && (i + 1) * c.page_token_bytes() <= found,
    ensures
        i < way_of(c.marks_by_page(), last).len() && has_token_ids(
            c.marks_by_page(),
            Some(way_of(c.marks_by_page(), last)[i]),
            text.subrange(0, (i + 1) * c.page_token_bytes()),
        ),
        way_to(c.marks_by_page(), way_of(c.marks_by_page(), last)[i]) == way_of(
            c.marks_by_page(),
            last,
        ).take(i + 1),
{
    let (w, p) = (text.subrange(0, found), c.page_token_bytes() as int);
    c.lemma_page();
    lemma_mul_strict_inequality(0, i + 1, p);
    let n = last->0;
    lemma_way_to(c, n);
    let ns = way_to(c.marks_by_page(), n);
    if i >= ns.len() {
        lemma_mul_strict_inequality(ns.len() as int, i + 1, p);
    }
    assert(w.subrange(0, (i + 1) * p) =~= text.subrange(0, (i + 1) * p));
    assert(has_token_ids(c.marks_by_page(), Some(ns[i]), w.subrange(0, (i + 1) * p)));
}

/// **A way has as many marks as its tokens have pages.**
pub(super) proof fn lemma_path_length_matches_prefix<C: PrefixMarks>(
    c: C,
    last: Option<int>,
    text: Seq<u8>,
    found: int,
)
    requires
        c.inv() && 0 <= found <= text.len() && has_token_ids(
            c.marks_by_page(),
            last,
            text.subrange(0, found),
        ),
    ensures
        way_of(c.marks_by_page(), last).len() * c.page_token_bytes() == found,
        forall|n: int|
            0 <= n && n * c.page_token_bytes() <= found ==> n <= #[trigger] as_len(n) && n
                <= way_of(c.marks_by_page(), last).len(),
{
    c.lemma_page();
    let len = way_of(c.marks_by_page(), last).len() as int;
    match last {
        Some(n) => lemma_way_to(c, n),
        None => lemma_mul_basics(c.page_token_bytes() as int),
    }
    assert(len * c.page_token_bytes() == found);
    assert forall|n: int| 0 <= n && n * c.page_token_bytes() <= found implies n
        <= #[trigger] as_len(n) && n <= len by {
        if n > len {
            lemma_mul_strict_inequality(len, n, c.page_token_bytes() as int);
        }
    }
}

/// A hit has at most as many pages as its way.
pub(super) proof fn lemma_hit_pages_fit_path<C: PrefixMarks>(
    c: C,
    hit: PrefixHit<C::Place>,
    text: Seq<u8>,
)
    requires
        c.inv() && hit_right(c, hit, text),
    ensures
        hit.resumable_pages <= way_of(c.marks_by_page(), as_mark(hit.last)).len(),
{
    lemma_path_length_matches_prefix(c, as_mark(hit.last), text, hit.matched_bytes as int);
    assert(as_len(hit.resumable_pages as int) == hit.resumable_pages);
}

/// The tokens before the offered page are those of the mark after which it is inserted, and the
/// page's own tokens are the last ones.
pub(super) proof fn lemma_token_ids_before<C: PrefixMarks>(c: C, s: Stores, page: OfferedPage<'_>)
    requires
        c.inv() && page.tokens_end_with_page(c.page_token_bytes()) && (page.page > 0 ==> has_pages(
            c,
            s,
            page.request_slot as int,
            page.text@,
            page.page - 1,
        )),
    ensures
        page.text@.len() >= c.page_token_bytes() && has_token_ids(
            c.marks_by_page(),
            cached_parent_of(s, page),
            page.text@.subrange(0, page.text@.len() - c.page_token_bytes()),
        ),
        page.tail@ == page.text@.subrange(
            page.text@.len() - c.page_token_bytes(),
            page.text@.len() as int,
        ),
{
    reveal(has_pages);
    let (k, p) = (page.page as int, c.page_token_bytes() as int);
    c.lemma_page();
    lemma_mul_is_distributive_add_other_way(p, k, 1);
    lemma_mul_nonnegative(k, p);
    lemma_mul_basics(p);
    assert(k * p == page.text@.len() - p);
}

/// If no mark has the step, none has its state.
pub(super) proof fn lemma_no_such_state<C: PrefixMarks>(c: C, n: nat)
    requires
        c.inv() && c.stores_per_mark() > 0 && forall|f: StepFact| #[trigger]
            c.kept(f) ==> f.step != Some(StepId(n)),
    ensures
        forall|p: int| #[trigger]
            c.cached(0).contains_key(p) ==> c.cached(0)[p].state_step != Some(n),
{
    assert forall|p: int| #[trigger] c.cached(0).contains_key(p) implies c.cached(0)[p].state_step
        != Some(n) by {
        let k = c.lemma_page_end(0, p);
        c.lemma_end(k);
        let m = c.marks_by_page()[k];
        assert(c.kept(m.fact));
        assert(c.cached(0)[m.pages[0]] == entry_of(parent_mark(c.marks_by_page(), k), m, 0));
    }
}

/// The number itself, as a trigger for the prover.
// verus-lint: allow(no-new-open-spec): a name to ask by
pub open spec fn as_len(n: int) -> int {
    n
}

/// **If only the name `t` changed, and it was not freed, no step gets a free name that had none.**
pub(super) proof fn lemma_free_beside(was: Lineage, now: Lineage, t: StepHandle, s: StepId)
    requires
        now.unchanged_except_handle(was, t) && all_handles_claimed(was, s),
        now.is_claimed(t) || now.fact(t) == was.fact(t) && !was.is_claimed(t),
    ensures
        all_handles_claimed(now, s),
{
    reveal(Lineage::unchanged_except_handle);
    reveal(all_handles_claimed);
    assert forall|u: StepHandle|
        (#[trigger] now.fact(u)) is Some && !now.is_claimed(u) implies now.fact(u)->0.step != Some(
        s,
    ) by {
        if u.place() == t.place() {
            now.lemma_same_place(u, t);
            was.lemma_same_place(u, t);
        }
        assert(now.fact(u) == was.fact(u) && was.fact(u) is Some && !was.is_claimed(u));
    }
}

/// The pages of a hit belong to the cache, and none is listed twice.
pub(super) proof fn lemma_hit_pages_cached_and_distinct<C: PrefixMarks>(
    c: C,
    hit: PrefixHit<C::Place>,
    text: Seq<u8>,
    e: int,
)
    requires
        c.inv() && hit_right(c, hit, text) && 0 <= e < c.stores_per_mark(),
    ensures
        cached_path_ok(way_pages(c, as_mark(hit.last), hit.resumable_pages as int, e), c.cached(e)),
{
    reveal(cached_path_ok);
    let (n, last, p) = (hit.resumable_pages as int, as_mark(hit.last), c.page_token_bytes() as int);
    let (way, ns) = (way_pages(c, last, n, e), way_of(c.marks_by_page(), last));
    c.lemma_page();
    assert forall|i: int| 0 <= i < n implies c.cached(e).contains_key(#[trigger] way[i] as int)
        && c.marks_by_page().contains_key(ns[i]) && way[i] == c.marks_by_page()[ns[i]].pages[e]
        && c.marks_by_page()[ns[i]].fact.token_ids == Some(text.subrange(0, (i + 1) * p)) && (i + 1)
        * p <= text.len() by {
        lemma_mul_inequality(i + 1, n, p);
        lemma_path_mark_matches_prefix(c, last, text, hit.matched_bytes as int, i);
        c.lemma_end(ns[i]);
        assert(c.cached(e).contains_key(c.marks_by_page()[ns[i]].pages[e]));
    }
    assert forall|i: int, j: int| 0 <= i < j < n implies way[i] != way[j] by {
        assert(c.cached(e).contains_key(way[i] as int) && c.cached(e).contains_key(way[j] as int));
        if way[i] == way[j] {
            c.lemma_one_end(ns[i], ns[j], e);
            lemma_mul_strict_inequality(i + 1, j + 1, p);
            lemma_mul_nonnegative(i + 1, p);
            assert(text.subrange(0, (i + 1) * p).len() == (i + 1) * p && text.subrange(
                0,
                (j + 1) * p,
            ).len() == (j + 1) * p);
        }
    }
}

} // verus!
