//! **Which store keeps a value that later steps read** ([`store_at`]): the store of the cache that
//! the plans' entry facts name for it. A value that they keep in no page, such as a recurrent
//! state, is in no store of pages ([`outside_pages`]).
//!
//! Nothing that a client reads rests on it. The engine takes from these answers how far back a
//! store is read, and gives up old pages accordingly. Whether a step still reads such a page is
//! asked of each record by the plan's own facts.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::ViewData;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_dataflow::cache_writers::cache_at;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_plan_dataflow::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::paged;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    lemma_paged_cell, stores_cached_positions, PagedCacheLayout,
};
use vstd::prelude::*;

verus! {

/// Whether `part` names the value `n`, or a part or copy of it. The graph reads the whole value,
/// while the plans may keep it as halves on two GPUs, each under a number of its own.
fn of_value(part: &NodeIdData, n: &NodeIdData) -> (r: bool)
    ensures
        r == (part.den().base == n.den().base),
{
    part.base.0 == n.base.0
}

/// Fact `a` says what cache `c` of `cs` keeps of the value `n`, or of a part of it.
spec fn keeps(a: AssertData, cs: Seq<PagedCacheLayoutData>, n: NodeIdData, c: int) -> bool {
    &&& 0 <= c < cs.len() && stores_cached_positions(a.den(), cs[c].den())
    &&& a matches AssertData::Stores { target, .. } && target.node.den().base == n.den().base
}

/// Entry fact `at.1` of plan `at.0` says what cache `at.2` keeps of the value, or of a part of it.
spec fn keeps_at(
    d: DeploymentData,
    cs: Seq<PagedCacheLayoutData>,
    n: NodeIdData,
    at: (int, int, int),
) -> bool {
    0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len() && keeps(
        d.plans@[at.0].entry@[at.1],
        cs,
        n,
        at.2,
    )
}

/// **Every entry fact, of any plan, that says what a cache keeps of the value `n`, or of any part
/// of it, is of a cache of store `s`.** `of`: the store of each of `cs`.
#[verifier::opaque]
pub(super) closed spec fn kept_in(
    d: DeploymentData,
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    n: NodeIdData,
    s: int,
) -> bool {
    forall|at: (int, int, int)| #[trigger]
        keeps_at(d, cs, n, at) ==> at.2 < of.len() && of[at.2] == s
}

/// Whether fact `a` has one cell, whose place is given by one word, as each fact about a cache's
/// cached positions has (`stores_cached_positions`). It checks that there is one word, not that the
/// word is a page's: the form of a cache's fact says nothing of the word's index. A page's fact of
/// another form, with two cells or two words, never gets here: the plan verifier refuses it, and so
/// does `caches_of`, which runs first.
fn by_one_word(a: &AssertData) -> (r: bool)
    ensures
        !r ==> forall|c: PagedCacheLayout| !#[trigger] stores_cached_positions(a.den(), c),
{
    let r = match a {
        AssertData::Stores { view, .. } => view.cells.len() == 1 && view.cells[0].offset.words.len()
            == 1,
        _ => false,
    };
    proof {
        assert forall|c: PagedCacheLayout| #[trigger]
            stores_cached_positions(a.den(), c) implies r by {
            lemma_paged_cell(a.den(), c);
            reveal(AssertData::den);
            reveal(ViewData::den);
            assert(a->Stores_view.cells@[0].den() == a.den()->Stores_view.cells[0]);
            assert(a->Stores_view.cells@[0].offset.words@.len()
                == a.den()->Stores_view.cells[0].offset.words.len());
        }
    }
    r
}

/// The store of the cache in which fact `a` keeps the value `n` or a part of it. `Ok(None)`: the
/// fact is about another value, or about no cache. `Err`: its cache is not on the list, or has no
/// store.
fn store_by(a: &AssertData, n: &NodeIdData, cs: &[PagedCacheLayoutData], of: &[usize]) -> (r:
    Result<Option<usize>, ()>)
    ensures
        r matches Ok(s) ==> forall|c: int| #[trigger]
            keeps(*a, cs@, *n, c) ==> c < of@.len() && s == Some(of@[c]),
{
    let here = match a {
        AssertData::Stores { target, .. } => of_value(&target.node, n),
        _ => false,
    };
    if !here || !by_one_word(a) {
        assert(forall|c: int| !#[trigger] keeps(*a, cs@, *n, c));
        return Ok(None);
    }
    match cache_at(a, cs) {
        Some(c) if c < of.len() => {
            assert(forall|x: int| #[trigger] keeps(*a, cs@, *n, x) ==> x == c);
            Ok(Some(of[c]))
        },
        _ => Err(()),
    }
}

/// Entry fact `at.1` of plan `at.0` says something of the value `n` or of a part of it.
spec fn named_at(d: DeploymentData, n: NodeIdData, at: (int, int)) -> bool {
    &&& 0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len()
    &&& d.plans@[at.0].entry@[at.1] matches AssertData::Stores { target, .. }
        && target.node.den().base == n.den().base
}

/// **Some entry fact says where the value `n` is kept, and none finds it by a page table.**
#[verifier::opaque]
pub(super) closed spec fn kept_outside(d: DeploymentData, n: NodeIdData) -> bool {
    &&& exists|at: (int, int)| #[trigger] named_at(d, n, at)
    &&& forall|at: (int, int)| #[trigger] named_at(d, n, at) ==> !paged(d.plans@[at.0].entry@[at.1])
}

/// Whether the plans keep the value `n` between steps, and in no page. Also `false` for a value
/// that no entry fact names.
pub(super) fn outside_pages(d: &DeploymentData, n: &NodeIdData) -> (r: bool)
    ensures
        r ==> kept_outside(*d, *n),
{
    let mut named = false;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            named ==> exists|at: (int, int)| #[trigger] named_at(*d, *n, at),
            forall|at: (int, int)|
                at.0 < q && #[trigger] named_at(*d, *n, at) ==> !paged(d.plans@[at.0].entry@[at.1]),
        decreases d.plans@.len() - q,
    {
        let entry = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < entry.len()
            invariant
                q < d.plans@.len() && *entry == d.plans@[q as int].entry && x <= entry@.len(),
                named ==> exists|at: (int, int)| #[trigger] named_at(*d, *n, at),
                forall|at: (int, int)|
                    (at.0 < q || at.0 == q && at.1 < x) && #[trigger] named_at(*d, *n, at)
                        ==> !paged(d.plans@[at.0].entry@[at.1]),
            decreases entry@.len() - x,
        {
            if let AssertData::Stores { target, .. } = &entry[x] {
                if of_value(&target.node, n) {
                    if paged_x(&entry[x]) {
                        return false;
                    }
                    assert(named_at(*d, *n, (q as int, x as int)));
                    named = true;
                }
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(kept_outside);
    }
    named
}

/// **The store that keeps the value `n` between steps.** `stores`: how many there are, and the
/// store of each of the caches `cs`. If there is one store, it is that one. `None`: no entry fact
/// keeps the value in a cache, two facts keep it or parts of it in caches of two stores, or its
/// cache has no store.
pub(super) fn store_at(
    d: &DeploymentData,
    n: &NodeIdData,
    cs: &[PagedCacheLayoutData],
    stores: (usize, &[usize]),
) -> (r: Option<u32>)
    ensures
        r matches Some(s) ==> s < stores.0 && (stores.0 > 1 ==> kept_in(
            *d,
            cs@,
            stores.1@,
            *n,
            s as int,
        )),
{
    let (many, of) = stores;
    if many <= 1 {
        return if many == 1 {
            Some(0)
        } else {
            None
        };
    }
    let mut found: Option<usize> = None;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|at: (int, int, int)|
                at.0 < q && #[trigger] keeps_at(*d, cs@, *n, at) ==> at.2 < of@.len() && found
                    == Some(of@[at.2]),
        decreases d.plans@.len() - q,
    {
        let entry = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < entry.len()
            invariant
                q < d.plans@.len() && *entry == d.plans@[q as int].entry && x <= entry@.len(),
                forall|at: (int, int, int)|
                    (at.0 < q || at.0 == q && at.1 < x) && #[trigger] keeps_at(*d, cs@, *n, at)
                        ==> at.2 < of@.len() && found == Some(of@[at.2]),
            decreases entry@.len() - x,
        {
            if let Some(s) = store_by(&entry[x], n, cs, of).ok()? {
                match found {
                    Some(t) if t != s => return None,
                    _ => found = Some(s),
                }
            }
            x += 1;
        }
        q += 1;
    }
    let s = found?;
    if s >= many || s > u32::MAX as usize {
        return None;
    }
    proof {
        reveal(kept_in);
    }
    Some(s as u32)
}

} // verus!
