//! **What the plans say of a paged value** (`page_kind`), and that every plan keeps such a value
//! cell by cell (`kept_cells`, `lemma_page_kept`).
//!
//! The numbers of its facts (`PageFacts`) are an argument, and `facts_are` says that they are the
//! facts'. The store's proof takes one kind for the plans' side and the session's: both name the
//! same numbers, which `lemma_facts_there` gives of every value that the check accepts.
//!
//! A plan that copies a page back says which page by its record's numbers, and not by a table: its
//! part of the kind is `restored_unit`'s (`PageFacts::restores`).
//!
//! Where a plan's events store (`named_cells`) needs no list of its own: the cells that a fact of
//! one of its events names, which `kept_cache_writes` proves of every event.
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{restores_unit, by_number, lemma_kept_with_restores, with_restores};
use crate::restored_unit::RestoreBy;
#[cfg(verus_keep_ghost)]
use crate::restored_unit_whole::one_page_each;
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::*;
use crate::kept_cells_page::PageFact;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_places::{place_of as value_place, places_agree};
#[cfg(verus_keep_ghost)]
use crate::page_copies::{lemma_page_restored, lemma_says_number, says_page, CopyAt};
#[cfg(verus_keep_ghost)]
use crate::kept_covers::*;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, same_buffers, same_cells};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The kind
/// `f` is the page fact `a`, with its numbers: one at the exit (`last`) or at the entry.
// verus-lint: allow(no-new-open-spec): the form and two equations
pub open spec fn is_page_fact(f: PageFact, a: MemAssert, last: bool) -> bool {
    page_form(f) && f.a == a && (f.n is All) == last
}

/// What a page fact speaks of.
// verus-lint: allow(no-new-open-spec): one list
pub open spec fn pairs_of(f: PageFact) -> PairList {
    page_list(f.k, f.n, first_listed_position(f))
}

/// Where a record that has the fact can be.
// verus-lint: allow(no-new-open-spec): one place
pub open spec fn place_of(f: PageFact) -> RecordPlace {
    page_place(f)
}

/// The numbers of the facts about one paged value.
pub ghost struct PageFacts {
    /// Those of the entry fact that reads it.
    pub entry: PageFact,
    /// Those of each plan's exit fact about it, by plan; `None`: the plan has none.
    pub exits: Seq<Option<PageFact>>,
    /// By which numbers of its record each plan restores a page of it, by plan; `None`: the plan
    /// restores none, and `exits` has what it leaves.
    pub restores: RestoreBy,
}

/// `e` is plan `p`'s exit fact about the value that `a` reads from cache `c`, with its numbers;
/// `None` where the plan has none.
#[verifier::opaque]
pub open spec fn exit_is(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    e: Option<PageFact>,
) -> bool {
    match e {
        Some(g) => g.c == c && exists|y: int| #[trigger]
            about(d, p, y, a, c) && same_cells(a.den(), d.plans@[p].exit@[y].den()) && is_page_fact(
                g,
                d.plans@[p].exit@[y].den(),
                true,
            ),
        None => forall|y: int| !#[trigger] about(d, p, y, a, c),
    }
}

/// The numbers `f` of plan `p`'s end are its facts': those of its exit fact by its tables, or,
/// exactly where it says a unit of the buffer by a number, those of its record that say which page
/// it restores.
#[verifier::opaque]
pub open spec fn plan_end_is(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    f: PageFacts,
) -> bool {
    match (f.restores)(p) {
        Some(k) => f.exits[p] is None && says_page(d, p, a, c, k) && by_number(
            d,
            p,
            c.layout.pool.0,
        ),
        None => exit_is(d, p, a, c, f.exits[p]) && !by_number(d, p, c.layout.pool.0),
    }
}

/// **`f` is the facts about the value that `a` reads from cache `c`, with their numbers.**
#[verifier::opaque]
pub open spec fn facts_are(
    d: DeploymentData,
    a: AssertData,
    c: PagedCacheLayout,
    f: PageFacts,
) -> bool {
    &&& is_page_fact(f.entry, a.den(), false) && f.entry.c == c && f.exits.len() == d.plans@.len()
    &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_end_is(d, p, a, c, f)
}

/// A plan with an exit fact by its tables restores no page, and the numbers are that fact's.
pub proof fn lemma_exit_of(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    f: PageFacts,
)
    requires
        facts_are(d, a, c, f) && 0 <= p < d.plans@.len(),
    ensures
        (f.restores)(p) is None ==> exit_is(d, p, a, c, f.exits[p]),
        f.exits[p] is Some ==> (f.restores)(p) is None,
        (f.restores)(p) matches Some(k) ==> says_page(d, p, a, c, k),
        (f.restores)(p) is Some <==> by_number(d, p, c.layout.pool.0),
{
    reveal(facts_are);
    assert(plan_end_is(d, p, a, c, f));
    reveal(plan_end_is);
}

/// The rows of a cache that plan `p` may store, by the cells that a fact of one of its events
/// names: a row stands for `places` cells, and the last of them is named.
#[verifier::opaque]
pub open spec fn named_cells(d: Deployment, p: nat, places: int) -> CellList {
    |m: Mem, args: Args|
        ISet::new(
            |v: int|
                exists|o: (int, int), at: (int, int)|
                    0 <= o.0 < d.plans[p as int].units.len() && 0 <= o.1 < contract_of(
                        d,
                        p,
                        o.0,
                    ).events.len() && #[trigger] names_at(
                        contract_of(d, p, o.0).events[o.1],
                        m,
                        args,
                        at,
                        closing_place(places, v),
                    ),
        )
}

/// Where a record can end whose plan has the exit fact `e`; anywhere, where it has none.
// verus-lint: allow(no-new-open-spec): one place, or all
pub open spec fn end_place(e: Option<PageFact>) -> RecordPlace {
    match e {
        Some(g) => place_of(g),
        None => |m: Mem, args: Args| true,
    }
}

/// What the exit fact `e` speaks of; nothing, where the plan has none.
// verus-lint: allow(no-new-open-spec): one list, or none
pub open spec fn left_pairs(e: Option<PageFact>) -> PairList {
    match e {
        Some(g) => pairs_of(g),
        None => |m: Mem, args: Args| ISet::empty(),
    }
}

/// **What the plans say of a paged value**, by the numbers `f` of its facts: what the entry fact
/// reads, and what each plan leaves of it, by its tables or by its record's numbers.
// verus-lint: allow(no-new-open-spec): the kind of the plans that serve, with the others' own parts
pub open spec fn page_kind(d: DeploymentData, f: PageFacts) -> KeptKind {
    with_restores(served_kind(d, f), f.restores)
}

/// The kind by the plans that serve.
// verus-lint: allow(no-new-open-spec): the kind's parts, which the session shows one by one
pub open spec fn served_kind(d: DeploymentData, f: PageFacts) -> KeptKind {
    KeptKind {
        cells: f.entry.c,
        starts: place_of(f.entry),
        reads: pairs_of(f.entry),
        ends: |p: int| end_place(f.exits[p]),
        leaves: |p: int| left_pairs(f.exits[p]),
        stores: |p: int| named_cells(d.den(), p as nat, f.entry.c.places),
        named: served_named(d, f),
    }
}

/// The units that a page kind names for plan `p`: those that hold a cell of its reads or of its
/// stores (its kernels' reads stay on its listed pages).
// verus-lint: allow(no-new-open-spec): one call, the `named` field of served_kind
pub open spec fn served_named(d: DeploymentData, f: PageFacts) -> spec_fn(int) -> CellList {
    |p: int|
        listed_units(
            f.entry.c.rows_per_page,
            pairs_of(f.entry),
            named_cells(d.den(), p as nat, f.entry.c.places),
        )
}

// ---------------------------------------------------------------- What a check compares
/// Exit fact `e` leaves the whole cells of the value that `a` reads from cache `c`: the same value
/// in the same cells, in a page fact's form.
#[verifier::opaque]
pub open spec fn leaves_page(a: MemAssert, e: MemAssert, c: PagedCacheLayout) -> bool {
    same_cells(a, e) && exists|g: PageFact| #[trigger] is_page_fact(g, e, true) && g.c == c
}

/// **Plan `p` keeps the paged value of entry fact `a` of plan `q`**: it has the buffer; it writes
/// nothing there, or one exit fact of it leaves the value, and no second is about it. It says
/// nothing of the buffer by its record's numbers.
#[verifier::opaque]
pub open spec fn plan_keeps(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
) -> bool {
    &&& same_buffers(d, q, p, a) && !by_number(d, p, c.layout.pool.0)
    &&& leaves(d, p, a) || exists|y: int| #[trigger] about(d, p, y, a, c)
    &&& forall|y: int| #[trigger]
        about(d, p, y, a, c) ==> leaves_page(a.den(), d.plans@[p].exit@[y].den(), c)
    &&& forall|y: int, z: int| #[trigger]
        about(d, p, y, a, c) && #[trigger] about(d, p, z, a, c) ==> y == z
}

/// Entry fact `a` reads a paged value, whole and by itself.
#[verifier::opaque]
pub open spec fn reads_page(a: MemAssert, c: PagedCacheLayout) -> bool {
    element_alone(a) && cells_apart(c) && exists|f: PageFact| #[trigger]
        is_page_fact(f, a, false) && f.c == c
}

/// **Plan `p` restores one page of the value**: it has the buffer, and says that page by its
/// record's numbers.
#[verifier::opaque]
pub open spec fn plan_restores(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
) -> bool {
    same_buffers(d, q, p, a) && exists|k: CopyAt| #[trigger] says_page(d, p, a, c, k)
}

/// **The paged value that entry fact `a` of plan `q` reads from cache `c` is kept by every plan**:
/// the form of the entry fact and of each plan's exit fact, and that no event stores beside the
/// rows that its facts name, or beside the page that its record's numbers say.
#[verifier::opaque]
pub open spec fn page_kept(d: DeploymentData, q: int, a: AssertData, c: PagedCacheLayout) -> bool {
    &&& reads_page(a.den(), c) && all_plans_write_at_slots(d, c)
    &&& forall|p: int|
        0 <= p < d.plans@.len() ==> #[trigger] plan_keeps(d, q, a, c, p) || plan_restores(
            d,
            q,
            a,
            c,
            p,
        )
}

/// **The paged values that the entry facts of all plans read lie apart**, but for facts about one
/// node, which name one place. It speaks of values that some plan reads. A write over such a value,
/// by whichever event and of whatever value, is `kept_cache_writes`' to refuse
/// (`cache_writes_at_slots`).
#[verifier::opaque]
pub open spec fn values_placed(d: DeploymentData) -> bool {
    forall|q: int, x: int, c: PagedCacheLayout, p: int, y: int, e: PagedCacheLayout|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len() && 0
            <= y < d.plans@[p].entry@.len() && paged(d.plans@[q].entry@[x]) && paged(
            d.plans@[p].entry@[y],
        ) && #[trigger] stores_cached_positions(d.plans@[q].entry@[x].den(), c)
            && #[trigger] stores_cached_positions(d.plans@[p].entry@[y].den(), e) ==> places_agree(
            value_place(d.plans@[q].entry@[x].den(), c),
            value_place(d.plans@[p].entry@[y].den(), e),
        )
}

/// **Every paged value that an entry fact of any plan reads is kept by every plan, and lies apart
/// from the others; and a plan that restores a page does so for all values of its store that one
/// plan reads** (`restored_unit_whole`). `check_kept_cells` decides it; the sentence of kept values
/// follows for each (`lemma_page_kept`).
#[verifier::opaque]
pub open spec fn kept_cells(d: DeploymentData) -> bool {
    values_placed(d) && one_page_each(d) && forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
            #[trigger] d.plans@[q].entry@[x],
        ) ==> exists|c: PagedCacheLayout| #[trigger] page_kept(d, q, d.plans@[q].entry@[x], c)
}

// ---------------------------------------------------------------- What it gives
/// **A kept value has the numbers of its facts**, so the session can speak of the same ones.
pub proof fn lemma_facts_there(d: DeploymentData, q: int, a: AssertData, c: PagedCacheLayout) -> (f:
    PageFacts)
    requires
        page_kept(d, q, a, c),
    ensures
        facts_are(d, a, c, f),
{
    reveal(page_kept);
    reveal(reads_page);
    let entry = choose|f: PageFact| #[trigger] is_page_fact(f, a.den(), false) && f.c == c;
    let n = d.plans@.len();
    let restores = |p: int|
        if exists|k: CopyAt| #[trigger] says_page(d, p, a, c, k) {
            Some(choose|k: CopyAt| #[trigger] says_page(d, p, a, c, k))
        } else {
            None
        };
    let exits = Seq::new(
        n,
        |p: int|
            if restores(p) is Some {
                None
            } else {
                choose|e: Option<PageFact>| #[trigger] exit_is(d, p, a, c, e)
            },
    );
    let f = PageFacts { entry, exits, restores };
    assert forall|p: int| 0 <= p < n implies #[trigger] plan_end_is(d, p, a, c, f) by {
        reveal(plan_end_is);
        if let Some(k) = restores(p) {
            lemma_says_number(d, p, a, c, k);
        } else {
            assert(plan_keeps(d, q, a, c, p) || plan_restores(d, q, a, c, p));
            assert(!plan_restores(d, q, a, c, p)) by {
                reveal(plan_restores);
            }
            let e = lemma_exit_there(d, q, a, c, p);
            assert(exit_is(d, p, a, c, e));
            assert(!by_number(d, p, c.layout.pool.0)) by {
                reveal(plan_keeps);
            }
        }
    }
    reveal(facts_are);
    f
}

/// One plan's.
proof fn lemma_exit_there(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
) -> (e: Option<PageFact>)
    requires
        plan_keeps(d, q, a, c, p),
    ensures
        exit_is(d, p, a, c, e),
{
    reveal(exit_is);
    if exists|y: int| #[trigger] about(d, p, y, a, c) {
        let y = choose|y: int| #[trigger] about(d, p, y, a, c);
        assert(leaves_page(a.den(), d.plans@[p].exit@[y].den(), c)) by {
            reveal(plan_keeps);
        }
        reveal(leaves_page);
        Some(
            choose|g: PageFact| #[trigger]
                is_page_fact(g, d.plans@[p].exit@[y].den(), true) && g.c == c,
        )
    } else {
        None
    }
}

/// Each event stores into cells that its own facts name, so the plan's do.
proof fn lemma_stores_named(d: DeploymentData, p: int, c: PagedCacheLayout)
    requires
        0 <= p < d.plans@.len() && plan_writes_at_slots(d, p, c),
    ensures
        stores_listed(d.den(), p as nat, c, named_cells(d.den(), p as nat, c.places)),
{
    let dn = d.den();
    assert(dn.plans[p].units.len() == d.plans@[p].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert forall|u: int, j: int, args: Args, m: Mem, v: int, y: Addr|
        #![trigger contract_of(dn, p as nat, u).events[j], cached_position_bytes(args, c, v).contains(y), ints_hold(contract_of(dn, p as nat, u).events[j].int_pre, m, args)]
        0 <= u < dn.plans[p].units.len() && 0 <= j < contract_of(dn, p as nat, u).events.len()
            && args_ok(dn, p as nat, args) && ints_hold(
            contract_of(dn, p as nat, u).events[j].int_pre,
            m,
            args,
        ) && 0 <= v && cached_position_bytes(args, c, v).subset_of(
            buffer_bytes(args, dn.plans[p].frame, c.layout.pool),
        ) && cached_position_bytes(args, c, v).contains(y) && views_write_bytes(
            m,
            args,
            contract_of(dn, p as nat, u).events[j].writes,
        ).contains(y) implies named_cells(dn, p as nat, c.places)(m, args).contains(v) by {
        let e = contract_of(dn, p as nat, u).events[j];
        assert(event_writes_at_slots(dn, p as nat, e, c)) by {
            reveal(plan_writes_at_slots);
            assert(unit_writes_at_slots(d, p, u, c));
            reveal(unit_writes_at_slots);
        }
        let at = choose|at: (int, int)| #[trigger]
            names_at(e, m, args, at, closing_place(c.places, v));
        assert(names_at(e, m, args, at, closing_place(c.places, v))) by {
            reveal(event_writes_at_slots);
        }
        reveal(named_cells);
        let o = (u, j);
        assert(names_at(
            contract_of(dn, p as nat, o.0).events[o.1],
            m,
            args,
            at,
            closing_place(c.places, v),
        ));
    }
    reveal(stores_listed);
}

/// The one exit fact of a plan about the value: what the kind reads off it, and that it states
/// whole cells.
pub(crate) proof fn lemma_exit_speaks(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: PageFacts,
    p: int,
    y: int,
)
    requires
        0 <= p < d.plans@.len() && facts_are(d, a, f.entry.c, f) && (f.restores)(p) is None,
        reads_page(a.den(), f.entry.c) && plan_keeps(d, q, a, f.entry.c, p) && about(
            d,
            p,
            y,
            a,
            f.entry.c,
        ),
    ensures
        speaks_of(
            d.plans@[p].exit@[y].den(),
            f.entry.c,
            end_place(f.exits[p]),
            left_pairs(f.exits[p]),
        ),
        states_cells(a.den(), d.plans@[p].exit@[y].den(), f.entry.c),
{
    let c = f.entry.c;
    let e = d.plans@[p].exit@[y].den();
    lemma_exit_of(d, p, a, c, f);
    assert(is_page_fact(f.entry, a.den(), false)) by {
        reveal(facts_are);
    }
    assert(f.exits[p] matches Some(g) && g.c == c && is_page_fact(g, e, true) && same_cells(
        a.den(),
        e,
    )) by {
        reveal(exit_is);
        reveal(plan_keeps);
    }
    let g = f.exits[p]->Some_0;
    lemma_page_speaks(g);
    reveal(reads_page);
    lemma_page_states(f.entry, g);
}

/// **The numbers say which plans serve and which restore a page.**
pub(crate) proof fn lemma_which(d: DeploymentData, q: int, a: AssertData, f: PageFacts, p: int)
    requires
        0 <= p < d.plans@.len() && facts_are(d, a, f.entry.c, f) && page_kept(d, q, a, f.entry.c),
    ensures
        (f.restores)(p) matches Some(k) ==> says_page(d, p, a, f.entry.c, k),
        (f.restores)(p) is None ==> plan_keeps(d, q, a, f.entry.c, p),
        same_buffers(d, q, p, a),
{
    let c = f.entry.c;
    lemma_exit_of(d, p, a, c, f);
    assert(plan_keeps(d, q, a, c, p) || plan_restores(d, q, a, c, p)) by {
        reveal(page_kept);
    }
    reveal(plan_keeps);
    reveal(plan_restores);
    if !plan_keeps(d, q, a, c, p) {
        let k = choose|k: CopyAt| #[trigger] says_page(d, p, a, c, k);
        lemma_says_number(d, p, a, c, k);
    }
}

/// Plan `p` keeps the value, by the numbers of its facts.
proof fn lemma_kept_by(d: DeploymentData, q: int, a: AssertData, f: PageFacts, p: int)
    requires
        0 <= p < d.plans@.len() && facts_are(d, a, f.entry.c, f) && (f.restores)(p) is None,
        reads_page(a.den(), f.entry.c) && plan_keeps(d, q, a, f.entry.c, p) && plan_writes_at_slots(
            d,
            p,
            f.entry.c,
        ),
    ensures
        kept_by(d, q, a, served_kind(d, f), p),
{
    let (k, c) = (served_kind(d, f), f.entry.c);
    lemma_stores_named(d, p, c);
    assert(same_buffers(d, q, p, a)) by {
        reveal(plan_keeps);
    }
    if exists|y: int| about(d, p, y, a, c) {
        assert forall|y: int| #[trigger] about(d, p, y, a, c) implies speaks_within(
            d.plans@[p].exit@[y].den(),
            c,
            (k.ends)(p),
            (k.leaves)(p),
        ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), c) && each_cell_has_fact(
            d,
            p,
            a,
            k,
        ) by {
            lemma_exit_speaks(d, q, a, f, p, y);
            lemma_one_fact_covers_all(d, p, a, k, y);
        }
    } else {
        assert(leaves(d, p, a)) by {
            reveal(plan_keeps);
        }
        assert(f.exits[p] is None) by {
            lemma_exit_of(d, p, a, c, f);
            reveal(exit_is);
        }
        assert(says_none((k.leaves)(p)) && each_cell_has_fact(d, p, a, k)) by {
            reveal(says_none);
            reveal(each_cell_has_fact);
        }
    }
    reveal(kept_by);
}

/// **An entry fact in the form that the check compares is kept, cell by cell, by every plan.**
pub proof fn lemma_page_kept(d: DeploymentData, q: int, a: AssertData, f: PageFacts)
    requires
        page_kept(d, q, a, f.entry.c) && facts_are(d, a, f.entry.c, f),
    ensures
        kept_in_cells(d, q, a, page_kind(d, f)),
{
    reveal(page_kept);
    assert(is_page_fact(f.entry, a.den(), false)) by {
        reveal(facts_are);
    }
    lemma_page_speaks(f.entry);
    let (c, k) = (f.entry.c, served_kind(d, f));
    assert(cells_apart(c)) by {
        reveal(reads_page);
    }
    assert forall|p: int| 0 <= p < d.plans@.len() implies match #[trigger] (f.restores)(p) {
        Some(b) => restores_unit(d, q, a, c, p, b),
        None => kept_by(d, q, a, k, p),
    } by {
        lemma_which(d, q, a, f, p);
        assert(plan_by_cells(d, p, c)) by {
            reveal(all_plans_write_at_slots);
        }
        match (f.restores)(p) {
            Some(b) => lemma_page_restored(d, q, a, f.entry, p, b),
            None => {
                assert(plan_writes_at_slots(d, p, c)) by {
                    reveal(plan_keeps);
                    reveal(plan_by_cells);
                }
                lemma_kept_by(d, q, a, f, p);
            },
        }
    }
    lemma_kept_with_restores(d, q, a, k, f.restores);
}

} // verus!
