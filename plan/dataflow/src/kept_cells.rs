//! **One sentence for every value that requests keep between records**: pages, a window, a state in
//! a slot. `check_kept_cells` decides it for the paged values of a plan.
//!
//! A store has cells with numbers: cell `v` is row `v % pr` of unit `v / pr` (`PagedCacheLayout`),
//! and a slot is a unit of one row. A stored fact says, for a set of pairs (cell, key), that the
//! cell holds the value of the step that the key names. **Which pairs is all that a kind says**: a
//! list of them, read off the words of the record's tables (`PairList`). The rest is said once, of
//! points and not of terms, so it does not matter that a page's two facts find a cell by one table
//! and a slot's by two.
//!
//! What the plans say of a kept value (`kept_in_cells`):
//! 1. the entry fact speaks of exactly the pairs of the list `reads`, each exit fact about it of
//!    none but those of `leaves`, and together they tell all of these;
//! 2. an exit fact that speaks of a cell states all of it that the entry fact asks, at the same
//!    places (`states_cells`);
//! 3. each plan has the store's buffer; one whose list `leaves` is empty writes nothing there, and
//!    any other has such an exit fact;
//! 4. an event stores only into the cells of the list `stores`, read off the words where it starts
//!    (`stores_listed`).
//!
//! The lists are read off the words where a record starts, ends or stores. That those are the
//! record's own words is the session's to show. For a list that is read off a table after its
//! upload this needs that nobody writes the table in between.
//!
//! What it gives, with the store of cells (`coral_runtime_session_tables::cells`): an earlier
//! record left the pair (cell, step) that a record reads, its exit fact spoke of it, and nobody
//! wrote the cell since. So the entry fact has its source, for all kinds alike.
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, same_buffers};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::cached_position_bytes;
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- A point of a fact
/// A point of a stored fact in a memory, under a record's arguments.
pub ghost struct CellPoint {
    /// The memory.
    pub m: Mem,
    /// The arguments.
    pub args: Args,
    /// The point.
    pub pt: Point,
}

/// Point `x` of `a` counts, and all its cells lie in cell `v` of the store.
#[verifier::opaque]
pub open spec fn finds(a: MemAssert, c: PagedCacheLayout, x: CellPoint, v: int) -> bool {
    a matches MemAssert::Stores { view, .. } && {
        &&& 0 <= v && in_box(x.args, x.pt, view.rank, view.bounds) && guards_hold(
            x.m,
            x.args,
            x.pt,
            view.guards,
        ) && 0 < view.cells.len()
        &&& forall|k: int|
            0 <= k < view.cells.len() ==> (#[trigger] view.cells[k]).buffer == c.layout.pool && 0
                < view.cells[k].dtype.width && cell_addr(x.m, x.args, x.pt, view.cells[k]) is Some
                && cell_bytes(x.m, x.args, x.pt, view.cells[k]).subset_of(
                cached_position_bytes(x.args, c, v),
            )
    }
}

/// The key by which `a` names the step at `x`.
// verus-lint: allow(no-new-open-spec): two terms evaluated
pub open spec fn key_at(a: MemAssert, x: CellPoint) -> Option<ItemKey> {
    match (
        eval_affine(x.m, x.args, x.pt, a->Stores_target.group),
        eval_affine(x.m, x.args, x.pt, a->Stores_target.index),
    ) {
        (Some(g), Some(i)) => Some(ItemKey { group: g, index: i }),
        _ => None,
    }
}

/// `a1` at `x1` and `a0` at `x0` are about one element of one node's value, in the same bytes of
/// the store, decoded alike.
#[verifier::opaque]
pub open spec fn same_place(a1: MemAssert, x1: CellPoint, a0: MemAssert, x0: CellPoint) -> bool {
    match (a1, a0) {
        (
            MemAssert::Stores { view: v1, target: t1 },
            MemAssert::Stores { view: v0, target: t0 },
        ) => {
            &&& t1.node == t0.node && v1.codec == v0.codec && v1.cells.len() == v0.cells.len()
            &&& eval_affine(x1.m, x1.args, x1.pt, t1.element) == eval_affine(
                x0.m,
                x0.args,
                x0.pt,
                t0.element,
            )
            &&& eval_linear(x1.args, x1.pt, v1.lane) == eval_linear(x0.args, x0.pt, v0.lane)
            &&& forall|k: int|
                0 <= k < v1.cells.len() ==> (#[trigger] v1.cells[k]).buffer == v0.cells[k].buffer
                    && v1.cells[k].dtype == v0.cells[k].dtype && eval_affine(
                    x1.m,
                    x1.args,
                    x1.pt,
                    v1.cells[k].offset,
                ) == eval_affine(x0.m, x0.args, x0.pt, v0.cells[k].offset)
        },
        _ => false,
    }
}

// ---------------------------------------------------------------- The sentence
/// The pairs (cell, key) that a fact speaks of, read off the words of a memory: what a kind of
/// state says, and all that it says.
pub type PairList = spec_fn(Mem, Args) -> ISet<(int, ItemKey)>;

/// Where a record can be: which memories and arguments a fact is asked about. The words of the
/// tables are written there and in range, and the store has its address. The check of a record's
/// words gives it. A place where no record is makes every fact speak of every list
/// (`lemma_nowhere_says_nothing`) and is worth nothing: whoever uses the sentence has to prove the
/// place of the real record (`lemma_read_listed`).
pub type RecordPlace = spec_fn(Mem, Args) -> bool;

/// **The fact speaks of no pair that `l` has not**, wherever a record can be. And at every point of
/// its box each guard has a value, and so has the element: a word that is not there leaves no point
/// out in silence.
#[verifier::opaque]
pub open spec fn speaks_within(
    a: MemAssert,
    c: PagedCacheLayout,
    w: RecordPlace,
    l: PairList,
) -> bool {
    &&& a is Stores
    &&& forall|x: CellPoint|
        #![trigger in_box(x.args, x.pt, a->Stores_view.rank, a->Stores_view.bounds)]
        w(x.m, x.args) && in_box(x.args, x.pt, a->Stores_view.rank, a->Stores_view.bounds) ==> {
            &&& guards_defined(x.m, x.args, x.pt, a->Stores_view.guards) && eval_affine(
                x.m,
                x.args,
                x.pt,
                a->Stores_target.element,
            ) is Some
            &&& guards_hold(x.m, x.args, x.pt, a->Stores_view.guards) ==> exists|v: int| #[trigger]
                finds(a, c, x, v) && key_at(a, x) is Some && l(x.m, x.args).contains(
                    (v, key_at(a, x)->Some_0),
                )
        }
}

/// **The fact speaks of exactly the pairs of `l`**, wherever a record can be. A guard too few,
/// another row's word, a bound that leaves a row out and a cell that ends in the next unit each
/// give another set.
#[verifier::opaque]
pub open spec fn speaks_of(a: MemAssert, c: PagedCacheLayout, w: RecordPlace, l: PairList) -> bool {
    &&& speaks_within(a, c, w, l)
    &&& forall|m: Mem, args: Args, p: (int, ItemKey)|
        w(m, args) && #[trigger] l(m, args).contains(p) ==> exists|x: CellPoint|
            x.m == m && x.args == args && #[trigger] finds(a, c, x, p.0) && key_at(a, x) == Some(
                p.1,
            )
}

/// **An exit fact that speaks of a cell states all of it that the entry fact asks**: wherever `a1`
/// finds a cell that `a0` finds too, in another record, `a0` has a point at the same place, under
/// the same name.
#[verifier::opaque]
pub open spec fn states_cells(a1: MemAssert, a0: MemAssert, c: PagedCacheLayout) -> bool {
    forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(a1, c, x1, v) && #[trigger] finds(a0, c, z, v) ==> exists|x0: CellPoint|
            x0.m == z.m && x0.args == z.args && #[trigger] same_place(a1, x1, a0, x0) && finds(
                a0,
                c,
                x0,
                v,
            ) && key_at(a0, x0) == key_at(a0, z)
}

/// Exit fact `y` of plan `p` is about the value of `a` in the store.
// verus-lint: allow(no-new-open-spec): one node and one buffer
pub open spec fn about(
    d: DeploymentData,
    p: int,
    y: int,
    a: AssertData,
    c: PagedCacheLayout,
) -> bool {
    &&& 0 <= y < d.plans@[p].exit@.len()
    &&& d.plans@[p].exit@[y].den() matches MemAssert::Stores { view, target } && target.node
        == a.den()->Stores_target.node && 0 < view.cells.len() && view.cells[0].buffer
        == c.layout.pool
}

/// The cells that the events of a record store into, read off the words of a memory.
pub type CellList = spec_fn(Mem, Args) -> ISet<int>;

/// **Every event of plan `p` stores only into cells of `l`**, read off the words where the event
/// starts. (For a cell that lies in the buffer.)
#[verifier::opaque]
pub open spec fn stores_listed(d: Deployment, p: nat, c: PagedCacheLayout, l: CellList) -> bool {
    forall|u: int, j: int, args: Args, m: Mem, v: int, y: Addr|
        #![trigger contract_of(d, p, u).events[j], cached_position_bytes(args, c, v).contains(y), ints_hold(contract_of(d, p, u).events[j].int_pre, m, args)]
        0 <= u < d.plans[p as int].units.len() && 0 <= j < contract_of(d, p, u).events.len()
            && args_ok(d, p, args) && ints_hold(contract_of(d, p, u).events[j].int_pre, m, args)
            && 0 <= v && cached_position_bytes(args, c, v).subset_of(
            buffer_bytes(args, d.plans[p as int].frame, c.layout.pool),
        ) && cached_position_bytes(args, c, v).contains(y) && views_write_bytes(
            m,
            args,
            contract_of(d, p, u).events[j].writes,
        ).contains(y) ==> l(m, args).contains(v)
}

/// The list is empty, whatever the words.
#[verifier::opaque]
pub open spec fn says_none(l: PairList) -> bool {
    forall|m: Mem, args: Args| #[trigger] l(m, args) == ISet::<(int, ItemKey)>::empty()
}

/// What a kind says of a kept value: its store's cells, the pairs that a record reads and those
/// that it leaves, where a plan stores, and the units that a plan's kernels may read. A function of
/// the plans (`kept_cells_kind::page_kind`): the plan's side and the session's speak of one.
pub ghost struct KeptKind {
    /// The cells.
    pub cells: PagedCacheLayout,
    /// Where a record that has the entry fact can start.
    pub starts: RecordPlace,
    /// What the entry fact speaks of.
    pub reads: PairList,
    /// Where a record of a plan can end, by plan.
    pub ends: spec_fn(int) -> RecordPlace,
    /// What a plan's exit fact speaks of, by plan; nothing, where it has none about the value.
    pub leaves: spec_fn(int) -> PairList,
    /// Where a plan's events store, by plan.
    pub stores: spec_fn(int) -> CellList,
    /// The units that a plan's kernels may read, by plan, read off the words of a memory: those
    /// that the words of its tables name (a unit kind, `kept_unit_kind::named_units`), or those
    /// that hold a cell of its lists (a page kind, whose reads stay on its listed pages:
    /// `listed_units`).
    pub named: spec_fn(int) -> CellList,
}

/// **The units that hold a cell of `reads` or of `stores`**, `pr` cells a unit, read off one
/// memory: what a kind names whose kernels read only units of cells on its lists.
#[verifier::opaque]
pub open spec fn listed_units(pr: int, reads: PairList, stores: CellList) -> CellList {
    |m: Mem, args: Args|
        ISet::new(
            |u: int|
                (exists|q: (int, ItemKey)| #[trigger] reads(m, args).contains(q) && q.0 / pr == u)
                    || (exists|v: int| #[trigger] stores(m, args).contains(v) && v / pr == u),
        )
}

// ---------------------------------------------------------------- A store of a session
/// One store of a session as the plans see it: which one it is, how many units it has, and what the
/// plans say of the value kept there. Its cell number `v` lies in unit
/// `v / rows_per_page`, at cell `v % rows_per_page` of it.
pub ghost struct PlanStore {
    /// The store.
    pub store: int,
    /// How many units it has.
    pub units: int,
    /// Its cells in the plans' buffer, and the lists of pairs.
    pub kind: KeptKind,
}

/// `v` is the number of one of the store's cells.
// verus-lint: allow(no-new-open-spec): two bounds
pub open spec fn is_number(w: PlanStore, v: int) -> bool {
    0 <= v < w.kind.cells.rows_per_page * w.units
}

/// Every pair of the list is about a cell of the store, by a key that has a name.
#[verifier::opaque]
pub open spec fn in_store(w: PlanStore, names: Names, l: ISet<(int, ItemKey)>) -> bool {
    forall|q: (int, ItemKey)| #[trigger]
        l.contains(q) ==> is_number(w, q.0) && names.contains_key(q.1)
}

// ---------------------------------------------------------------- Each plan keeps it
/// Exit fact `y.0` of plan `p` is about the value, and speaks of pair `v` at the point `y.1`.
#[verifier::opaque]
pub open spec fn tells(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    y: (int, CellPoint),
    v: (int, ItemKey),
) -> bool {
    about(d, p, y.0, a, c) && finds(d.plans@[p].exit@[y.0].den(), c, y.1, v.0) && key_at(
        d.plans@[p].exit@[y.0].den(),
        y.1,
    ) == Some(v.1)
}

/// **Each pair of plan `p`'s list is told by one of its exit facts about the value.** A plan that
/// leaves a cell after each of several steps has a fact for each of them.
#[verifier::opaque]
pub open spec fn each_cell_has_fact(d: DeploymentData, p: int, a: AssertData, k: KeptKind) -> bool {
    forall|m: Mem, args: Args, v: (int, ItemKey)|
        (k.ends)(p)(m, args) && #[trigger] (k.leaves)(p)(m, args).contains(v) ==> exists|
            y: (int, CellPoint),
        |
            y.1.m == m && y.1.args == args && #[trigger] tells(d, p, a, k.cells, y, v)
}

/// Plan `p` against the kept value that entry fact `a` of plan `q` reads: its exit facts about it
/// speak of the pairs on its list and of no other, each states all that the entry fact asks of a
/// cell, and its events store where the kind says.
#[verifier::opaque]
pub open spec fn kept_by(d: DeploymentData, q: int, a: AssertData, k: KeptKind, p: int) -> bool {
    &&& same_buffers(d, q, p, a) && stores_listed(d.den(), p as nat, k.cells, (k.stores)(p))
    &&& leaves(d, p, a) && says_none((k.leaves)(p)) || exists|y: int| #[trigger]
        about(d, p, y, a, k.cells)
    &&& forall|y: int| #[trigger]
        about(d, p, y, a, k.cells) ==> speaks_within(
            d.plans@[p].exit@[y].den(),
            k.cells,
            (k.ends)(p),
            (k.leaves)(p),
        ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), k.cells)
    &&& each_cell_has_fact(d, p, a, k)
}

/// **The kept value that entry fact `a` of plan `q` reads is kept, cell by cell, by every plan.**
#[verifier::opaque]
pub open spec fn kept_in_cells(d: DeploymentData, q: int, a: AssertData, k: KeptKind) -> bool {
    speaks_of(a.den(), k.cells, k.starts, k.reads) && forall|p: int|
        0 <= p < d.plans@.len() ==> #[trigger] kept_by(d, q, a, k, p)
}

// ---------------------------------------------------------------- Every pair is listed
/// **What the plan reads is on the list**: each point of the fact that counts has its cell and its
/// key there. The store's proof rests on it, and no part of a store can give it.
pub proof fn lemma_read_listed(
    a: MemAssert,
    c: PagedCacheLayout,
    w: RecordPlace,
    l: PairList,
    x: CellPoint,
) -> (v: int)
    requires
        speaks_of(a, c, w, l),
        w(x.m, x.args),
        a matches MemAssert::Stores { view, .. } && in_box(x.args, x.pt, view.rank, view.bounds)
            && guards_hold(x.m, x.args, x.pt, view.guards),
    ensures
        finds(a, c, x, v) && key_at(a, x) is Some && l(x.m, x.args).contains(
            (v, key_at(a, x)->Some_0),
        ),
{
    reveal(speaks_of);
    reveal(speaks_within);
    choose|v: int| #[trigger]
        finds(a, c, x, v) && key_at(a, x) is Some && l(x.m, x.args).contains(
            (v, key_at(a, x)->Some_0),
        )
}

/// Planted: **a record that lists nothing** does not pass, if its fact has a point that counts,
/// where a record can be.
pub proof fn lemma_empty_list_refused(
    a: MemAssert,
    c: PagedCacheLayout,
    w: RecordPlace,
    l: PairList,
    x: CellPoint,
)
    requires
        w(x.m, x.args),
        a matches MemAssert::Stores { view, .. } && in_box(x.args, x.pt, view.rank, view.bounds)
            && guards_hold(x.m, x.args, x.pt, view.guards),
        l(x.m, x.args) == ISet::<(int, ItemKey)>::empty(),
    ensures
        !speaks_of(a, c, w, l),
{
    if speaks_of(a, c, w, l) {
        let v = lemma_read_listed(a, c, w, l, x);
    }
}

/// Planted: **a place where no record is** passes with any list, so the sentence with it says
/// nothing. It is refused where it is used: `lemma_read_listed` asks the place of the record.
pub proof fn lemma_nowhere_says_nothing(
    a: MemAssert,
    c: PagedCacheLayout,
    w: RecordPlace,
    l: PairList,
)
    requires
        a is Stores,
        forall|m: Mem, args: Args| !#[trigger] w(m, args),
    ensures
        speaks_of(a, c, w, l),
{
    reveal(speaks_of);
    reveal(speaks_within);
}

/// Planted: a list with one pair that no point of the fact has does not pass either.
pub proof fn lemma_longer_list_refused(
    a: MemAssert,
    c: PagedCacheLayout,
    w: RecordPlace,
    l: PairList,
    m: Mem,
    args: Args,
    p: (int, ItemKey),
)
    requires
        w(m, args),
        l(m, args).contains(p),
        forall|x: CellPoint|
            x.m == m && x.args == args && #[trigger] finds(a, c, x, p.0) ==> key_at(a, x) != Some(
                p.1,
            ),
    ensures
        !speaks_of(a, c, w, l),
{
    reveal(speaks_of);
    reveal(speaks_within);
}

/// Must pass: **a plan that keeps nothing of the store**, as one that loads the weights: it has the
/// buffer, writes nothing there, and its list is empty.
pub proof fn lemma_idle_plan_passes(d: DeploymentData, q: int, a: AssertData, k: KeptKind, p: int)
    requires
        same_buffers(d, q, p, a) && leaves(d, p, a),
        says_none((k.leaves)(p)) && stores_listed(d.den(), p as nat, k.cells, (k.stores)(p)),
        forall|y: int| !#[trigger] about(d, p, y, a, k.cells),
    ensures
        kept_by(d, q, a, k, p),
{
    assert(each_cell_has_fact(d, p, a, k)) by {
        reveal(says_none);
        reveal(each_cell_has_fact);
    }
    reveal(kept_by);
}

/// One exit fact that speaks of the whole list tells all of it.
pub proof fn lemma_one_fact_covers_all(
    d: DeploymentData,
    p: int,
    a: AssertData,
    k: KeptKind,
    y: int,
)
    requires
        about(d, p, y, a, k.cells) && speaks_of(
            d.plans@[p].exit@[y].den(),
            k.cells,
            (k.ends)(p),
            (k.leaves)(p),
        ),
    ensures
        speaks_within(d.plans@[p].exit@[y].den(), k.cells, (k.ends)(p), (k.leaves)(p))
            && each_cell_has_fact(d, p, a, k),
{
    let e = d.plans@[p].exit@[y].den();
    reveal(speaks_of);
    assert forall|m: Mem, args: Args, v: (int, ItemKey)|
        (k.ends)(p)(m, args) && #[trigger] (k.leaves)(p)(m, args).contains(v) implies exists|
        z: (int, CellPoint),
    |
        z.1.m == m && z.1.args == args && #[trigger] tells(d, p, a, k.cells, z, v) by {
        let x = choose|x: CellPoint|
            x.m == m && x.args == args && #[trigger] finds(e, k.cells, x, v.0) && key_at(e, x)
                == Some(v.1);
        assert(tells(d, p, a, k.cells, (y, x), v)) by {
            reveal(tells);
        }
    }
    reveal(each_cell_has_fact);
}

// ---------------------------------------------------------------- One proof for pages and slots
/// Which coordinates of a point say the element; the others say the cell and the step. A page's
/// fact: coordinate 1. A slot's: all but 0.
pub type Elements = spec_fn(int) -> bool;

/// The element of `p1` in the cell of `z`.
// verus-lint: allow(no-new-open-spec): one sequence
pub open spec fn mixed(p1: Point, z: Point, els: Elements) -> Point {
    Seq::new(
        z.len(),
        |i: int|
            if els(i) {
                p1[i]
            } else {
                z[i]
            },
    )
}

/// Where cell `v` starts in the store's buffer.
// verus-lint: allow(no-new-open-spec): the number that cached_position_bytes starts at
pub open spec fn cell_start(c: PagedCacheLayout, v: int) -> int {
    c.base + c.layout.page_bytes * (v / c.rows_per_page) + c.layout.row_bytes * (v
        % c.rows_per_page)
}

/// `l` reads the element only.
#[verifier::opaque]
pub open spec fn of_element(l: Linear, els: Elements) -> bool {
    forall|args1: Args, args0: Args, p1: Point, z: Point|
        p1.len() == z.len() ==> #[trigger] eval_linear(args1, p1, l) == #[trigger] eval_linear(
            args0,
            mixed(p1, z, els),
            l,
        )
}

/// **The fact is laid out by cells**: where it finds cell `v`, its bytes lie at the cell's start
/// and a place that the element alone says.
#[verifier::opaque]
pub open spec fn laid_out(
    a: MemAssert,
    c: PagedCacheLayout,
    els: Elements,
    place: Seq<Linear>,
) -> bool {
    a matches MemAssert::Stores { view, .. } && view.cells.len() == place.len() && (forall|k: int|
        0 <= k < place.len() ==> of_element(#[trigger] place[k], els)) && forall|
        x: CellPoint,
        v: int,
        k: int,
    |
        #![trigger finds(a, c, x, v), place[k]]
        finds(a, c, x, v) && 0 <= k < place.len() ==> (eval_linear(
            x.args,
            x.pt,
            place[k],
        ) matches Some(at) && eval_affine(x.m, x.args, x.pt, view.cells[k].offset) == Some(
            cell_start(c, v) + at,
        ))
}

/// **Any element of a cell that `a0` finds is at a point of `a0` too**, under the same name: its
/// box is one of elements beside one of cells, and neither a guard nor the key reads the element.
/// `a1` gives the elements.
#[verifier::opaque]
pub open spec fn whole_cells(
    a1: MemAssert,
    a0: MemAssert,
    c: PagedCacheLayout,
    els: Elements,
    place: Seq<Linear>,
) -> bool {
    match (a1, a0) {
        (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) => forall|
            x1: CellPoint,
            z: CellPoint,
            v: int,
        | #[trigger]
            finds(a1, c, x1, v) && #[trigger] finds(a0, c, z, v) ==> {
                let x0 = CellPoint { pt: mixed(x1.pt, z.pt, els), ..z };
                &&& x1.pt.len() == z.pt.len() && in_box(x0.args, x0.pt, v0.rank, v0.bounds)
                    && guards_hold(x0.m, x0.args, x0.pt, v0.guards)
                &&& key_at(a0, x0) == key_at(a0, z)
                &&& forall|k: int|
                    0 <= k < place.len() ==> (eval_linear(
                        x0.args,
                        x0.pt,
                        #[trigger] place[k],
                    ) matches Some(at) && eval_affine(x0.m, x0.args, x0.pt, v0.cells[k].offset)
                        == Some(cell_start(c, v) + at))
            },
        _ => false,
    }
}

/// The two facts are about one node's value, decoded alike, and say the element by the same terms.
#[verifier::opaque]
pub open spec fn same_value(a1: MemAssert, a0: MemAssert, els: Elements) -> bool {
    match (a1, a0) {
        (
            MemAssert::Stores { view: v1, target: t1 },
            MemAssert::Stores { view: v0, target: t0 },
        ) => {
            &&& t1.node == t0.node && t1.element == t0.element && t1.element.words.len() == 0
                && of_element(t1.element.linear, els)
            &&& v1.codec == v0.codec && v1.lane == v0.lane && of_element(v1.lane, els)
                && v1.cells.len() == v0.cells.len()
            &&& forall|k: int|
                0 <= k < v1.cells.len() ==> (#[trigger] v1.cells[k]).buffer == v0.cells[k].buffer
                    && v1.cells[k].dtype == v0.cells[k].dtype
        },
        _ => false,
    }
}

/// A term without words has the value of its linear part.
proof fn lemma_no_words(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == eval_linear(args, pt, a.linear),
{
    reveal_with_fuel(sum_words, 1);
}

/// Bytes at one offset in a buffer lie in cell `v` under both records' arguments, or under neither.
proof fn lemma_in_cell(c: PagedCacheLayout, args1: Args, args0: Args, v: int, at: int, w: nat)
    requires
        0 < w,
        byte_range(addr_plus(args1.base[c.layout.pool], at), w).subset_of(
            cached_position_bytes(args1, c, v),
        ),
    ensures
        byte_range(addr_plus(args0.base[c.layout.pool], at), w).subset_of(
            cached_position_bytes(args0, c, v),
        ),
{
    let (b1, b0) = (args1.base[c.layout.pool], args0.base[c.layout.pool]);
    let (r1, start) = (cached_position_bytes(args1, c, v), cell_start(c, v));
    let (lo, hi) = (addr_plus(b1, at), addr_plus(b1, at + w - 1));
    assert(byte_range(addr_plus(b1, at), w).contains(lo) && byte_range(
        addr_plus(b1, at),
        w,
    ).contains(hi));
    assert(r1.contains(lo) && r1.contains(hi));
    assert(start <= at && at + w <= start + (c.layout.elements_per_row
        * c.layout.cell_type.width) as nat);
    assert forall|x: Addr|
        byte_range(addr_plus(b0, at), w).contains(x) implies cached_position_bytes(
        args0,
        c,
        v,
    ).contains(x) by {}
}

/// The element of `x1` in the cell of `z` lies at the same place.
proof fn lemma_mixed_place(
    a1: MemAssert,
    a0: MemAssert,
    c: PagedCacheLayout,
    els: Elements,
    place: Seq<Linear>,
    at: (CellPoint, CellPoint, int),
)
    requires
        laid_out(a1, c, els, place) && whole_cells(a1, a0, c, els, place) && same_value(
            a1,
            a0,
            els,
        ),
        finds(a1, c, at.0, at.2) && finds(a0, c, at.1, at.2),
    ensures
        same_place(a1, at.0, a0, CellPoint { pt: mixed(at.0.pt, at.1.pt, els), ..at.1 }),
{
    let (x1, z, v) = at;
    let x0 = CellPoint { pt: mixed(x1.pt, z.pt, els), ..z };
    reveal(same_value);
    let (v1, t1, v0, t0) = (a1->Stores_view, a1->Stores_target, a0->Stores_view, a0->Stores_target);
    assert(x1.pt.len() == z.pt.len()) by {
        reveal(whole_cells);
    }
    assert(v1.cells.len() == place.len()) by {
        reveal(laid_out);
    }
    assert forall|k: int| 0 <= k < v1.cells.len() implies eval_affine(
        x1.m,
        x1.args,
        x1.pt,
        (#[trigger] v1.cells[k]).offset,
    ) == eval_affine(x0.m, x0.args, x0.pt, v0.cells[k].offset) by {
        reveal(whole_cells);
        reveal(laid_out);
        reveal(of_element);
        assert(of_element(place[k], els));
        assert(eval_linear(x1.args, x1.pt, place[k]) == eval_linear(x0.args, x0.pt, place[k]));
    }
    lemma_no_words(x1.m, x1.args, x1.pt, t1.element);
    lemma_no_words(x0.m, x0.args, x0.pt, t0.element);
    assert(eval_linear(x1.args, x1.pt, v1.lane) == eval_linear(x0.args, x0.pt, v1.lane)
        && eval_linear(x1.args, x1.pt, t1.element.linear) == eval_linear(
        x0.args,
        x0.pt,
        t1.element.linear,
    )) by {
        reveal(of_element);
    }
    reveal(same_place);
}

/// It is a point of `a0`, in the cell of `z`.
proof fn lemma_mixed_found(
    a1: MemAssert,
    a0: MemAssert,
    c: PagedCacheLayout,
    els: Elements,
    place: Seq<Linear>,
    at: (CellPoint, CellPoint, int),
)
    requires
        whole_cells(a1, a0, c, els, place) && same_place(
            a1,
            at.0,
            a0,
            CellPoint { pt: mixed(at.0.pt, at.1.pt, els), ..at.1 },
        ),
        finds(a1, c, at.0, at.2) && finds(a0, c, at.1, at.2),
    ensures
        finds(a0, c, CellPoint { pt: mixed(at.0.pt, at.1.pt, els), ..at.1 }, at.2),
        key_at(a0, CellPoint { pt: mixed(at.0.pt, at.1.pt, els), ..at.1 }) == key_at(a0, at.1),
{
    let (x1, z, v) = at;
    let x0 = CellPoint { pt: mixed(x1.pt, z.pt, els), ..z };
    let (v1, v0) = (a1->Stores_view, a0->Stores_view);
    assert(in_box(x0.args, x0.pt, v0.rank, v0.bounds) && guards_hold(
        x0.m,
        x0.args,
        x0.pt,
        v0.guards,
    ) && key_at(a0, x0) == key_at(a0, z)) by {
        reveal(whole_cells);
    }
    reveal(finds);
    reveal(same_place);
    assert forall|k: int| 0 <= k < v0.cells.len() implies (#[trigger] v0.cells[k]).buffer
        == c.layout.pool && 0 < v0.cells[k].dtype.width && cell_addr(
        x0.m,
        x0.args,
        x0.pt,
        v0.cells[k],
    ) is Some && cell_bytes(x0.m, x0.args, x0.pt, v0.cells[k]).subset_of(
        cached_position_bytes(x0.args, c, v),
    ) by {
        assert(v1.cells[k].buffer == c.layout.pool);
        let at = eval_affine(x1.m, x1.args, x1.pt, v1.cells[k].offset)->Some_0;
        assert(cell_addr(z.m, z.args, z.pt, v0.cells[k]) is Some);
        lemma_in_cell(c, x1.args, x0.args, v, at, v0.cells[k].dtype.width);
    }
}

/// **Two facts laid out by the same cells, of which the exit's holds whole cells, are as
/// `states_cells` asks.** It holds of a page's two facts, which have the same terms, and of a
/// slot's, which find the cell by two tables.
pub proof fn lemma_states_cells(
    a1: MemAssert,
    a0: MemAssert,
    c: PagedCacheLayout,
    els: Elements,
    place: Seq<Linear>,
)
    requires
        laid_out(a1, c, els, place),
        whole_cells(a1, a0, c, els, place),
        same_value(a1, a0, els),
    ensures
        states_cells(a1, a0, c),
{
    reveal(states_cells);
    assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(a1, c, x1, v) && #[trigger] finds(a0, c, z, v) implies exists|x0: CellPoint|
        x0.m == z.m && x0.args == z.args && #[trigger] same_place(a1, x1, a0, x0) && finds(
            a0,
            c,
            x0,
            v,
        ) && key_at(a0, x0) == key_at(a0, z) by {
        lemma_mixed_place(a1, a0, c, els, place, (x1, z, v));
        lemma_mixed_found(a1, a0, c, els, place, (x1, z, v));
        assert(same_place(a1, x1, a0, CellPoint { pt: mixed(x1.pt, z.pt, els), ..z }));
    }
}

} // verus!
