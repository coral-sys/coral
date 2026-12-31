//! **What a plan loads from a page pool by the plan alone lies in the pages that the store
//! reserves** (`reserved_pages_right`), checked once when the session opens.
//!
//! Some kernels load a page whatever their list says, for example the last row of page 0 for an
//! entry that names no row. The kernel's contract states such a load as a read at a fixed place. No
//! request may own that page, so the store reserves it (`StoreShape::reserved_pages`), and this
//! check compares the two. A load of this kind from any other buffer must be from one that shares
//! no byte with a pool.
//!
//! The view's guards count for one question only: whether two of them say that a word of memory
//! names the page (`row_named`), as a word in the offset does. In every other case the view's whole
//! box counts. That a page named by a word is the request's own follows from neither: it rests on
//! the kernels' contracts.
//!
//! A plan that copies pages names them by its record's numbers, and a request or the prefix cache
//! holds them, so this check leaves it out. A reserved page that no plan loads in this way is
//! refused too, so a store without such a reader loses no page.
use crate::session::opened_plans::PlanOpened;
use named::check_row_named;
use coral_runtime_session_tables::ids::StoreShape;
use coral_plan_ir::data::{CellData, DeploymentData, FrameData, ViewData};
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_analysis::box_ranges::check_cell_in_prefix;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::pools::pools_den,
    named::row_named,
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_ir::data::linears_den,
    coral_plan_ir::facts::lemma_event_den,
    coral_plan_ir::place::tiles_apart,
    coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    coral_plan_analysis::{box_ranges::lies_in, inside::lemma_frame_params},
    coral_plan_dataflow::kept_cache_writes::PagedCacheLayout,
    coral_spec::execution::plan_verifier::{args_ok, contract_of, Deployment},
    coral_spec::execution::memory::{eval_linear, in_box, Args, BufferId, Cell, Point, View},
    vstd::view::View as _, // the trait behind `@`, which `execution::memory::View` hides
};

pub mod named;
pub use refusal::ReservedPagesRefused;

/// Why the reserved pages were refused, in a module of its own: Verus generates undocumented
/// accessors for a variant that carries data, so the module allows that and holds nothing else.
mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why a session's stores were refused for the pages that they reserve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReservedPagesRefused {
    /// Unit `unit` of plan `plan` loads by the plan alone outside the pages that store `store`
    /// reserves, where a request may have a page.
    Short { plan: usize, unit: usize, store: usize },
    /// The unit loads from the pages of store `store`, and its offset counts two or more words,
    /// which may cancel each other.
    Words { plan: usize, unit: usize, store: usize },
    /// The unit loads by the plan alone from another buffer than that of cache `cache`, and the
    /// two may share bytes.
    Shared { plan: usize, unit: usize, cache: usize },
    /// Store `store` reserves a page and no plan loads it.
    Unused { store: usize },
    /// Store `store` reserves more than one page, or all of its pages.
    Pages { store: usize },
}

} // verus!
}

verus! {

/// Cell `x` has no word of memory in its offset, or each counts 0 times.
#[verifier::opaque]
pub open spec fn by_plan_alone(x: Cell) -> bool {
    forall|i: int| 0 <= i < x.offset.words.len() ==> (#[trigger] x.offset.words[i]).0 == 0
}

/// Exactly one word in the offset of cell `x` counts. Two could cancel each other, and would then
/// name no place.
#[verifier::opaque]
pub open spec fn by_one_word(x: Cell) -> bool {
    exists|i: int|
        0 <= i < x.offset.words.len() && (#[trigger] x.offset.words[i]).0 != 0 && forall|j: int|
            0 <= j < x.offset.words.len() && j != i ==> (#[trigger] x.offset.words[j]).0 == 0
}

/// **Cell `x` of view `v` lies in the first `reserved_pages` pages of cache `c`, at every point of
/// the view's box**, for all arguments that plan `q` admits.
#[verifier::opaque]
pub open spec fn in_reserved_pages(
    d: Deployment,
    q: nat,
    v: View,
    x: Cell,
    c: PagedCacheLayout,
    reserved_pages: int,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger args_ok(d, q, args), in_box(args, pt, v.rank, v.bounds)]
        args_ok(d, q, args) && in_box(args, pt, v.rank, v.bounds) ==> (eval_linear(
            args,
            pt,
            x.offset.linear,
        ) matches Some(o) ==> 0 <= o && o + x.dtype.width <= reserved_pages * c.layout.page_bytes)
}

/// **The loads of plan `q` that go by the plan alone, against cache `c`**: a load from the cache's
/// buffer lies in its first `reserved_pages` pages, or two guards say that a word names its page. A
/// load from any other buffer is from one that shares no byte with the cache's. A load whose offset
/// counts two or more words must be from such a buffer too.
#[verifier::opaque]
pub open spec fn plan_reserved_pages_right(
    d: Deployment,
    q: nat,
    ps: Seq<(PagedCacheLayout, int)>,
    c: int,
    reserved_pages: int,
) -> bool {
    forall|u: int, j: int, v: int, x: int|
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= v < contract_of(d, q, u).events[j].reads.len() && 0 <= x < contract_of(
            d,
            q,
            u,
        ).events[j].reads[v].cells.len() ==> {
            let (w, a) = (
                contract_of(d, q, u).events[j].reads[v],
                #[trigger] contract_of(d, q, u).events[j].reads[v].cells[x],
            );
            &&& by_plan_alone(a) ==> if a.buffer == ps[c].0.layout.pool {
                row_named(d.plans[q as int].frame, w, a, ps[c].0.layout.page_bytes)
                    || in_reserved_pages(d, q, w, a, ps[c].0, reserved_pages)
            } else {
                tiles_apart(d.plans[q as int].frame, a.buffer, ps[c].0.layout.pool)
            }
            &&& !by_plan_alone(a) && !by_one_word(a) ==> a.buffer != ps[c].0.layout.pool
                && tiles_apart(d.plans[q as int].frame, a.buffer, ps[c].0.layout.pool)
        }
}

/// **`plan_reserved_pages_right` for every cache and every plan except those that copy a page by
/// their record's numbers**, with the reserved pages of the cache's store. Each store also has
/// pages that are not reserved.
#[verifier::opaque]
pub open spec fn reserved_pages_right<U>(
    d: Deployment,
    opened: Seq<PlanOpened<U>>,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    &&& forall|c: int|
        0 <= c < ps.len() ==> stores.0[#[trigger] stores.1[c]].reserved_pages
            < stores.0[stores.1[c]].units
    &&& forall|q: int, c: int|
        0 <= q < opened.len() && 0 <= c < ps.len() && !(
        opened[q].spec_plan_invocation_kind() is Copies) ==> #[trigger] plan_reserved_pages_right(
            d,
            q as nat,
            ps,
            c,
            stores.0[stores.1[c]].reserved_pages as int,
        )
}

// ---------------------------------------------------------------- Of the plans' data
/// How many pages the store of cache `c` reserves.
// verus-lint: allow(no-new-open-spec): two lookups
pub open spec fn reserved_pages_of(stores: (Seq<StoreShape>, Seq<int>), c: int) -> int {
    stores.0[stores.1[c]].reserved_pages as int
}

/// The stores, and the store of each cache, as a statement reads them.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn stores_den(s: (Vec<StoreShape>, Vec<usize>)) -> (Seq<StoreShape>, Seq<int>) {
    (s.0@, s.1@.map_values(|x: usize| x as int))
}

/// `by_plan_alone`, for the plans' data.
spec fn plain_cell(x: CellData) -> bool {
    forall|i: int| 0 <= i < x.offset.words@.len() ==> (#[trigger] x.offset.words@[i]).0 == 0
}

/// What `plan_reserved_pages_right` says of cell `x` of view `v`, for cache `c` with
/// `reserved_pages` reserved pages.
spec fn cell_reserved_pages_right(
    f: FrameData,
    v: ViewData,
    x: CellData,
    c: PagedCacheLayout,
    reserved_pages: int,
) -> bool {
    if c.layout.pool.0 == x.buffer.0 {
        row_named(f.den(), v.den(), x.den(), c.layout.page_bytes) || lies_in(
            f,
            linears_den(v.bounds@),
            x,
            reserved_pages * c.layout.page_bytes,
        )
    } else {
        tiles_apart(f.den(), BufferId(x.buffer.0 as nat), c.layout.pool)
    }
}

/// Cell `x` is from another buffer than that of cache `c`, and shares no byte with it.
spec fn cell_apart(f: FrameData, x: CellData, c: PagedCacheLayout) -> bool {
    c.layout.pool.0 != x.buffer.0 && tiles_apart(
        f.den(),
        BufferId(x.buffer.0 as nat),
        c.layout.pool,
    )
}

/// `cell_reserved_pages_right` for every cache. A cell whose offset counts two or more words is
/// apart from every cache's buffer.
#[verifier::opaque]
spec fn cell_clear(
    f: FrameData,
    v: ViewData,
    x: CellData,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    &&& plain_cell(x) ==> forall|c: int|
        0 <= c < ps.len() ==> cell_reserved_pages_right(
            f,
            v,
            x,
            (#[trigger] ps[c]).0,
            reserved_pages_of(stores, c),
        )
    &&& !plain_cell(x) && !by_one_word(x.den()) ==> forall|c: int|
        0 <= c < ps.len() ==> cell_apart(f, x, (#[trigger] ps[c]).0)
}

/// `cell_clear` for every cell of the view.
#[verifier::opaque]
spec fn view_clear(
    f: FrameData,
    v: ViewData,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    forall|x: int| 0 <= x < v.cells@.len() ==> cell_clear(f, v, #[trigger] v.cells@[x], ps, stores)
}

/// `view_clear` for every view that unit `u` of plan `q` reads.
#[verifier::opaque]
spec fn unit_clear(
    d: DeploymentData,
    q: int,
    u: int,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    let es = d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@;
    forall|j: int, v: int|
        0 <= j < es.len() && 0 <= v < es[j].reads@.len() ==> view_clear(
            d.plans@[q].frame,
            #[trigger] es[j].reads@[v],
            ps,
            stores,
        )
}

/// `unit_clear` for every unit of plan `q`.
#[verifier::opaque]
spec fn plan_clear(
    d: DeploymentData,
    q: int,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_clear(d, q, u, ps, stores)
}

/// What `cell_clear` gives for one cell, stated for the deployment.
proof fn lemma_cell_in_reserved_pages(
    d: DeploymentData,
    q: int,
    v: ViewData,
    x: int,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
    c: int,
)
    requires
        0 <= q < d.plans@.len() && 0 <= x < v.cells@.len() && 0 <= c < ps.len() && cell_clear(
            d.plans@[q].frame,
            v,
            v.cells@[x],
            ps,
            stores,
        ),
        ps[c].0.layout.pool.0 == v.cells@[x].buffer.0 && plain_cell(v.cells@[x]),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
    ensures
        row_named(d.plans@[q].frame.den(), v.den(), v.cells@[x].den(), ps[c].0.layout.page_bytes)
            || in_reserved_pages(
            d.den(),
            q as nat,
            v.den(),
            v.cells@[x].den(),
            ps[c].0,
            reserved_pages_of(stores, c),
        ),
{
    if row_named(d.plans@[q].frame.den(), v.den(), v.cells@[x].den(), ps[c].0.layout.page_bytes) {
        reveal(cell_clear);
        return;
    }
    reveal(cell_clear);
    reveal(in_reserved_pages);
    let (f, cell, dd) = (d.plans@[q].frame, v.cells@[x], d.den());
    let (bs, end) = (
        linears_den(v.bounds@),
        reserved_pages_of(stores, c) * ps[c].0.layout.page_bytes,
    );
    assert(cell_reserved_pages_right(f, v, cell, ps[c].0, reserved_pages_of(stores, c)));
    assert(v.den().bounds == bs && v.den().rank == v.rank) by {
        reveal(ViewData::den);
    }
    assert forall|args: Args, pt: Point|
        #![trigger args_ok(dd, q as nat, args), in_box(args, pt, v.den().rank, v.den().bounds)]
        args_ok(dd, q as nat, args) && in_box(args, pt, v.den().rank, v.den().bounds) implies (
    eval_linear(args, pt, cell.den().offset.linear) matches Some(o) ==> 0 <= o && o
        + cell.den().dtype.width <= end) by {
        lemma_frame_params(dd, q as nat, args, f);
        assert(coral_plan_analysis::room::at_box(args, pt, bs));
        reveal(lies_in);
        assert(eval_linear(args, pt, cell.offset.linear.den()) is Some);
    }
}

/// **If a plan's data pass (`plan_clear`), the plan meets the statement**, for each cache.
proof fn lemma_plan_reserved_pages_right(
    d: DeploymentData,
    q: int,
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
    c: int,
)
    requires
        input_bounds_ok(d) && 0 <= q < d.plans@.len() && 0 <= c < ps.len() && plan_clear(
            d,
            q,
            ps,
            stores,
        ),
    ensures
        plan_reserved_pages_right(d.den(), q as nat, ps, c, reserved_pages_of(stores, c)),
{
    reveal(plan_reserved_pages_right);
    let (dd, p) = (d.den(), d.plans@[q]);
    lemma_plan_den(p);
    assert(dd.plans[q] == p.den());
    assert forall|u: int, j: int, v: int, x: int|
        0 <= u < dd.plans[q].units.len() && 0 <= j < contract_of(dd, q as nat, u).events.len() && 0
            <= v < contract_of(dd, q as nat, u).events[j].reads.len() && 0 <= x < contract_of(
            dd,
            q as nat,
            u,
        ).events[j].reads[v].cells.len() implies {
        let (w, a) = (
            contract_of(dd, q as nat, u).events[j].reads[v],
            #[trigger] contract_of(dd, q as nat, u).events[j].reads[v].cells[x],
        );
        &&& by_plan_alone(a) ==> if a.buffer == ps[c].0.layout.pool {
            row_named(dd.plans[q].frame, w, a, ps[c].0.layout.page_bytes) || in_reserved_pages(
                dd,
                q as nat,
                w,
                a,
                ps[c].0,
                reserved_pages_of(stores, c),
            )
        } else {
            tiles_apart(dd.plans[q].frame, a.buffer, ps[c].0.layout.pool)
        }
        &&& !by_plan_alone(a) && !by_one_word(a) ==> a.buffer != ps[c].0.layout.pool && tiles_apart(
            dd.plans[q].frame,
            a.buffer,
            ps[c].0.layout.pool,
        )
    } by {
        lemma_bounds_unit(d, q, u);
        lemma_unit_contract(d, q, u);
        let k = d.contracts@[p.units@[u].contract.0 as int];
        lemma_contract_den(k);
        lemma_event_den(k.events@[j]);
        let view = k.events@[j].reads@[v];
        assert(contract_of(dd, q as nat, u).events[j].reads[v] == view.den());
        assert(view.den().cells.len() == view.cells@.len() && view.den().cells[x]
            == view.cells@[x].den()) by {
            reveal(ViewData::den);
        }
        assert(cell_clear(p.frame, view, view.cells@[x], ps, stores)) by {
            assert(unit_clear(d, q, u, ps, stores)) by {
                reveal(plan_clear);
            }
            reveal(unit_clear);
            reveal(view_clear);
        }
        let (y, a) = (view.cells@[x], view.cells@[x].den());
        if by_plan_alone(a) {
            reveal(by_plan_alone);
            assert forall|i: int| 0 <= i < y.offset.words@.len() implies (
            #[trigger] y.offset.words@[i]).0 == 0 by {
                assert(a.offset.words[i].0 == y.offset.words@[i].0);
            }
            if a.buffer == ps[c].0.layout.pool {
                lemma_cell_in_reserved_pages(d, q, view, x, ps, stores, c);
            } else {
                assert(ps[c].0.layout.pool.0 != y.buffer.0);
                assert(cell_reserved_pages_right(
                    p.frame,
                    view,
                    y,
                    ps[c].0,
                    reserved_pages_of(stores, c),
                )) by {
                    reveal(cell_clear);
                }
            }
        } else if !by_one_word(a) {
            assert(!plain_cell(y)) by {
                reveal(by_plan_alone);
                let i = choose|i: int|
                    0 <= i < a.offset.words.len() && (#[trigger] a.offset.words[i]).0 != 0;
                assert(y.offset.words@[i].0 == a.offset.words[i].0);
            }
            assert(cell_apart(p.frame, y, ps[c].0)) by {
                reveal(cell_clear);
            }
        }
    }
}

// ---------------------------------------------------------------- The check
/// How many words the cell's offset counts: none, one, or more.
enum WordCount {
    None,
    One,
    More,
}

/// How many words of the cell's offset count, that is, are counted other than 0 times.
fn counted(x: &CellData) -> (r: WordCount)
    ensures
        r is None <==> plain_cell(*x),
        r is One ==> by_one_word(x.den()),
{
    let ws = &x.offset.words;
    let ghost dw = x.den().offset.words;
    let mut one: Option<usize> = None;
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            i <= ws@.len() && *ws == x.offset.words && dw == x.den().offset.words && dw.len()
                == ws@.len(),
            one is None ==> forall|k: int| 0 <= k < i ==> (#[trigger] ws@[k]).0 == 0,
            one matches Some(o) ==> o < i && ws@[o as int].0 != 0 && dw[o as int].0 != 0 && forall|
                k: int,
            |
                0 <= k < i && k != o ==> (#[trigger] dw[k]).0 == 0,
        decreases ws@.len() - i,
    {
        assert(dw[i as int].0 == ws@[i as int].0);
        if ws[i].0 != 0 {
            if one.is_some() {
                assert(!plain_cell(*x));
                return WordCount::More;
            }
            proof {
                assert forall|k: int| 0 <= k < i implies (#[trigger] dw[k]).0 == 0 by {
                    assert(ws@[k].0 == 0);
                }
            }
            one = Some(i);
        }
        i += 1;
    }
    match one {
        None => WordCount::None,
        Some(o) => {
            proof {
                reveal(by_one_word);
                assert(dw[o as int].0 != 0);
            }
            WordCount::One
        },
    }
}

/// The caches of the session, each with the units of its store. The stores, and the store of each
/// cache.
struct ReservedPagesCheck<'a> {
    pools: &'a [(PagedCacheLayoutData, u32)],
    stores: &'a (Vec<StoreShape>, Vec<usize>),
}

impl ReservedPagesCheck<'_> {
    /// Each cache has a store.
    spec fn wf(self) -> bool {
        self.stores.1@.len() == self.pools@.len() && forall|c: int|
            0 <= c < self.pools@.len() ==> (#[trigger] self.stores.1@[c]) < self.stores.0@.len()
    }

    /// Checks one cell of a view that unit `at.1` of plan `at.0` reads. `seen`: the stores from
    /// which some load reads a reserved page.
    fn check_cell(
        &self,
        f: &FrameData,
        v: &ViewData,
        x: usize,
        at: (usize, usize),
        seen: &mut Vec<bool>,
    ) -> (r: Result<(), ReservedPagesRefused>)
        requires
            self.wf() && x < v.cells@.len() && old(seen)@.len() == self.stores.0@.len(),
        ensures
            final(seen)@.len() == old(seen)@.len(),
            r is Ok ==> cell_clear(
                *f,
                *v,
                v.cells@[x as int],
                pools_den(self.pools@),
                stores_den(*self.stores),
            ),
    {
        let ghost (ps, st) = (pools_den(self.pools@), stores_den(*self.stores));
        let cell = &v.cells[x];
        let b = cell.buffer.0;
        let plain = match counted(cell) {
            WordCount::None => true,
            WordCount::More => false,
            WordCount::One => {
                proof {
                    reveal(cell_clear);
                }
                return Ok(());
            },
        };
        let mut c: usize = 0;
        while c < self.pools.len()
            invariant
                self.wf() && c <= self.pools@.len() && ps == pools_den(self.pools@) && st
                    == stores_den(*self.stores) && b == cell.buffer.0 && seen@.len() == old(
                    seen,
                )@.len() == self.stores.0@.len(),
                plain == plain_cell(*cell),
                forall|i: int|
                    0 <= i < c ==> if plain {
                        cell_reserved_pages_right(
                            *f,
                            *v,
                            *cell,
                            (#[trigger] ps[i]).0,
                            reserved_pages_of(st, i),
                        )
                    } else {
                        cell_apart(*f, *cell, ps[i].0)
                    },
            decreases self.pools@.len() - c,
        {
            let (g, s) = (&self.pools[c].0.layout, self.stores.1[c]);
            if g.pool.0 == b {
                if !plain {
                    return Err(ReservedPagesRefused::Words { plan: at.0, unit: at.1, store: s });
                }
                let reserved_pages = self.stores.0[s].reserved_pages;
                let end = (reserved_pages as i128).checked_mul(g.page_bytes as i128);
                let inside = match end {
                    Some(end) => check_cell_in_prefix(f, &v.bounds, cell, end),
                    None => false,
                };
                if !check_row_named(f, v, cell, g.page_bytes) {
                    if !inside {
                        return Err(
                            ReservedPagesRefused::Short { plan: at.0, unit: at.1, store: s },
                        );
                    }
                    seen.set(s, true);
                }
            } else if !check_tiles_apart(f, b, g.pool.0) {
                return Err(ReservedPagesRefused::Shared { plan: at.0, unit: at.1, cache: c });
            }
            c += 1;
        }
        proof {
            reveal(cell_clear);
        }
        Ok(())
    }

    /// Checks every load of unit `u` of plan `q`.
    fn check_unit(&self, d: &DeploymentData, q: usize, u: usize, seen: &mut Vec<bool>) -> (r:
        Result<(), ReservedPagesRefused>)
        requires
            self.wf() && old(seen)@.len() == self.stores.0@.len() && input_bounds_ok(*d) && q
                < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        ensures
            final(seen)@.len() == old(seen)@.len(),
            r is Ok ==> unit_clear(
                *d,
                q as int,
                u as int,
                pools_den(self.pools@),
                stores_den(*self.stores),
            ),
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let f = &d.plans[q].frame;
        let c = d.plans[q].units[u].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        let es = &d.contracts[c as usize].events;
        let ghost (ps, st) = (pools_den(self.pools@), stores_den(*self.stores));
        let mut j: usize = 0;
        while j < es.len()
            invariant
                self.wf() && seen@.len() == old(seen)@.len() == self.stores.0@.len() && j
                    <= es@.len() && ps == pools_den(self.pools@) && st == stores_den(*self.stores),
                forall|i: int, v: int|
                    0 <= i < j && 0 <= v < es@[i].reads@.len() ==> view_clear(
                        *f,
                        #[trigger] es@[i].reads@[v],
                        ps,
                        st,
                    ),
            decreases es@.len() - j,
        {
            let vs = &es[j].reads;
            let mut v: usize = 0;
            while v < vs.len()
                invariant
                    self.wf() && seen@.len() == old(seen)@.len() == self.stores.0@.len() && j
                        < es@.len() && *vs == es@[j as int].reads && v <= vs@.len() && ps
                        == pools_den(self.pools@) && st == stores_den(*self.stores),
                    forall|i: int| 0 <= i < v ==> view_clear(*f, #[trigger] vs@[i], ps, st),
                decreases vs@.len() - v,
            {
                let view = &vs[v];
                let mut x: usize = 0;
                while x < view.cells.len()
                    invariant
                        self.wf() && seen@.len() == old(seen)@.len() == self.stores.0@.len() && x
                            <= view.cells@.len() && ps == pools_den(self.pools@) && st
                            == stores_den(*self.stores),
                        forall|i: int|
                            0 <= i < x ==> cell_clear(*f, *view, #[trigger] view.cells@[i], ps, st),
                    decreases view.cells@.len() - x,
                {
                    self.check_cell(f, view, x, (q, u), seen)?;
                    x += 1;
                }
                proof {
                    reveal(view_clear);
                }
                v += 1;
            }
            j += 1;
        }
        assert(unit_clear(*d, q as int, u as int, ps, st)) by {
            reveal(unit_clear);
            assert(es@
                == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].events@);
            assert forall|i: int, v: int|
                0 <= i < es@.len() && 0 <= v < es@[i].reads@.len() implies view_clear(
                d.plans@[q as int].frame,
                #[trigger] es@[i].reads@[v],
                ps,
                st,
            ) by {}
        }
        Ok(())
    }

    /// Checks every unit of plan `q`.
    fn check_plan(&self, d: &DeploymentData, q: usize, seen: &mut Vec<bool>) -> (r: Result<
        (),
        ReservedPagesRefused,
    >)
        requires
            self.wf() && old(seen)@.len() == self.stores.0@.len() && input_bounds_ok(*d) && q
                < d.plans@.len(),
        ensures
            final(seen)@.len() == old(seen)@.len(),
            r is Ok ==> plan_clear(*d, q as int, pools_den(self.pools@), stores_den(*self.stores)),
    {
        let mut u: usize = 0;
        while u < d.plans[q].units.len()
            invariant
                self.wf() && seen@.len() == old(seen)@.len() == self.stores.0@.len()
                    && input_bounds_ok(*d) && q < d.plans@.len() && u
                    <= d.plans@[q as int].units@.len(),
                forall|i: int|
                    0 <= i < u ==> #[trigger] unit_clear(
                        *d,
                        q as int,
                        i,
                        pools_den(self.pools@),
                        stores_den(*self.stores),
                    ),
            decreases d.plans@[q as int].units@.len() - u,
        {
            self.check_unit(d, q, u, seen)?;
            u += 1;
        }
        proof {
            reveal(plan_clear);
        }
        Ok(())
    }

    /// Each store reserves at most one page and not all of its pages, and some plan loads the page
    /// it reserves.
    fn check_stores(&self, seen: &[bool]) -> (r: Result<(), ReservedPagesRefused>)
        requires
            seen@.len() == self.stores.0@.len(),
        ensures
            r is Ok ==> forall|s: int|
                0 <= s < self.stores.0@.len() ==> (#[trigger] self.stores.0@[s]).reserved_pages
                    < self.stores.0@[s].units || self.stores.0@[s].units == 0
                    && self.stores.0@[s].reserved_pages == 0,
    {
        let mut s: usize = 0;
        while s < self.stores.0.len()
            invariant
                s <= self.stores.0@.len() && seen@.len() == self.stores.0@.len(),
                forall|i: int|
                    0 <= i < s ==> (#[trigger] self.stores.0@[i]).reserved_pages
                        < self.stores.0@[i].units || self.stores.0@[i].units == 0
                        && self.stores.0@[i].reserved_pages == 0,
            decreases self.stores.0@.len() - s,
        {
            let x = &self.stores.0[s];
            if x.reserved_pages > 0 {
                if x.reserved_pages > 1 || x.reserved_pages >= x.units {
                    return Err(ReservedPagesRefused::Pages { store: s });
                }
                if !seen[s] {
                    return Err(ReservedPagesRefused::Unused { store: s });
                }
            }
            s += 1;
        }
        Ok(())
    }
}

/// **Checks the pages that a session's stores reserve against the loads of its plans**
/// (`reserved_pages_right`). `copies` says which plans copy pages, `pools` are the caches with the
/// units of their stores, and `stores` are the stores with the store of each cache. Refused by
/// name, before any memory is allocated.
pub fn check_reserved_pages<U>(
    d: &DeploymentData,
    copies: &[bool],
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    Ghost(o): Ghost<Seq<PlanOpened<U>>>,
) -> (r: Result<(), ReservedPagesRefused>)
    requires
        input_bounds_ok(*d) && o.len() == d.plans@.len() && copies@.len() == o.len() && forall|
            q: int,
        |
            0 <= q < o.len() ==> #[trigger] copies@[q] == (
            o[q].spec_plan_invocation_kind() is Copies),
        stores.1@.len() == pools@.len() && forall|c: int|
            0 <= c < pools@.len() ==> (#[trigger] stores.1@[c]) < stores.0@.len(),
    ensures
        r is Ok ==> reserved_pages_right(d.den(), o, pools_den(pools@), stores_den(*stores)),
{
    let all = ReservedPagesCheck { pools, stores };
    let mut seen: Vec<bool> = Vec::with_capacity(stores.0.len());
    while seen.len() < stores.0.len()
        invariant
            seen@.len() <= stores.0@.len(),
        decreases stores.0@.len() - seen@.len(),
    {
        seen.push(false);
    }
    let ghost (ps, st) = (pools_den(pools@), stores_den(*stores));
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            all.wf() && all.pools == pools && all.stores == stores && seen@.len() == stores.0@.len()
                && input_bounds_ok(*d) && o.len() == d.plans@.len() && copies@.len() == o.len() && q
                <= d.plans@.len(),
            ps == pools_den(pools@) && st == stores_den(*stores),
            forall|i: int| 0 <= i < q && !copies@[i] ==> #[trigger] plan_clear(*d, i, ps, st),
        decreases d.plans@.len() - q,
    {
        if !copies[q] {
            all.check_plan(d, q, &mut seen)?;
        }
        q += 1;
    }
    all.check_stores(seen.as_slice())?;
    let mut c: usize = 0;
    while c < pools.len()
        invariant
            all.wf() && all.pools == pools && all.stores == stores && c <= pools@.len() && st
                == stores_den(*stores),
            forall|i: int|
                0 <= i < c ==> st.0[#[trigger] st.1[i]].reserved_pages < st.0[st.1[i]].units,
        decreases pools@.len() - c,
    {
        let s = stores.1[c];
        if stores.0[s].reserved_pages >= stores.0[s].units {
            return Err(ReservedPagesRefused::Pages { store: s });
        }
        assert(st.1[c as int] == s);
        c += 1;
    }
    proof {
        reveal(reserved_pages_right);
        assert forall|p: int, c: int|
            0 <= p < o.len() && 0 <= c < ps.len() && !(
            o[p].spec_plan_invocation_kind() is Copies) implies #[trigger] plan_reserved_pages_right(
        d.den(), p as nat, ps, c, st.0[st.1[c]].reserved_pages as int) by {
            assert(!copies@[p] && plan_clear(*d, p, ps, st));
            lemma_plan_reserved_pages_right(*d, p, ps, st, c);
        }
    }
    Ok(())
}

/// `reserved_pages_right` reads nothing of the opened plans but the kind of their records, so it
/// still holds when their units move.
pub proof fn lemma_reserved_pages_right_moved<U>(
    d: Deployment,
    o: (Seq<PlanOpened<U>>, Seq<PlanOpened<U>>),
    ps: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
)
    requires
        reserved_pages_right(d, o.0, ps, stores) && o.1.len() == o.0.len() && forall|q: int|
            0 <= q < o.0.len() ==> (#[trigger] o.1[q]).spec_plan_invocation_kind()
                == o.0[q].spec_plan_invocation_kind(),
    ensures
        reserved_pages_right(d, o.1, ps, stores),
{
    reveal(reserved_pages_right);
}

/// Control: `plan_reserved_pages_right` is false for a store that reserves nothing, if the plan
/// loads from its pool by the plan alone, at a place that exists, and no guard names the page.
proof fn control_nothing_aside(
    d: Deployment,
    q: nat,
    ps: Seq<(PagedCacheLayout, int)>,
    c: int,
    at: (int, int, int, int),
    args: Args,
    pt: Point,
)
    requires
        ({
            let k = contract_of(d, q, at.0);
            let (v, x) = (k.events[at.1].reads[at.2], k.events[at.1].reads[at.2].cells[at.3]);
            &&& 0 <= at.0 < d.plans[q as int].units.len() && 0 <= at.1 < k.events.len() && 0 <= at.2
                < k.events[at.1].reads.len() && 0 <= at.3 < v.cells.len()
            &&& x.buffer == ps[c].0.layout.pool && by_plan_alone(x) && !row_named(
                d.plans[q as int].frame,
                v,
                x,
                ps[c].0.layout.page_bytes,
            ) && x.dtype.width > 0
            &&& args_ok(d, q, args) && in_box(args, pt, v.rank, v.bounds) && eval_linear(
                args,
                pt,
                x.offset.linear,
            ) is Some
        }),
    ensures
        !plan_reserved_pages_right(d, q, ps, c, 0),
{
    reveal(plan_reserved_pages_right);
    if plan_reserved_pages_right(d, q, ps, c, 0) {
        let v = contract_of(d, q, at.0).events[at.1].reads[at.2];
        assert(in_reserved_pages(
            d,
            q,
            v,
            contract_of(d, q, at.0).events[at.1].reads[at.2].cells[at.3],
            ps[c].0,
            0,
        ));
        reveal(in_reserved_pages);
        vstd::arithmetic::mul::lemma_mul_basics_1(ps[c].0.layout.page_bytes);
    }
}

} // verus!
#[cfg(test)]
mod tests;
