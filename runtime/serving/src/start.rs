//! **From an open target to a running session** ([`start`]): the numbers of the session's config
//! checked one by one, then the engine's session opened over the devices, with the weights loaded.
//!
//! The devices are open when this begins, so every refusal closes them, and [`NotStarted`] says how
//! that close ended.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use crate::names::fault_at_out;
use crate::opened::{OpenedTarget, TargetParts};
use crate::not_started::session as session_refused;
#[cfg(verus_keep_ghost)]
use crate::running::rules_are;
use crate::running::{ModelNames, RunningSession};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::given;
use coral_runtime_execution::session::control::{
    count_allocatable_units, SessionNumber, StoreShape, PageReusePolicy,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::calls::{
    open_right, reads_back, reads_store, declared_retention, states_first_listed_page,
    retention_windows_valid,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::rooms::max_listed_pages;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{rows::reads_from_request_start, StepSchema, StoreId},
    opened_plans::PlanOpened,
};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::several::as_allowed;
use coral_runtime_execution::session::path::open::host_cache::HostCacheRequest;
use coral_runtime_execution::session::path::open::{PathSizes, TableSizes};
use coral_runtime_session::execution_state::checked_execution::active_requests::form_of;
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_plan_ir::data::{kind_width, DeploymentData};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_plan_schema::open::{OpenRefusedWire, SessionConfig, StoreConfigWire};
use coral_runtime_plugin::plugin::backend::{FaultAt, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_spec::model::value::TensorCodec;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_requests::{FaultWire, RuleInfo, WaitingClient};
#[cfg(verus_keep_ghost)]
use vstd::math::min;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// **Why no session started, and what became of the devices.** They were open, so they were closed
/// before this came back.
pub struct NotStarted {
    /// What was refused.
    pub why: OpenRefusedWire,
    /// The close of the devices: its own value, or the fault that it had. `Panicked`: an earlier
    /// call lost the state, and the devices went with it.
    pub closed: Result<Closed, FaultWire>,
}

/// How many cached positions the pages hold that one request can get in store `s` when it runs
/// alone. Its pages must fit its row of the block table and the pool, which starts with every page
/// free but those that the store sets aside.
// verus-lint: allow(no-new-open-spec): one line; a reader of `runs_as` has to open it
pub open spec fn rows_of(s: StoreConfigWire) -> int {
    min(s.table->0.max_units_per_request as int, given(s.units as int, s.reserved_pages as int))
        * s.cells_per_unit
}

/// **The longest request of the config fits**: every store has a block table, and `longest` is at
/// least one cached position and no more than what each store that keeps every page of a request
/// has room for ([`rows_of`]). A store that lets the pages before a window go bounds no request's
/// length: that it does is the config's word (`back`). Without a store nothing is said here of the
/// room.
#[verifier::opaque]
pub open spec fn longest_fits(c: SessionConfig) -> bool {
    &&& c.max_request_tokens >= 1
    &&& forall|t: int|
        0 <= t < c.stores@.len() ==> (#[trigger] c.stores@[t]).table is Some && (
        c.stores@[t].steps_read is None ==> c.max_request_tokens <= rows_of(c.stores@[t]))
}

/// **What a session over the step schema `g`, which runs `plans`, promises of the stores of `c`.**
/// `of`: the session's number of the store of each cache that the plans keep. A session gives its
/// stores numbers of its own, those that keep every page first; `h` lists them so, each with the
/// place that it has in the config, and `of` agrees with what the config says of the caches.
///
/// - One whose old pages leave a request (it has a `back`): no step reads farther back than those
///   last steps, and a request that goes on ONE step a record has its pages in the store and in its
///   row of the block table, wherever it stands (`coral_math::index::lemma_window_blocks`), if its
///   old pages leave as soon as they may. And each of `plans` that has cells of the store takes
///   from the block from which page on a record lists a request there (`states_first_listed_page`),
///   so a page that left is never counted as there. All such stores keep as many steps, on pages of
///   as many. Of a prompt in pieces, and of requests beside each other, it says nothing: they may
///   have to wait, or be refused.
/// - One without a `back`: if any step reads it, some step reads it back to the first one, so it
///   keeps every page of a request until the request ends.
// verus-lint: allow(no-new-open-spec): what the start promises, in the config's own numbers
#[verifier::opaque]
pub open spec fn windows_said<U>(
    g: StepSchema,
    of: Seq<int>,
    c: SessionConfig,
    plans: Seq<PlanOpened<U>>,
) -> bool {
    exists|h: Seq<StoreShape>| #[trigger]
        numbered(h, c) && stores_of_caches(of, h, c) && windows_in(g, h, c, plans)
}

/// `windows_said` for the stores as `h` numbers them: store `i` of the session is the store of the
/// config whose place `h[i]` names.
// verus-lint: allow(no-new-open-spec): what the start promises, in the config's own numbers
#[verifier::opaque]
pub open spec fn windows_in<U>(
    g: StepSchema,
    h: Seq<StoreShape>,
    c: SessionConfig,
    plans: Seq<PlanOpened<U>>,
) -> bool {
    &&& forall|i: int|
        0 <= i < h.len() ==> (at_config(#[trigger] h[i], c).steps_read matches Some(back) ==> {
            let s = at_config(h[i], c);
            &&& back <= u32::MAX && reads_back(g, i, back as u32) && s.cells_per_unit > 0
            &&& max_listed_pages(back as nat, s.cells_per_unit as nat) <= given(
                s.units as int,
                s.reserved_pages as int,
            )
            &&& s.table matches Some(x) && max_listed_pages(back as nat, s.cells_per_unit as nat)
                <= x.max_units_per_request
            &&& forall|q: int|
                0 <= q < plans.len() ==> states_first_listed_page(
                    #[trigger] plans[q],
                    h[i].table->0 as int,
                )
        })
    &&& forall|i: int, j: int|
        0 <= i < h.len() && 0 <= j < h.len() && at_config(#[trigger] h[i], c).steps_read is Some
            && at_config(#[trigger] h[j], c).steps_read is Some ==> at_config(h[i], c).steps_read
            == at_config(h[j], c).steps_read && at_config(h[i], c).cells_per_unit == at_config(
            h[j],
            c,
        ).cells_per_unit
    &&& forall|i: int|
        0 <= i < h.len() && at_config(#[trigger] h[i], c).steps_read is None && reads_store(g, i)
            ==> reads_from_request_start(g, StoreId(i as u32))
}

/// The store of the config whose place `h` names.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn at_config(h: StoreShape, c: SessionConfig) -> StoreConfigWire {
    c.stores@[h.table->0 as int]
}

/// `of` gives each cache a store of the session, and `h` gives the stores' shapes: a cache's store
/// is the one that the config names for it. If the config names none, there is at most one store.
// verus-lint: allow(no-new-open-spec): equations, number for number
#[verifier::opaque]
pub open spec fn stores_of_caches(of: Seq<int>, h: Seq<StoreShape>, c: SessionConfig) -> bool {
    &&& forall|k: int| 0 <= k < of.len() ==> 0 <= #[trigger] of[k] < h.len()
    &&& c.store_by_cache@.len() == 0 ==> c.stores@.len() <= 1
    &&& c.store_by_cache@.len() > 0 ==> of.len() == c.store_by_cache@.len() && forall|k: int|
        0 <= k < of.len() ==> h[#[trigger] of[k]].table == Some(c.store_by_cache@[k] as usize)
}

/// `backs` is what the stores of `c` were said to keep, number for number, in the session's order
/// `h`.
// verus-lint: allow(no-new-open-spec): equations, number for number
pub(crate) open spec fn backs_as(
    backs: Seq<Option<u32>>,
    h: Seq<StoreShape>,
    c: SessionConfig,
) -> bool {
    backs.len() == h.len() && forall|i: int|
        0 <= i < backs.len() ==> match #[trigger] backs[i] {
            Some(n) => at_config(h[i], c).steps_read == Some(n as u64),
            None => at_config(h[i], c).steps_read is None,
        }
}

/// How many of a request's last steps each store of the session was said to keep. Refused by name:
/// a number that no step can have.
fn backs_of(c: &SessionConfig, h: &[StoreShape]) -> (r: Result<Vec<Option<u32>>, OpenRefusedWire>)
    requires
        numbered(h@, *c),
    ensures
        r matches Ok(x) ==> backs_as(x@, h@, *c),
{
    let mut out: Vec<Option<u32>> = Vec::new();
    let mut i: usize = 0;
    while i < h.len()
        invariant
            numbered(h@, *c) && i <= h@.len() && out@.len() == i,
            forall|t: int|
                0 <= t < i ==> match #[trigger] out@[t] {
                    Some(n) => at_config(h@[t], *c).steps_read == Some(n as u64),
                    None => at_config(h@[t], *c).steps_read is None,
                },
        decreases h@.len() - i,
    {
        proof {
            reveal(numbered);
        }
        assert(of_config(h@[i as int], *c));
        let at = match h[i].table {
            Some(at) => at,
            None => return Err(
                wrong("a store of the session has no place in the config: the store", i as u64),
            ),
        };
        let back = match c.stores[at].steps_read {
            None => None,
            Some(n) => {
                if n > u32::MAX as u64 {
                    return Err(
                        wrong(
                            "a store of pages is said to keep more of a request's last steps than a request may have: so many",
                            n,
                        ),
                    );
                }
                Some(n as u32)
            },
        };
        out.push(back);
        i += 1;
    }
    Ok(out)
}

/// What verified startup found of the options' stores holds in the config's own numbers.
proof fn lemma_windows_said<U>(
    g: StepSchema,
    o: SessionOptions,
    c: SessionConfig,
    plans: Seq<PlanOpened<U>>,
)
    requires
        proposed(o, c) && retention_windows_valid(
            g,
            o.sizes.stores.0@,
            o.retained_steps_by_store@,
            plans,
        ),
    ensures
        windows_said(g, o.asked().stores.1, c, plans),
{
    reveal(retention_windows_valid);
    reveal(windows_said);
    reveal(windows_in);
    reveal(stores_of_caches);
    reveal(numbered);
    let (h, backs) = (o.sizes.stores.0@, o.retained_steps_by_store@);
    let of = o.asked().stores.1;
    // Each store of the session is the store of the config whose place it names, both in what it
    // was said to keep and in its numbers.
    assert forall|i: int| 0 <= i < h.len() implies shape_of(
        h[i],
        at_config(#[trigger] h[i], c),
        h[i].table->0 as int,
    ) && at_config(h[i], c).table is Some && (declared_retention(backs, i) is None <==> at_config(
        h[i],
        c,
    ).steps_read is None) && (at_config(h[i], c).steps_read matches Some(b) ==> b <= u32::MAX
        && declared_retention(backs, i) == Some(b as u32)) by {
        assert(of_config(h[i], c));
        let t = h[i].table->0 as int;
        assert(table_of(o.sizes.tables@[t], c.stores@[t]));
        match backs[i] {
            Some(n) => assert(at_config(h[i], c).steps_read == Some(n as u64)),
            None => assert(at_config(h[i], c).steps_read is None),
        }
    }
    assert forall|i: int| 0 <= i < h.len() implies (at_config(
        #[trigger] h[i],
        c,
    ).steps_read matches Some(b) ==> {
        let s = at_config(h[i], c);
        &&& b <= u32::MAX && reads_back(g, i, b as u32) && s.cells_per_unit > 0
        &&& max_listed_pages(b as nat, s.cells_per_unit as nat) <= given(
            s.units as int,
            s.reserved_pages as int,
        )
        &&& s.table matches Some(x) && max_listed_pages(b as nat, s.cells_per_unit as nat)
            <= x.max_units_per_request
        &&& forall|q: int|
            0 <= q < plans.len() ==> states_first_listed_page(
                #[trigger] plans[q],
                h[i].table->0 as int,
            )
    }) by {
        if let Some(b) = at_config(h[i], c).steps_read {
            assert(declared_retention(backs, i) == Some(b as u32));
        }
    }
    assert forall|i: int, j: int|
        0 <= i < h.len() && 0 <= j < h.len() && at_config(#[trigger] h[i], c).steps_read is Some
            && at_config(#[trigger] h[j], c).steps_read is Some implies at_config(
        h[i],
        c,
    ).steps_read == at_config(h[j], c).steps_read && at_config(h[i], c).cells_per_unit == at_config(
        h[j],
        c,
    ).cells_per_unit by {
        assert(declared_retention(backs, i) is Some && declared_retention(backs, j) is Some);
    }
    assert forall|i: int|
        0 <= i < h.len() && at_config(#[trigger] h[i], c).steps_read is None && reads_store(
            g,
            i,
        ) implies reads_from_request_start(g, StoreId(i as u32)) by {
        assert(backs[i] is None);
    }
    assert(stores_of_caches(of, h, c)) by {
        let x = o.sizes.stores.1@;
        assert(of.len() == x.len());
        assert forall|k: int| 0 <= k < of.len() implies 0 <= #[trigger] of[k] < h.len() by {
            assert(of[k] == x[k] as int);
        }
        if c.store_by_cache@.len() > 0 {
            assert forall|k: int| 0 <= k < of.len() implies h[#[trigger] of[k]].table == Some(
                c.store_by_cache@[k] as usize,
            ) by {
                assert(of[k] == x[k] as int);
            }
        }
    }
    assert(numbered(h, c) && stores_of_caches(of, h, c) && windows_in(g, h, c, plans));
}

/// Table `t` is that of store `s`.
// verus-lint: allow(no-new-open-spec): equations, number for number
pub(crate) open spec fn table_of(t: TableSizes, s: StoreConfigWire) -> bool {
    let x = s.table->0;
    &&& s.table is Some && t.page_count == s.units && t.size.0 == x.requests && t.size.1
        == x.max_units_per_request && t.plans@.len() == x.update_plans@.len()
    &&& forall|i: int| 0 <= i < t.plans@.len() ==> #[trigger] t.plans@[i] == x.update_plans@[i]
}

/// The page numbers for a policy that keeps pages: how many units a request can have (`given`) in
/// the smallest of the stores that keep all of a request's pages, and how many cached positions a
/// unit has, the same in every store. A kept page has a unit in each store. `None`: the stores'
/// units differ in their cached positions, or no store keeps all pages.
#[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
#[allow(clippy::manual_map, reason = "Verus reads a plain match")]
pub fn page_sizes(c: &SessionConfig) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some(x) ==> {
            &&& forall|t: int|
                0 <= t < c.stores@.len() ==> (#[trigger] c.stores@[t]).cells_per_unit == x.1 && (
                c.stores@[t].steps_read is None ==> x.0 <= given(
                    c.stores@[t].units as int,
                    c.stores@[t].reserved_pages as int,
                ))
            &&& exists|t: int|
                0 <= t < c.stores@.len() && (#[trigger] c.stores@[t]).steps_read is None && given(
                    c.stores@[t].units as int,
                    c.stores@[t].reserved_pages as int,
                ) == x.0
        },
{
    if c.stores.len() == 0 {
        return None;
    }
    let cells = c.stores[0].cells_per_unit;
    let mut least: Option<u64> = None;
    let mut i: usize = 0;
    while i < c.stores.len()
        invariant
            i <= c.stores@.len(),
            forall|t: int|
                0 <= t < i ==> (#[trigger] c.stores@[t]).cells_per_unit == cells && (
                c.stores@[t].steps_read is None ==> (least matches Some(n) && n <= given(
                    c.stores@[t].units as int,
                    c.stores@[t].reserved_pages as int,
                ))),
            least matches Some(n) ==> exists|t: int|
                0 <= t < i && (#[trigger] c.stores@[t]).steps_read is None && given(
                    c.stores@[t].units as int,
                    c.stores@[t].reserved_pages as int,
                ) == n,
        decreases c.stores@.len() - i,
    {
        let s = &c.stores[i];
        if s.cells_per_unit != cells {
            return None;
        }
        if s.steps_read.is_none() {
            let ghost was = least;
            let here = count_allocatable_units(s.units, s.reserved_pages);
            least =
            match least {
                Some(n) if n <= here => Some(n),
                _ => Some(here),
            };
            assert(least == Some(here) || least == was);
            assert(given(
                c.stores@[i as int].units as int,
                c.stores@[i as int].reserved_pages as int,
            ) == here);
        }
        i += 1;
    }
    match least {
        Some(n) => Some((n, cells)),
        None => None,
    }
}

/// `h` is the shape of store `s`, whose table is the `at`th.
// verus-lint: allow(no-new-open-spec): equations, number for number
pub open spec fn shape_of(h: StoreShape, s: StoreConfigWire, at: int) -> bool {
    &&& h.units == s.units && h.reserved_pages == s.reserved_pages && h.parts == s.parts && h.rows
        == s.table->0.requests && h.width == s.table->0.max_units_per_request && h.cells
        == s.cells_per_unit && h.pass_rows == s.pass_rows
    &&& h.table matches Some(t) && t == at
}

/// One store and its table, as the engine takes them, with the store's [`rows_of`]. Each number
/// that no session can have is refused by name.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn store_of(s: &StoreConfigWire, at: usize, plans: usize) -> (r: Result<
    (TableSizes, StoreShape, u64),
    OpenRefusedWire,
>)
    ensures
        r matches Ok(x) ==> table_of(x.0, *s) && shape_of(x.1, *s, at as int) && x.2 == rows_of(*s),
{
    let Some(t) = &s.table else {
        return Err(
            wrong(
                "a store without a block table is served by no session so far: the store",
                at as u64,
            ),
        );
    };
    let pages = count("the pages of the pool: 1 to 2^31, not", 1, s.units)?;
    if s.reserved_pages > 1 || s.reserved_pages >= s.units {
        return Err(
            wrong(
                "a store sets one page aside at the most, and has another beside it: it sets aside",
                s.reserved_pages,
            ),
        );
    }
    let reserved_pages = s.reserved_pages;
    if s.parts == 0 || s.parts > s.units || s.units % s.parts != 0 {
        return Err(
            wrong("the pages of a pool are a whole number in each of its parts, not in", s.parts),
        );
    }
    let cells = count("the rows of a page: 1 to 2^31, not", 1, s.cells_per_unit)?;
    let rows = count("the rows of the block table: 1 to 2^31, not", 1, t.requests)?;
    let width = count(
        "the entries in a row of the block table: 1 to 2^31, not",
        1,
        t.max_units_per_request,
    )?;
    // An entry is a word of 4 bytes.
    match rows.checked_mul(width) {
        Some(n) if n <= usize::MAX / 4 => {},
        _ => return Err(
            wrong("the block table has more bytes than a word counts: its rows", t.requests),
        ),
    }
    let plans = updates_of(t.update_plans.as_slice(), plans)?;
    let all = count_allocatable_units(s.units, reserved_pages);
    let held = if t.max_units_per_request < all {
        t.max_units_per_request
    } else {
        all
    };
    let Some(most) = held.checked_mul(s.cells_per_unit) else {
        return Err(
            wrong(
                "the pages of one request have more rows than a word counts: the rows of a page",
                s.cells_per_unit,
            ),
        );
    };
    Ok(
        (
            TableSizes { plans, page_count: pages as u32, size: (rows, width) },
            StoreShape {
                units: pages as u32,
                reserved_pages: reserved_pages as u32,
                parts: s.parts as u32,
                rows,
                width,
                cells,
                table: Some(at),
                pass_rows: s.pass_rows,
            },
            most,
        ),
    )
}

/// The tables of the stores of `c`, in the config's order, and the shapes of the stores, those that
/// keep every page first ([`numbered`]). Refused: what [`store_of`] refuses, and a longest request
/// that has no cached position, or more of them than a store that keeps all of its pages has room
/// for.
fn stores_built(c: &SessionConfig, plans: usize) -> (r: Result<
    (Vec<TableSizes>, Vec<StoreShape>),
    OpenRefusedWire,
>)
    ensures
        r matches Ok(x) ==> longest_fits(*c) && x.0@.len() == c.stores@.len() && (forall|t: int|
            0 <= t < c.stores@.len() ==> table_of(x.0@[t], #[trigger] c.stores@[t])) && numbered(
            x.1@,
            *c,
        ),
{
    if c.max_request_tokens == 0 {
        return Err(wrong("the longest request has no row: its rows are", 0));
    }
    let mut tables: Vec<TableSizes> = Vec::new();
    let mut shapes: Vec<StoreShape> = Vec::new();
    let mut i: usize = 0;
    while i < c.stores.len()
        invariant
            i <= c.stores@.len() && tables@.len() == i && shapes@.len() == i,
            forall|t: int|
                0 <= t < i ==> table_of(tables@[t], #[trigger] c.stores@[t]) && shape_of(
                    shapes@[t],
                    c.stores@[t],
                    t,
                ),
            forall|t: int|
                0 <= t < i ==> ((#[trigger] c.stores@[t]).steps_read is None
                    ==> c.max_request_tokens <= rows_of(c.stores@[t])),
        decreases c.stores@.len() - i,
    {
        let s = &c.stores[i];
        let (table, shape, rows) = store_of(s, i, plans)?;
        if s.steps_read.is_none() && c.max_request_tokens > rows {
            return Err(too_long(c.max_request_tokens, i as u64, rows));
        }
        tables.push(table);
        shapes.push(shape);
        i += 1;
    }
    proof {
        reveal(longest_fits);
    }
    Ok((tables, full_first(shapes, c)?))
}

/// **`h` has every store of the config once**, by the place of its table there. A session gives its
/// stores numbers of its own: which table finds a store's pages stands in its shape.
// verus-lint: allow(no-new-open-spec): equations, number for number
#[verifier::opaque]
pub open spec fn numbered(h: Seq<StoreShape>, c: SessionConfig) -> bool {
    &&& h.len() == c.stores@.len()
    &&& forall|i: int| 0 <= i < h.len() ==> of_config(#[trigger] h[i], c)
    &&& forall|i: int, j: int|
        0 <= i < j < h.len() ==> (#[trigger] h[i]).table != (#[trigger] h[j]).table
}

/// `h` is the shape of the store of the config whose place it names.
// verus-lint: allow(no-new-open-spec): equations, number for number
pub open spec fn of_config(h: StoreShape, c: SessionConfig) -> bool {
    h.table matches Some(t) && t < c.stores@.len() && shape_of(h, c.stores@[t as int], t as int)
}

/// The stores that keep every page get the first numbers. The prefix cache finds a request's pages
/// by the first store, and the plans of a model may name a store that is read through a window
/// before it.
fn full_first(h: Vec<StoreShape>, c: &SessionConfig) -> (r: Result<
    Vec<StoreShape>,
    OpenRefusedWire,
>)
    requires
        h@.len() == c.stores@.len(),
        forall|t: int| 0 <= t < c.stores@.len() ==> shape_of(#[trigger] h@[t], c.stores@[t], t),
    ensures
        r matches Ok(x) ==> numbered(x@, *c),
{
    let n = h.len();
    let mut out: Vec<StoreShape> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == h@.len() == c.stores@.len(),
            forall|t: int| 0 <= t < c.stores@.len() ==> shape_of(#[trigger] h@[t], c.stores@[t], t),
            forall|j: int|
                0 <= j < out@.len() ==> of_config(#[trigger] out@[j], *c) && out@[j].table->0 < i
                    && c.stores@[out@[j].table->0 as int].steps_read is None,
            forall|j: int, k: int|
                0 <= j < k < out@.len() ==> (#[trigger] out@[j]).table != (
                #[trigger] out@[k]).table,
        decreases n - i,
    {
        if c.stores[i].steps_read.is_none() {
            out.push(h[i]);
        }
        i += 1;
    }
    i = 0;
    while i < n
        invariant
            i <= n == h@.len() == c.stores@.len(),
            forall|t: int| 0 <= t < c.stores@.len() ==> shape_of(#[trigger] h@[t], c.stores@[t], t),
            forall|j: int|
                0 <= j < out@.len() ==> of_config(#[trigger] out@[j], *c) && (out@[j].table->0 < i
                    || c.stores@[out@[j].table->0 as int].steps_read is None),
            forall|j: int, k: int|
                0 <= j < k < out@.len() ==> (#[trigger] out@[j]).table != (
                #[trigger] out@[k]).table,
        decreases n - i,
    {
        if c.stores[i].steps_read.is_some() {
            out.push(h[i]);
        }
        i += 1;
    }
    if out.len() != n {
        return Err(wrong("the stores were not each numbered once: they are", n as u64));
    }
    proof {
        reveal(numbered);
    }
    Ok(out)
}

/// The refusal of a longest request of `longest` cached positions, for which store `store` has room
/// for `rows` only.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal")]
fn too_long(longest: u64, store: u64, rows: u64) -> OpenRefusedWire {
    let mut numbers: Vec<i64> = Vec::new();
    numbers.push(refusal_number(longest));
    numbers.push(refusal_number(store));
    numbers.push(refusal_number(rows));
    OpenRefusedWire::Startup {
        why:
            "the longest request has more rows than a store that keeps all of its pages has room for: its rows, the store, and the store's rows".to_owned(),
        numbers,
    }
}

/// `x` as a refusal says it: `i64::MAX` stands for any larger number.
fn refusal_number(x: u64) -> i64 {
    if x > i64::MAX as u64 {
        i64::MAX
    } else {
        x as i64
    }
}

/// A refusal of the number `x`.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal")]
fn wrong(why: &'static str, x: u64) -> OpenRefusedWire {
    let mut numbers: Vec<i64> = Vec::new();
    numbers.push(refusal_number(x));
    OpenRefusedWire::Startup { why: why.to_owned(), numbers }
}

/// `x`, as a count from `least` on that a table of this machine may have.
fn count(why: &'static str, least: u64, x: u64) -> (n: Result<usize, OpenRefusedWire>)
    ensures
        n matches Ok(n) ==> n == x && least <= x <= 0x8000_0000,
{
    if x < least || x > 0x8000_0000 || x > usize::MAX as u64 {
        Err(wrong(why, x))
    } else {
        Ok(x as usize)
    }
}

/// The plans that write the block table, each one of the `plans` that there are.
fn updates_of(given: &[u64], plans: usize) -> (r: Result<Vec<usize>, OpenRefusedWire>)
    ensures
        r matches Ok(x) ==> x@.len() == given@.len() && forall|i: int|
            0 <= i < x@.len() ==> #[trigger] x@[i] == given@[i] && x@[i] < plans,
{
    let mut out: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < given.len()
        invariant
            i <= given@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == given@[k] && out@[k] < plans,
        decreases given@.len() - i,
    {
        let p = given[i];
        if p >= plans as u64 {
            return Err(
                wrong(
                    "a plan said to write the block table is not in the deployment: its number",
                    p,
                ),
            );
        }
        out.push(p as usize);
        i += 1;
    }
    Ok(out)
}

/// The store of each cache that the plans keep, as the config's list `c.store_by_cache` says; the
/// list may be empty if the config has at most one store. Without a store the plans may keep no
/// cache. A page of every cache must have the cached positions that its store says.
#[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
fn stores_of(d: &DeploymentData, c: &SessionConfig, shapes: &[StoreShape]) -> (r: Result<
    Vec<usize>,
    OpenRefusedWire,
>)
    requires
        shapes@.len() == c.stores@.len(),
    ensures
        r matches Ok(x) ==> store_list(x@, shapes@, *c),
{
    let said = c.store_by_cache.as_slice();
    let mut steps: u64 = 0;
    let caches = match caches_of(d, &mut steps) {
        Ok(c) => c,
        Err(why) => return Err(crate::refused::plan(why)),
    };
    if c.stores.len() == 0 && caches.len() != 0 {
        return Err(
            wrong(
                "the plans keep pages, and the config has no store for them: their caches are",
                caches.len() as u64,
            ),
        );
    }
    if said.len() == 0 && c.stores.len() > 1 {
        return Err(
            wrong(
                "the config does not say the store of each cache, and its stores are",
                c.stores.len() as u64,
            ),
        );
    }
    if said.len() != 0 && said.len() != caches.len() {
        return Err(
            wrong(
                "the config names a store for another number of caches than the plans keep: for",
                said.len() as u64,
            ),
        );
    }
    let mut out: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < caches.len()
        invariant
            said@ == c.store_by_cache@ && (said@.len() == 0 ==> c.stores@.len() <= 1),
            said@.len() == 0 || said@.len() == caches@.len(),
            i <= caches@.len() && out@.len() == i && forall|i: int|
                0 <= i < caches@.len() ==> (#[trigger] caches@[i]).wf(),
            shapes@.len() == c.stores@.len(),
            forall|k: int|
                0 <= k < i ==> #[trigger] out@[k] < shapes@.len() && (said@.len() == 0
                    || shapes@[out@[k] as int].table == Some(said@[k] as usize)),
        decreases caches@.len() - i,
    {
        let s = if said.len() == 0 {
            0
        } else {
            said[i]
        };
        if s >= c.stores.len() as u64 {
            return Err(
                wrong("the config names a store for a cache that it does not have: the store", s),
            );
        }
        let cells = c.stores[s as usize].cells_per_unit;
        // A row of a cache stands for `places` positions, and a store counts positions.
        let whole = match caches[i].rows_per_page.checked_mul(caches[i].places) {
            Some(rows) => rows as u64 == cells,
            None => false,
        };
        if !whole {
            return Err(
                wrong(
                    "a page of the plans' caches has another number of rows than its store says: the store's",
                    cells,
                ),
            );
        }
        // Its number in the session: the store whose table is the one at that place of the config.

        let mut at: usize = 0;
        while at < shapes.len() && !has_table(&shapes[at], s as usize)
            invariant
                at <= shapes@.len(),
            decreases shapes@.len() - at,
        {
            at += 1;
        }
        if at == shapes.len() {
            return Err(
                wrong("the config names a store for a cache that it does not have: the store", s),
            );
        }
        out.push(at);
        i += 1;
    }
    Ok(out)
}

/// The store's table stands at place `t` of the config.
fn has_table(h: &StoreShape, t: usize) -> (b: bool)
    ensures
        b == (h.table == Some(t)),
{
    match h.table {
        Some(x) => x == t,
        None => false,
    }
}

/// `x` gives each cache a store of the session, and `h` gives the stores' shapes: a cache's store
/// is the one whose table belongs to the store that the config names for it. If the config names
/// none, there is at most one store.
// verus-lint: allow(no-new-open-spec): equations, number for number
pub(crate) open spec fn store_list(x: Seq<usize>, h: Seq<StoreShape>, c: SessionConfig) -> bool {
    &&& forall|k: int| 0 <= k < x.len() ==> #[trigger] x[k] < h.len()
    &&& c.store_by_cache@.len() == 0 ==> c.stores@.len() <= 1
    &&& c.store_by_cache@.len() > 0 ==> x.len() == c.store_by_cache@.len() && forall|k: int|
        0 <= k < x.len() ==> h[#[trigger] x[k] as int].table == Some(c.store_by_cache@[k] as usize)
}

/// `o` is what `c` proposes, number for number.
pub(crate) open spec fn proposed(o: SessionOptions, c: SessionConfig) -> bool {
    &&& longest_fits(c) && backs_as(o.retained_steps_by_store@, o.sizes.stores.0@, c)
        && o.max_request_tokens == c.max_request_tokens && o.live == c.max_live_requests && o.queue
        == c.max_unread_outputs && o.salt == c.salt && o.request_slots == c.request_slots
    &&& o.sizes.depth == c.max_submissions_in_flight && o.sizes.limit == c.max_pinned_host_bytes
        && o.remembered_aux_inputs == min(c.max_remembered_aux_inputs as int, usize::MAX as int)
    &&& host_cache_as(o.sizes.host_cache, o.sizes.stores.0@, o.retained_steps_by_store@, c)
    &&& o.sizes.tables@.len() == c.stores@.len() && numbered(o.sizes.stores.0@, c) && store_list(
        o.sizes.stores.1@,
        o.sizes.stores.0@,
        c,
    )
    &&& forall|t: int|
        0 <= t < c.stores@.len() ==> table_of(o.sizes.tables@[t], #[trigger] c.stores@[t])
}

/// `x` is the host cache that `c` asks for, for the stores `h`, of which `backs` says how many
/// steps each keeps.
pub(crate) open spec fn host_cache_as(
    x: Option<HostCacheRequest>,
    h: Seq<StoreShape>,
    backs: Seq<Option<u32>>,
    c: SessionConfig,
) -> bool {
    match x {
        None => c.host_cache_sizes.pages@.len() == 0,
        Some(r) => {
            &&& c.host_cache_sizes.pages@.len() > 0 && cache_pages_as(r.pages@, h, c)
            &&& r.recurrent_states == c.host_cache_sizes.recurrent_states && r.max_pages_each_way
                == c.host_cache_sizes.max_copies_in_flight
            &&& r.windows@.len() == backs.len() && forall|k: int|
                0 <= k < backs.len() ==> #[trigger] r.windows@[k] == (backs[k] is Some)
        },
    }
}

/// `x` has for each store of `h` the number of places that `c` says of it.
pub(crate) open spec fn cache_pages_as(x: Seq<u32>, h: Seq<StoreShape>, c: SessionConfig) -> bool {
    c.host_cache_sizes.pages@.len() == c.stores@.len() && x.len() == h.len() && forall|i: int|
        0 <= i < x.len() ==> cache_page_as(#[trigger] x[i], h[i], c)
}

/// `n` is the number of places that `c` says of the store `s`.
pub(crate) open spec fn cache_page_as(n: u32, s: StoreShape, c: SessionConfig) -> bool {
    s.table matches Some(at) && at < c.host_cache_sizes.pages@.len() && n
        == c.host_cache_sizes.pages@[at as int]
}

/// The places in the host's memory that `c` asks for of each store of pages, in the order of the
/// stores' numbers in the session, whose shapes are `h`: the config may number them otherwise.
/// Refused: a list that has not one number for each store, and a number that is no count of places.
fn host_cache_pages(c: &SessionConfig, h: &[StoreShape]) -> (r: Result<Vec<u32>, OpenRefusedWire>)
    ensures
        r matches Ok(x) ==> cache_pages_as(x@, h@, *c),
{
    let given = c.host_cache_sizes.pages.as_slice();
    if given.len() != c.stores.len() {
        return Err(
            wrong(
                "the places in the host's memory are not one number for each store of pages: the numbers are",
                given.len() as u64,
            ),
        );
    }
    let mut pages: Vec<u32> = Vec::with_capacity(h.len());
    let mut i: usize = 0;
    while i < h.len()
        invariant
            i <= h@.len() && pages@.len() == i && given@ == c.host_cache_sizes.pages@
                && given@.len() == c.stores@.len(),
            forall|k: int| 0 <= k < i ==> cache_page_as(#[trigger] pages@[k], h@[k], *c),
        decreases h@.len() - i,
    {
        let at = match h[i].table {
            Some(at) => at,
            None => given.len(),
        };
        if at >= given.len() {
            return Err(
                wrong("a store of the session has no place in the config: the store", i as u64),
            );
        }
        let n = count("the pages of a store in the host cache: 1 to 2^31, not", 1, given[at])?;
        assert(cache_page_as(n as u32, h@[i as int], *c));
        pages.push(n as u32);
        i += 1;
    }
    Ok(pages)
}

/// Which stores are read through a window: those for which `backs` has a number of last steps to
/// keep.
fn windows_of(backs: &[Option<u32>]) -> (l: Vec<bool>)
    ensures
        l@.len() == backs@.len() && forall|k: int|
            0 <= k < l@.len() ==> #[trigger] l@[k] == (backs@[k] is Some),
{
    let mut l: Vec<bool> = Vec::with_capacity(backs.len());
    while l.len() < backs.len()
        invariant
            l@.len() <= backs@.len() && forall|k: int|
                0 <= k < l@.len() ==> #[trigger] l@[k] == (backs@[k] is Some),
        decreases backs@.len() - l@.len(),
    {
        l.push(backs[l.len()].is_some());
    }
    l
}

/// **How many bytes one token of a request's input has**: those of a number of the format `row`,
/// for each number in a row of the shape `shape`. The request slots keep four (`token_ids_in`).
/// `u64::MAX` for a row past 64 bits, and 0 for a format that is no integer.
fn token_bytes(row: &TensorCodec, shape: &[u64]) -> (bytes: u64) {
    let mut bytes = match row {
        TensorCodec::Int(kind) => kind_width(kind),
        TensorCodec::Table(_) => 0,
    };
    let mut i: usize = 0;
    while i < shape.len()
        decreases shape@.len() - i,
    {
        bytes =
        match bytes.checked_mul(shape[i]) {
            Some(n) => n,
            None => return u64::MAX,
        };
        i += 1;
    }
    bytes
}

/// **Whether the request slots of a server can serve what `t` opened**, asked first of all: each
/// case that they cannot is refused by its own words, before any request comes. `row`: the number
/// format of one token of a request's input.
///
/// A round of a block follows two steps: the round before it, whose answer lies in the request's
/// unit, and the last step of the prompt, whose rows lie in the request's pages. So the request
/// slots have both.
fn slots_serve<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
>(t: &OpenedTarget<L, R, F, T, K>, row: &TensorCodec) -> (r: Result<(), OpenRefusedWire>) {
    let bytes = token_bytes(row, t.startup().row_shape());
    if bytes != 4 {
        return Err(
            wrong(
                "request slots take a prompt whose words have 4 bytes: the bytes of a word here",
                bytes,
            ),
        );
    }
    if form_of(t.startup().links()).is_none() {
        return Err(
            OpenRefusedWire::Startup {
                why:
                    "the steps of the rule follow each other in a way that request slots do not serve: neither one token after the other, nor rounds that follow their prompt's last step".to_owned(),
                numbers: Vec::new(),
            },
        );
    }
    Ok(())
}

/// **What `c` proposes, as the engine takes it.** Each number that no session can have is refused
/// by name. No device is asked for anything.
#[allow(clippy::len_zero, reason = "Verus has no specification for is_empty")]
fn options_of(
    d: &DeploymentData,
    c: &SessionConfig,
    row: TensorCodec,
    several: MultiGpuLimits,
) -> (r: Result<SessionOptions, OpenRefusedWire>)
    ensures
        r matches Ok(o) ==> proposed(o, *c) && o.codec == row && o.multi_gpu_limits == several,
{
    let live = count("the most live requests: 1 to 2^31, not", 1, c.max_live_requests)?;
    let queue = count(
        "the most outputs that a client may leave unread: 1 to 2^31, not",
        1,
        c.max_unread_outputs,
    )?;
    let depth = count(
        "the most submissions on their way: 1 to 2^31, not",
        1,
        c.max_submissions_in_flight,
    )?;
    let (tables, shapes) = stores_built(c, d.plans.len())?;
    proof {
        reveal(numbered);
    }
    let backs = backs_of(c, shapes.as_slice())?;
    let request_slots = count("the request slots: 1 to 2^31, not", 1, c.request_slots)?;
    let store = stores_of(d, c, shapes.as_slice())?;
    // The engine's contracts do not speak of these sizes: a place in the host cache grants nothing.
    let host_cache = if c.host_cache_sizes.pages.len() == 0 {
        None
    } else {
        let pages = host_cache_pages(c, shapes.as_slice())?;
        let recurrent_states = count(
            "the states in the host cache: 0 to 2^31, not",
            0,
            c.host_cache_sizes.recurrent_states,
        )?;
        let copies = count(
            "the pages on their way at once: 1 to 2^31, not",
            1,
            c.host_cache_sizes.max_copies_in_flight,
        )?;
        Some(
            HostCacheRequest {
                pages,
                windows: windows_of(backs.as_slice()),
                recurrent_states: recurrent_states as u32,
                max_pages_each_way: copies as u32,
            },
        )
    };
    let (homes, of) = match place_allocation_ranges(d) {
        Ok(x) => x,
        Err(_) => return Err(
            OpenRefusedWire::Startup {
                why: "an allocation of a plan has no size".to_owned(),
                numbers: Vec::new(),
            },
        ),
    };
    let Some(session) = SessionNumber::next() else {
        return Err(
            OpenRefusedWire::Startup {
                why: "the process has given out every session number".to_owned(),
                numbers: Vec::new(),
            },
        );
    };
    Ok(
        SessionOptions {
            session,
            codec: row,
            max_request_tokens: c.max_request_tokens,
            live,
            queue,
            sizes: PathSizes {
                homes,
                allocation_homes: of,
                limit: c.max_pinned_host_bytes,
                tables,
                stores: (shapes, store),
                depth,
                side_by_side_tokens: c.side_by_side_tokens,
                host_cache,
            },
            salt: c.salt,
            remembered_aux_inputs: if c.max_remembered_aux_inputs > usize::MAX as u64 {
                usize::MAX
            } else {
                c.max_remembered_aux_inputs as usize
            },
            request_slots,
            multi_gpu_limits: several,
            retained_steps_by_store: backs,
        },
    )
}

/// The deployment's decode rules, for clients.
fn rules_of(d: &DeploymentData) -> (r: Vec<RuleInfo>)
    ensures
        rules_are(r@, d.policy.decode@),
{
    let mut out: Vec<RuleInfo> = Vec::new();
    let mut i: usize = 0;
    while i < d.policy.decode.len()
        invariant
            i <= d.policy.decode@.len() && out@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] out@[k]).id@ == d.policy.decode@[k].id@ && out@[k].words@
                    == d.policy.decode@[k].attributes@,
        decreases d.policy.decode@.len() - i,
    {
        let r = &d.policy.decode[i];
        out.push(
            RuleInfo { id: r.id.as_str().to_owned(), words: slice_to_vec(r.attributes.as_slice()) },
        );
        i += 1;
    }
    proof {
        reveal(rules_are);
    }
    out
}

/// How a close ended, in the wire's words. A device's fault stays one.
pub(crate) fn close_result_out(r: Result<Closed, FaultAt>) -> (o: Result<Closed, FaultWire>)
    ensures
        o matches Ok(c) ==> r == Ok::<Closed, FaultAt>(c),
        o matches Err(f) ==> f is Device && r is Err,
{
    match r {
        Ok(c) => Ok(c),
        Err(f) => Err(fault_at_out(f)),
    }
}

/// **Starts the session** over the open target `t`, as `c` says: places the memory, loads the
/// weights and waits for them. `row`: the number format of one row of a request's input. `policy`:
/// what the prefix cache starts from; `None`: it takes no such sizes. `several`: what is allowed on
/// more than one GPU.
#[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
#[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
pub(crate) fn start<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    t: OpenedTarget<L, R, F, T, K>,
    c: SessionConfig,
    row: TensorCodec,
    policy: Option<P::Config>,
    several: MultiGpuLimits,
) -> (r: Result<RunningSession<L, R, F, T, K, P>, NotStarted>)
    ensures
        r matches Ok(s) ==> s.runs_as(c) && s.execution_state().settings().codec == row
            && s.all_claimed(),
        r matches Ok(s) ==> s.on_several() ==> c.max_submissions_in_flight <= several.depth && (
        s.feeds() ==> several.feed),
        r matches Ok(s) ==> s.whole() && s.execution_state().spec_max_request_steps()
            == c.max_request_tokens && longest_fits(c) && forall|o| #[trigger]
            t.opened_for(o) ==> s.opened_for(o),
        r matches Ok(s) ==> windows_said(
            s.execution_state().engine().steps().schema(),
            s.execution_state().settings().stores.1,
            c,
            s.execution_state().startup().spec_opened_plans().spec_plans(),
        ),
        r matches Ok(s) ==> s.target() == t.target(),
        r matches Err(n) ==> (n.closed matches Ok(k) ==> t.ended_by(k)) && (n.closed matches Err(f)
            ==> f is Device),
{
    let ghost over = t;
    let d = t.startup().deployment().data();
    let asked = match slots_serve(&t, &row) {
        Err(why) => Err(why),
        Ok(()) => match (options_of(d, &c, row, several), policy) {
            (Ok(o), Some(p)) => Ok((o, p)),
            (Err(why), _) => Err(why),
            (Ok(_), None) => {
                let cells = if c.stores.len() > 0 {
                    c.stores[0].cells_per_unit
                } else {
                    0
                };
                Err(
                    wrong(
                        "the prefix cache takes no page of so many rows, or not so many pages: the rows of a page",
                        cells,
                    ),
                )
            },
        },
    };
    let (options, policy) = match asked {
        Ok(x) => x,
        Err(why) => return Err(NotStarted { why, closed: close_result_out(t.close()) }),
    };
    let model = ModelNames { name: c.name, rules: rules_of(d) };
    let TargetParts { devices, weights, startup, seal } = t.into_parts();
    proof {
        reveal(open_right);
        reveal(as_allowed);
    }
    match CheckedExecution::<'static, P, L, R, F, T::B, K, WaitingClient>::open(
        startup,
        weights,
        devices,
        policy,
        options,
        seal,
    ) {
        Ok((execution, _front, asked)) => {
            proof {
                lemma_windows_said(
                    execution.execution_state().engine().steps().schema(),
                    asked.options(),
                    c,
                    execution.execution_state().startup().spec_opened_plans().spec_plans(),
                );
            }
            Ok(RunningSession::of(execution, model, Ghost(over), asked))
        },
        Err((why, closed)) => Err(
            NotStarted { why: session_refused(why), closed: close_result_out(closed) },
        ),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{backs_of, host_cache_pages, page_sizes, stores_built, token_bytes};
    use coral_spec::model::value::{TensorCodec, WordKindData};
    use coral_plan_schema::open::{
        HostCacheSizesWire, OpenRefusedWire, SessionConfig, StoreConfigWire, TableConfigWire,
    };

    fn config(longest: u64, stores: Vec<StoreConfigWire>) -> SessionConfig {
        let name = b"small".to_vec();
        SessionConfig {
            name,
            stores,
            max_request_tokens: longest,
            store_by_cache: vec![],
            max_live_requests: 1,
            max_unread_outputs: 1,
            max_submissions_in_flight: 1,
            side_by_side_tokens: 0,
            max_pinned_host_bytes: 0,
            max_remembered_aux_inputs: 16,
            salt: 0,
            request_slots: 1,
            host_cache_sizes: Default::default(),
        }
    }

    /// Checked before any device is asked for anything, so no session has to open for it. A store
    /// that lets old pages go does not bound a request's length, and neither does a config without
    /// a store.
    #[test]
    fn the_longest_request_fits_every_store_that_keeps_all_of_its_pages() {
        let store = |units, back| StoreConfigWire {
            units,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: 16,
            table: Some(TableConfigWire {
                requests: 2,
                max_units_per_request: 3,
                update_plans: vec![],
            }),
            steps_read: back,
            pass_rows: false,
        };
        let built = |longest, stores| {
            stores_built(&config(longest, stores), 0)
                .map(|(tables, shapes)| (tables.len(), shapes.len()))
        };
        // Three entries of the table are 48 cached positions, two pages of the pool 32.
        assert_eq!(
            built(48, vec![store(4, None)]).ok(),
            Some((1, 1)),
            "as many as the table's row holds"
        );
        assert_eq!(
            built(1, vec![store(4, None)]).ok(),
            Some((1, 1)),
            "fewer than fit"
        );
        assert_eq!(
            built(32, vec![store(4, None), store(2, None)]).ok(),
            Some((2, 2)),
            "as many as the smaller store holds"
        );
        assert_eq!(
            built(48, vec![store(1, Some(3)), store(4, None)]).ok(),
            Some((2, 2)),
            "a window bounds no length"
        );
        assert_eq!(
            built(u64::MAX, vec![]).ok(),
            Some((0, 0)),
            "no store bounds none"
        );
        let bare = StoreConfigWire {
            table: None,
            ..store(4, None)
        };
        let long = "the longest request has more rows";
        for (longest, stores, said, told) in [
            (
                0,
                vec![store(4, None)],
                "the longest request has no row",
                vec![0],
            ),
            (0, vec![], "the longest request has no row", vec![0]),
            (49, vec![store(4, None)], long, vec![49, 0, 48]),
            (
                33,
                vec![store(4, None), store(2, None)],
                long,
                vec![33, 1, 32],
            ),
            (
                33,
                vec![store(2, None), store(4, None)],
                long,
                vec![33, 0, 32],
            ),
            (u64::MAX, vec![store(4, None)], long, vec![i64::MAX, 0, 48]),
            (
                1,
                vec![store(4, None), bare],
                "a store without a block table",
                vec![1],
            ),
        ] {
            let got = built(longest, stores).err();
            let named = matches!(&got, Some(OpenRefusedWire::Startup { why, numbers }) if why.contains(said) && *numbers == told);
            assert!(named, "{said}, {told:?}: {got:?}");
        }
    }

    /// **A page that a store sets aside counts for no request**: neither in the longest one nor in
    /// the pages that a policy is told. A store sets at most one aside, and must have another
    /// beside it.
    #[test]
    fn a_page_set_aside_counts_for_no_request() {
        let store = |units, reserved_pages| StoreConfigWire {
            units,
            reserved_pages,
            parts: 1,
            cells_per_unit: 16,
            table: Some(TableConfigWire {
                requests: 2,
                max_units_per_request: 3,
                update_plans: vec![],
            }),
            steps_read: None,
            pass_rows: false,
        };
        let built = |longest, s| {
            stores_built(&config(longest, vec![s]), 0).map(|(_, shapes)| shapes[0].reserved_pages)
        };
        assert_eq!(
            (built(32, store(3, 1)).ok(), built(48, store(3, 0)).ok()),
            (Some(1), Some(0))
        );
        assert_eq!(
            built(48, store(4, 1)).ok(),
            Some(1),
            "the table's row is the shorter one"
        );
        assert!(
            matches!(built(33, store(3, 1)), Err(OpenRefusedWire::Startup { numbers, .. }) if numbers == [33, 0, 32])
        );
        for s in [store(4, 2), store(1, 1)] {
            let told = s.reserved_pages as i64;
            let got = built(1, s).err();
            let named = matches!(&got, Some(OpenRefusedWire::Startup { why, numbers }) if why.contains("sets one page aside") && *numbers == [told]);
            assert!(named, "{told}: {got:?}");
        }
        assert_eq!(
            page_sizes(&config(1, vec![store(9, 0), store(7, 1)])),
            Some((6, 16))
        );
    }

    /// The stores that keep every page get the first numbers, in the config's order, and each names
    /// its own table.
    #[test]
    fn the_stores_that_keep_every_page_come_first() {
        let store = |units, back| StoreConfigWire {
            units,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: 16,
            table: Some(TableConfigWire {
                requests: 2,
                max_units_per_request: 3,
                update_plans: vec![],
            }),
            steps_read: back,
            pass_rows: false,
        };
        let stores = vec![
            store(7, Some(3)),
            store(4, None),
            store(8, Some(5)),
            store(5, None),
        ];
        let (tables, shapes) = stores_built(&config(1, stores), 0).expect("stores");
        assert_eq!(
            tables.iter().map(|t| t.page_count).collect::<Vec<_>>(),
            [7, 4, 8, 5],
            "the plans' order"
        );
        let of: Vec<_> = shapes.iter().map(|h| (h.units, h.table)).collect();
        assert_eq!(of, [(4, Some(1)), (5, Some(3)), (7, Some(0)), (8, Some(2))]);
    }

    /// **Each store of the session gets its own number of places in the host's memory**, though the
    /// config names the one that is read through a window first. Refused, with the number: a list
    /// with more or fewer numbers than stores, and a store without a place.
    #[test]
    fn a_number_of_host_cache_pages_goes_to_its_own_store() {
        let store = |back| StoreConfigWire {
            units: 4,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: 16,
            table: Some(TableConfigWire {
                requests: 2,
                max_units_per_request: 3,
                update_plans: vec![],
            }),
            steps_read: back,
            pass_rows: false,
        };
        let said = |pages: &[u64]| {
            let host_cache_sizes = HostCacheSizesWire {
                pages: pages.to_vec(),
                recurrent_states: 0,
                max_copies_in_flight: 1,
            };
            let c = SessionConfig {
                host_cache_sizes,
                ..config(1, vec![store(Some(9)), store(None)])
            };
            stores_built(&c, 0).and_then(|(_, shapes)| host_cache_pages(&c, &shapes))
        };
        assert_eq!(
            said(&[64, 900]),
            Ok(vec![900, 64]),
            "the one that keeps all comes first"
        );
        for (pages, why, number) in [
            (&[900][..], "not one number for each store", 1),
            (&[64, 900, 7], "not one number for each store", 3),
            (&[0, 900], "the pages of a store in the host cache", 0),
            (
                &[64, 1 << 32],
                "the pages of a store in the host cache",
                1 << 32,
            ),
        ] {
            let got = said(pages);
            let named = matches!(&got, Err(OpenRefusedWire::Startup { why: w, numbers }) if w.contains(why) && numbers[..] == [number]);
            assert!(named, "{pages:?}: {got:?}");
        }
    }

    /// The request slots keep four bytes of a token. A row of several numbers is as wide as all of
    /// them: by the width of one alone such a model would start, and no request would ever get a
    /// slot.
    #[test]
    fn a_token_is_as_wide_as_its_whole_row() {
        let of = |kind, shape: &[u64]| token_bytes(&TensorCodec::Int(kind), shape);
        assert_eq!(of(WordKindData::U32, &[]), 4);
        assert_eq!(of(WordKindData::I32, &[1, 1]), 4);
        assert_eq!(of(WordKindData::I64, &[]), 8);
        assert_eq!(of(WordKindData::U32, &[2]), 8, "two numbers a token");
        assert_eq!(of(WordKindData::U32, &[3, 2]), 24);
        assert_eq!(of(WordKindData::U32, &[0]), 0);
        assert_eq!(
            of(WordKindData::U32, &[1 << 62, 2]),
            u64::MAX,
            "past 64 bits"
        );
    }

    /// What each store keeps is what the config says, in the session's order; a number that no step
    /// count can hold is refused.
    #[test]
    fn what_each_store_keeps_is_the_configs_word() {
        let store = |back| StoreConfigWire {
            units: 4,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: 16,
            table: None,
            steps_read: back,
            pass_rows: false,
        };
        let store = |back| StoreConfigWire {
            table: Some(TableConfigWire {
                requests: 2,
                max_units_per_request: 3,
                update_plans: vec![],
            }),
            ..store(back)
        };
        let said = |backs: &[Option<u64>]| {
            let c = config(1, backs.iter().map(|b| store(*b)).collect());
            stores_built(&c, 0).and_then(|(_, shapes)| backs_of(&c, &shapes))
        };
        assert_eq!(
            said(&[Some(1024), None, Some(9)]),
            Ok(vec![None, Some(1024), Some(9)]),
            "the one that keeps all comes first"
        );
        let past = 1 << 32;
        assert!(
            matches!(said(&[Some(past)]), Err(OpenRefusedWire::Startup { numbers, .. }) if numbers[..] == [past as i64])
        );
    }
}
