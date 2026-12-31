//! **The block tables of a startup** ([`open_tables`]): each is built from its sizes and opened
//! with its own update plans, no plan is in the lists of two tables, and no two tables share a
//! buffer or an allocation. The pages of each cache are named by its own store's table
//! ([`check_pages`]).
use super::checked::check_updates;
use super::refusal::PathRefused;
use super::TableSizes;
use crate::session::opened_plans::{OpenedPlans, PlanOpened};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    check_facts_placed, check_first_on,
};
use coral_runtime_table_checks::staged_facts::table_of::{
    check_caches_on, check_passes_on, check_stores_on,
};
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_runtime_table_checks::staged_facts::table_open::{buffers_of, open_table, UpdatePlan};
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_runtime_session_tables::ids::StoreShape;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use crate::session::path::each_table::{find_pass_store, find_pass_table};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::checked::lemma_checked_moved,
    super::sizes::update_fits,
    crate::session::homes::pools::pools_den,
    crate::session::opened_plans::units_listed,
    crate::session::path::each_table::{
        buffers_apart, caches_tabled, copies_apart, pass_store_from, lemma_rows_list, names_tables,
        pages_aside, pages_tabled, pass_table_index, pass_tabled, passes_aside, plans_apart,
        plans_tabled, pools_on_tables, rows_list, steps_tabled, tables_apart,
    },
    crate::session::path::groups::{update_plans_have_kind, writers_right},
    crate::session::path::table_slots::sizes_are,
    coral_runtime_table_checks::staged_facts::carried::table_facts::updates_keep,
    coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter,
    coral_runtime_table_checks::staged_facts::table_of::{
        caches_on, dens, pass_table, passes_on, rows_apart, stores_on,
    },
    coral_runtime_table_checks::staged_facts::table_open::{
        rows_of, table_opened, update_opened, updates_opened,
    },
    coral_runtime_table_checks::staged_facts::table_words::is_table,
    coral_plan_ir::ids::BufferIx,
    coral_plan_dataflow::kept_cache_writes::{caches_listed, PagedCacheLayout},
    coral_plan_ir::bounds::input_bounds_ok,
};

verus! {

// ---------------------------------------------------------------- What the check says
/// The rows of each table and its entries per row.
// verus-lint: allow(no-new-open-spec): one map
pub(super) open spec fn table_shapes(ts: Seq<BlockTable>) -> Seq<(int, int)> {
    ts.map_values(|t: BlockTable| (t.rows(), t.width()))
}

/// The number of pages that the words of each table can name.
// verus-lint: allow(no-new-open-spec): one map
pub(super) open spec fn table_pools(ts: Seq<BlockTable>) -> Seq<int> {
    ts.map_values(|t: BlockTable| t.pool())
}

/// Every table is new: no GPU holds it.
#[verifier::opaque]
pub(super) open spec fn tables_fresh(ts: Seq<BlockTable>) -> bool {
    forall|t: int| 0 <= t < ts.len() ==> (#[trigger] ts[t]).wf() && !ts[t].held()
}

/// **One table and its own update plans fit the plans of verified startup.** `size`: the table's
/// shape and the number of pages in its pool.
#[verifier::opaque]
pub(super) open spec fn one_opened<U>(
    raw: DeploymentData,
    load: int,
    plans: Seq<PlanOpened<U>>,
    update: Seq<UpdatePlan>,
    size: ((int, int), int),
) -> bool {
    table_opened(raw, update, load as usize, Some(size.0)) && update_plans_have_kind(plans, update)
        && updates_keep(raw, update, Some(size.0), size.1)
}

/// **Every table fits the plans, each with its own update plans** (`one_opened`), and no plan
/// writes two of them. If there is no table, no plan reads one.
#[verifier::opaque]
pub(super) open spec fn tables_opened<U>(
    raw: DeploymentData,
    load: int,
    plans: Seq<PlanOpened<U>>,
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
    pools: Seq<int>,
) -> bool {
    &&& update@.len() == shapes.len() && pools.len() == shapes.len() && plans_apart(update)
        && tables_apart(raw, update)
    &&& shapes.len() == 0 ==> table_opened(raw, Seq::empty(), load as usize, None)
    &&& forall|t: int|
        0 <= t < shapes.len() ==> one_opened(
            raw,
            load,
            plans,
            #[trigger] update@[t],
            (shapes[t], pools[t]),
        )
}

/// What `tables_opened` says of table `t`.
pub(super) proof fn lemma_one_opened<U>(
    raw: DeploymentData,
    load: int,
    plans: Seq<PlanOpened<U>>,
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
    pools: Seq<int>,
    t: int,
)
    requires
        tables_opened(raw, load, plans, update, shapes, pools) && 0 <= t < shapes.len(),
    ensures
        update@.len() == shapes.len() && pools.len() == shapes.len(),
        table_opened(raw, update@[t], load as usize, Some(shapes[t])) && update_plans_have_kind(
            plans,
            update@[t],
        ) && updates_keep(raw, update@[t], Some(shapes[t]), pools[t]),
        update@[t].len() > 0 && forall|x: int|
            0 <= x < update@[t].len() ==> (#[trigger] update@[t][x]).plan < raw.plans@.len(),
{
    reveal(tables_opened);
    assert(one_opened(raw, load, plans, update@[t], (shapes[t], pools[t])));
    reveal(one_opened);
    reveal(table_opened);
    reveal(updates_opened);
    reveal(update_opened);
}

/// The update plans fit the tables' sizes, as the slot counts need them (`update_fits`).
pub(super) proof fn lemma_tables_fit<U>(
    raw: DeploymentData,
    load: int,
    plans: Seq<PlanOpened<U>>,
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
    pools: Seq<int>,
    sizes: Seq<(usize, usize)>,
)
    requires
        tables_opened(raw, load, plans, update, shapes, pools) && sizes_are(sizes, shapes),
    ensures
        update_fits(raw, update, sizes, shapes),
{
    reveal(update_fits);
    reveal(sizes_are);
    assert forall|t: int| 0 <= t < shapes.len() implies #[trigger] shapes[t] == (
        sizes[t].0 as int,
        sizes[t].1 as int,
    ) && updates_opened(raw, update@[t], shapes[t].0, shapes[t].1) by {
        lemma_one_opened(raw, load, plans, update, shapes, pools, t);
        reveal(table_opened);
    }
    reveal(tables_opened);
}

/// **The check of the tables still holds after the units are moved**, since it does not read where
/// a list of units lies.
pub(super) proof fn lemma_tables_moved<U>(
    raw: DeploymentData,
    load: int,
    o: (OpenedPlans<U>, OpenedPlans<U>),
    list: Seq<U>,
    writers: Seq<Option<PlanBlockWriter>>,
    update: Ragged<UpdatePlan>,
    size: super::TableShapesAndPages,
)
    requires
        o.1.spec_plans().len() == o.0.spec_plans().len() && o.0.spec_plans().len()
            == raw.plans@.len(),
        forall|p: int|
            0 <= p < o.0.spec_plans().len() ==> units_listed(
                o.0.spec_plans()[p],
                #[trigger] o.1.spec_plans()[p],
                list,
            ),
        writers_right(raw, o.0.spec_plans(), writers) && tables_opened(
            raw,
            load,
            o.0.spec_plans(),
            update,
            size.0,
            size.1,
        ),
    ensures
        writers_right(raw, o.1.spec_plans(), writers) && tables_opened(
            raw,
            load,
            o.1.spec_plans(),
            update,
            size.0,
            size.1,
        ),
{
    let none = Seq::<UpdatePlan>::empty();
    assert(update_plans_have_kind(o.0.spec_plans(), none)) by {
        reveal(update_plans_have_kind);
    }
    lemma_checked_moved(raw, o, list, writers, none);
    assert forall|t: int| 0 <= t < size.0.len() implies one_opened(
        raw,
        load,
        o.1.spec_plans(),
        #[trigger] update@[t],
        (size.0[t], size.1[t]),
    ) by {
        lemma_one_opened(raw, load, o.0.spec_plans(), update, size.0, size.1, t);
        lemma_checked_moved(raw, o, list, writers, update@[t]);
        reveal(one_opened);
    }
    reveal(tables_opened);
}

// ---------------------------------------------------------------- The check
/// The tables of a startup, with what the slot counts read of them.
pub(super) struct OpenTables {
    /// The tables, each for the pages of its store.
    pub tables: Vec<BlockTable>,
    /// The update plans of each table.
    pub update: Ragged<UpdatePlan>,
    /// The rows of each table and its entries per row.
    pub sizes: Vec<(usize, usize)>,
}

/// **Builds each table from its sizes and reads its update plans** (`open_table`). Refused if the
/// sizes make no table, if a plan that is not on a table's own list writes it, if a plan on the
/// list is of another kind, or if one plan is on two lists.
pub(super) fn open_tables<U>(
    d: &DeploymentData,
    o: &OpenedPlans<U>,
    asked: &[TableSizes],
    load: usize,
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<OpenTables, PathRefused>)
    requires
        plans_listed(*d, events@),
        input_bounds_ok(*d) && d.plans@.len() == o.spec_plans().len(),
    ensures
        r matches Ok(x) ==> {
            let (shapes, pools) = (table_shapes(x.tables@), table_pools(x.tables@));
            &&& tables_opened(*d, load as int, o.spec_plans(), x.update, shapes, pools)
            &&& tables_fresh(x.tables@) && sizes_are(x.sizes@, shapes)
            &&& shapes == asked@.map_values(|t: TableSizes| (t.size.0 as int, t.size.1 as int))
                && pools == asked@.map_values(|t: TableSizes| t.page_count as int)
        },
{
    let mut tables: Vec<BlockTable> = Vec::new();
    let mut update: Ragged<UpdatePlan> = Ragged::new();
    let mut sizes: Vec<(usize, usize)> = Vec::new();
    if asked.is_empty() {
        // Without a table, no plan may read one.
        let us = match open_table(d, None, load, events, steps) {
            Ok(us) => us,
            Err(why) => return Err(PathRefused::Table(why)),
        };
        assert(us@ =~= Seq::empty()) by {
            reveal(table_opened);
        }
    }
    let mut t: usize = 0;
    while t < asked.len()
        invariant
            t <= asked@.len() && input_bounds_ok(*d) && d.plans@.len() == o.spec_plans().len(),
            plans_listed(*d, events@),
            asked@.len() == 0 ==> table_opened(*d, Seq::empty(), load, None),
            tables@.len() == t && update@.len() == t && sizes@.len() == t,
            forall|i: int|
                0 <= i < t ==> (#[trigger] tables@[i]).wf() && !tables@[i].held()
                    && tables@[i].pool() == asked@[i].page_count,
            forall|i: int|
                #![trigger tables@[i]]
                #![trigger sizes@[i]]
                0 <= i < t ==> sizes@[i] == asked@[i].size && tables@[i].rows() == sizes@[i].0
                    && tables@[i].width() == sizes@[i].1,
            forall|i: int|
                0 <= i < t ==> one_opened(
                    *d,
                    load as int,
                    o.spec_plans(),
                    #[trigger] update@[i],
                    ((tables@[i].rows(), tables@[i].width()), tables@[i].pool()),
                ),
            forall|i: int, j: int|
                0 <= i < j < t ==> lists_apart(*d, #[trigger] update@[i], #[trigger] update@[j]),
        decreases asked@.len() - t,
    {
        let a = &asked[t];
        let table = match BlockTable::open(a.page_count, a.size.0, a.size.1) {
            Some(x) => x,
            None => return Err(PathRefused::TableSize),
        };
        let us = match open_table(d, Some((a.plans.as_slice(), &table)), load, events, steps) {
            Ok(us) => us,
            Err(why) => return Err(PathRefused::Table(why)),
        };
        check_updates(o, d.plans.len(), us.as_slice())?;
        proof {
            reveal(one_opened);
            lemma_plans_there(*d, load, us@, (a.size.0 as int, a.size.1 as int));
        }
        let mut i: usize = 0;
        while i < update.rows()
            invariant
                i <= update@.len() && us@.len() > 0 && forall|x: int|
                    0 <= x < us@.len() ==> (#[trigger] us@[x]).plan < d.plans@.len(),
                forall|j: int|
                    0 <= j < update@.len() ==> one_opened(
                        *d,
                        load as int,
                        o.spec_plans(),
                        #[trigger] update@[j],
                        ((tables@[j].rows(), tables@[j].width()), tables@[j].pool()),
                    ),
                forall|j: int| 0 <= j < i ==> lists_apart(*d, #[trigger] update@[j], us@),
            decreases update@.len() - i,
        {
            proof {
                reveal(one_opened);
                lemma_plans_there(
                    *d,
                    load,
                    update@[i as int],
                    (tables@[i as int].rows(), tables@[i as int].width()),
                );
            }
            if let Some(q) = shared_plan(update.row(i), us.as_slice()) {
                return Err(PathRefused::UpdateTwice { plan: q });
            }
            if let Some(b) = shared_copy(d, update.row(i), us.as_slice()) {
                return Err(PathRefused::TableTwice { buffer: b });
            }
            if let Some(b) = shared_copy(d, us.as_slice(), update.row(i)) {
                return Err(PathRefused::TableTwice { buffer: b });
            }
            assert(lists_apart(*d, update@[i as int], us@)) by {
                reveal(lists_apart);
            }
            i += 1;
        }
        tables.push(table);
        update.append_row(us);
        sizes.push(a.size);
        t += 1;
    }
    proof {
        let (us, shapes, pools) = (update, table_shapes(tables@), table_pools(tables@));
        reveal(tables_fresh);
        assert(plans_apart(us)) by {
            reveal(plans_apart);
            reveal(lists_apart);
            reveal(plans_differ);
            assert forall|i: int, j: int, x: int, y: int|
                #![trigger us@[i][x], us@[j][y]]
                0 <= i < us@.len() && 0 <= j < us@.len() && i != j && 0 <= x < us@[i].len() && 0
                    <= y < us@[j].len() implies us@[i][x].plan != us@[j][y].plan by {
                assert(us@[i] == update@[i] && us@[j] == update@[j]);
                if i < j {
                    assert(lists_apart(*d, update@[i], update@[j]));
                } else {
                    assert(lists_apart(*d, update@[j], update@[i]));
                }
            }
        }
        assert(tables_apart(*d, us)) by {
            reveal(tables_apart);
            assert forall|i: int, j: int|
                0 <= i < us@.len() && 0 <= j < us@.len() && i != j implies copies_apart(
                *d,
                #[trigger] us@[i],
                #[trigger] us@[j],
            ) by {
                assert(us@[i] == update@[i] && us@[j] == update@[j]);
                reveal(lists_apart);
                if i < j {
                    assert(lists_apart(*d, update@[i], update@[j]));
                } else {
                    assert(lists_apart(*d, update@[j], update@[i]));
                }
            }
        }
        assert(tables_opened(*d, load as int, o.spec_plans(), us, shapes, pools)) by {
            reveal(tables_opened);
            assert forall|i: int| 0 <= i < shapes.len() implies one_opened(
                *d,
                load as int,
                o.spec_plans(),
                #[trigger] us@[i],
                (shapes[i], pools[i]),
            ) by {
                assert(us@[i] == update@[i]);
            }
        }
        assert(sizes_are(sizes@, shapes)) by {
            reveal(sizes_are);
            assert forall|i: int| 0 <= i < shapes.len() implies #[trigger] shapes[i] == (
                sizes@[i].0 as int,
                sizes@[i].1 as int,
            ) by {
                assert(tables@[i].rows() == sizes@[i].0);
            }
        }
        assert(shapes =~= asked@.map_values(|t: TableSizes| (t.size.0 as int, t.size.1 as int)))
            by {
            assert forall|i: int| 0 <= i < shapes.len() implies shapes[i] == (
                asked@[i].size.0 as int,
                asked@[i].size.1 as int,
            ) by {
                assert(tables@[i].rows() == sizes@[i].0);
            }
        }
        assert(pools =~= asked@.map_values(|t: TableSizes| t.page_count as int));
    }
    Ok(OpenTables { tables, update, sizes })
}

/// Two tables have no plan, buffer or allocation in common (`tables_apart`).
#[verifier::opaque]
spec fn lists_apart(raw: DeploymentData, a: Seq<UpdatePlan>, b: Seq<UpdatePlan>) -> bool {
    plans_differ(a, b) && copies_apart(raw, a, b) && copies_apart(raw, b, a)
}

/// No plan is on both lists.
#[verifier::opaque]
spec fn plans_differ(a: Seq<UpdatePlan>, b: Seq<UpdatePlan>) -> bool {
    forall|x: int, y: int|
        0 <= x < a.len() && 0 <= y < b.len() ==> (#[trigger] a[x]).plan != (#[trigger] b[y]).plan
}

/// An opened table has at least one update plan, and each is a plan of the deployment.
proof fn lemma_plans_there(raw: DeploymentData, load: usize, us: Seq<UpdatePlan>, shape: (int, int))
    requires
        table_opened(raw, us, load, Some(shape)),
    ensures
        us.len() > 0 && forall|x: int|
            0 <= x < us.len() ==> (#[trigger] us[x]).plan < raw.plans@.len(),
{
    reveal(table_opened);
    reveal(updates_opened);
    reveal(update_opened);
}

/// A copy that a plan of `b` writes and that is also written by the first plan of `a`, or that
/// shares an allocation with a copy which that plan writes.
fn shared_copy(d: &DeploymentData, a: &[UpdatePlan], b: &[UpdatePlan]) -> (r: Option<usize>)
    requires
        a@.len() > 0 && forall|y: int|
            0 <= y < b@.len() ==> (#[trigger] b@[y]).plan < d.plans@.len(),
    ensures
        r is None ==> copies_apart(*d, a@, b@),
{
    let own = &a[0].copies;
    let mut c: usize = 0;
    while c < own.len()
        invariant
            c <= own@.len() && own@ == a@[0].copies@ && a@.len() > 0,
            forall|y: int| 0 <= y < b@.len() ==> (#[trigger] b@[y]).plan < d.plans@.len(),
            forall|i: int, y: int, e: int|
                #![trigger own@[i], b@[y].copies@[e]]
                0 <= i < c && 0 <= y < b@.len() && 0 <= e < b@[y].copies@.len() ==> buffers_apart(
                    d.plans@[b@[y].plan as int].frame,
                    own@[i].table,
                    b@[y].copies@[e].table,
                ),
        decreases own@.len() - c,
    {
        let t = own[c].table;
        let mut y: usize = 0;
        while y < b.len()
            invariant
                y <= b@.len() && forall|y: int|
                    0 <= y < b@.len() ==> (#[trigger] b@[y]).plan < d.plans@.len(),
                forall|i: int, e: int|
                    #![trigger b@[i].copies@[e]]
                    0 <= i < y && 0 <= e < b@[i].copies@.len() ==> buffers_apart(
                        d.plans@[b@[i].plan as int].frame,
                        t,
                        b@[i].copies@[e].table,
                    ),
            decreases b@.len() - y,
        {
            let (bs, cs) = (&d.plans[b[y].plan].frame.buffers, &b[y].copies);
            let mut e: usize = 0;
            while e < cs.len()
                invariant
                    y < b@.len() && e <= cs@.len() && cs@ == b@[y as int].copies@ && bs@
                        == d.plans@[b@[y as int].plan as int].frame.buffers@,
                    forall|i: int|
                        0 <= i < e ==> buffers_apart(
                            d.plans@[b@[y as int].plan as int].frame,
                            t,
                            (#[trigger] cs@[i]).table,
                        ),
                decreases cs@.len() - e,
            {
                let u = cs[e].table;
                if t.0 == u.0 || (t.0 < bs.len() as u64 && u.0 < bs.len() as u64
                    && bs[t.0 as usize].alloc == bs[u.0 as usize].alloc) {
                    return Some(u.0 as usize);
                }
                e += 1;
            }
            y += 1;
        }
        c += 1;
    }
    proof {
        reveal(copies_apart);
    }
    None
}

/// A plan that is on both lists.
fn shared_plan(a: &[UpdatePlan], b: &[UpdatePlan]) -> (r: Option<usize>)
    ensures
        r is None ==> plans_differ(a@, b@),
{
    let mut x: usize = 0;
    while x < a.len()
        invariant
            x <= a@.len(),
            forall|i: int, y: int|
                0 <= i < x && 0 <= y < b@.len() ==> (#[trigger] a@[i]).plan != (
                #[trigger] b@[y]).plan,
        decreases a@.len() - x,
    {
        let q = a[x].plan;
        let mut y: usize = 0;
        while y < b.len()
            invariant
                y <= b@.len() && x < a@.len() && q == a@[x as int].plan,
                forall|j: int| 0 <= j < y ==> q != (#[trigger] b@[j]).plan,
            decreases b@.len() - y,
        {
            if b[y].plan == q {
                return Some(q);
            }
            y += 1;
        }
        x += 1;
    }
    proof {
        reveal(plans_differ);
    }
    None
}

/// **Checks that each cache's store names the table by which the GPU looks up its pages, and that
/// this table is for the store's own pages.** Refused if a store names a table that does not exist,
/// or names none though the session has tables, or if the table is for another number of pages.
pub(super) fn check_pages(
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    tables: &[BlockTable],
) -> (r: Result<(), PathRefused>)
    requires
        tables_fresh(tables@) && pools@.len() == stores.1@.len(),
        forall|c: int| 0 <= c < stores.1@.len() ==> (#[trigger] stores.1@[c]) < stores.0@.len(),
    ensures
        r is Ok ==> pools_on_tables(
            pools_den(pools@),
            (stores.0@, stores.1@.map_values(|s: usize| s as int)),
            table_pools(tables@),
        ),
{
    let mut c: usize = 0;
    while c < pools.len()
        invariant
            c <= pools@.len() && tables_fresh(tables@) && pools@.len() == stores.1@.len(),
            forall|i: int| 0 <= i < stores.1@.len() ==> (#[trigger] stores.1@[i]) < stores.0@.len(),
            forall|i: int|
                #![trigger pools@[i]]
                #![trigger stores.1@[i]]
                0 <= i < c ==> match stores.0@[stores.1@[i] as int].table {
                    Some(t) => t < tables@.len() && pools@[i].1 == tables@[t as int].pool(),
                    None => tables@.len() == 0,
                },
        decreases pools@.len() - c,
    {
        assert(stores.1@[c as int] < stores.0@.len());
        let of = stores.0[stores.1[c]].table;
        let fits = match of {
            Some(t) => {
                proof {
                    reveal(tables_fresh);
                    assert(t < tables@.len() ==> tables@[t as int].wf());
                }
                t < tables.len() && tables[t].pages() == pools[c].1
            },
            None => tables.is_empty(),
        };
        if !fits {
            return Err(PathRefused::TablePool { cache: c });
        }
        c += 1;
    }
    proof {
        reveal(pools_on_tables);
        let (den, ix, of) = (
            pools_den(pools@),
            stores.1@.map_values(|s: usize| s as int),
            table_pools(tables@),
        );
        assert forall|i: int|
            #![trigger den[i]]
            #![trigger ix[i]]
            0 <= i < den.len() implies match stores.0@[ix[i]].table {
            Some(t) => t < of.len() && den[i].1 == of[t as int],
            None => of.len() == 0,
        } by {
            assert(den[i].1 == pools@[i].1 && ix[i] == stores.1@[i]);
        }
    }
    Ok(())
}

/// **Checks that each page number is looked up in its own store's table** (`pages_tabled`), once a
/// session, after all tables are opened: first the facts of the caches, then the records of every
/// plan. `cs`: the caches of the plans; `t`: the tables as they were opened.
pub(super) fn check_tabled<U>(
    d: &DeploymentData,
    o: &OpenedPlans<U>,
    (cs, stores): (&Vec<PagedCacheLayoutData>, &(Vec<StoreShape>, Vec<usize>)),
    t: &OpenTables,
    load: Ghost<int>,
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<(), PathRefused>)
    requires
        plans_listed(*d, events@),
        input_bounds_ok(*d) && d.plans@.len() == o.spec_plans().len() && caches_listed(*d, cs@)
            && forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
        tables_opened(
            *d,
            load@,
            o.spec_plans(),
            t.update,
            table_shapes(t.tables@),
            table_pools(t.tables@),
        ) && sizes_are(t.sizes@, table_shapes(t.tables@)),
    ensures
        r is Ok ==> forall|pools: Seq<(PagedCacheLayout, int)>, named: (Seq<StoreShape>, Seq<int>)|
            named == (stores.0@, stores.1@.map_values(|s: usize| s as int)) && pools.len()
                == cs@.len() && (forall|i: int|
                0 <= i < cs@.len() ==> cs@[i].den() == (#[trigger] pools[i]).0)
                ==> #[trigger] pages_tabled(
                *d,
                o.spec_plans(),
                (pools, named),
                t.update,
                table_shapes(t.tables@),
            ),
{
    let ghost (us, shapes) = (t.update, table_shapes(t.tables@));
    let of = cache_table_indices(cs.len(), stores, t.tables.len())?;
    let ts = build_table_shapes::<U>(t, Ghost((*d, load@, o.spec_plans())));
    if let Err(why) = check_caches_on(d, cs, of.as_slice(), ts.as_slice(), events, steps) {
        return Err(PathRefused::CacheTable(why));
    }
    check_plan_tables(o, d.plans.len(), ts.as_slice(), find_pass_table(stores.0.as_slice()))?;
    check_passes_aside(o, d.plans.len(), stores.0.as_slice())?;
    proof {
        let rows = rows_list(us, shapes);
        lemma_rows_apart(*d, load@, o.spec_plans(), us, shapes, table_pools(t.tables@));
        assert forall|pools: Seq<(PagedCacheLayout, int)>, named: (Seq<StoreShape>, Seq<int>)|
            named == (stores.0@, stores.1@.map_values(|s: usize| s as int)) && pools.len()
                == cs@.len() && (forall|i: int|
                0 <= i < cs@.len() ==> cs@[i].den() == (
                #[trigger] pools[i]).0) implies #[trigger] pages_tabled(
            *d,
            o.spec_plans(),
            (pools, named),
            us,
            shapes,
        ) by {
            assert(names_tables(cs@, of@, pools, named)) by {
                reveal(names_tables);
                assert forall|i: int|
                    #![trigger pools[i]]
                    #![trigger of@[i]]
                    0 <= i < pools.len() implies cs@[i].den() == pools[i].0
                    && named.0[named.1[i]].table == Some(of@[i]) by {
                    assert(stores.0@[stores.1@[i] as int].table == Some(of@[i]));
                }
            }
            assert(caches_on(*d, cs@, of@, rows));
            reveal(caches_tabled);
            reveal(pages_tabled);
        }
    }
    Ok(())
}

/// The table that each cache's store names. Refused with the cache if there is no table with that
/// number. `n`: the number of caches; `tables`: the number of tables.
fn cache_table_indices(n: usize, stores: &(Vec<StoreShape>, Vec<usize>), tables: usize) -> (r:
    Result<Vec<usize>, PathRefused>)
    ensures
        r matches Ok(of) ==> of@.len() == n && stores.1@.len() == n && forall|i: int|
            #![trigger of@[i]]
            #![trigger stores.1@[i]]
            0 <= i < n ==> stores.1@[i] < stores.0@.len() && stores.0@[stores.1@[i] as int].table
                == Some(of@[i]),
{
    if stores.1.len() != n {
        return Err(PathRefused::Stores);
    }
    let mut of: Vec<usize> = Vec::with_capacity(n);
    let mut c: usize = 0;
    while c < n
        invariant
            c <= n && stores.1@.len() == n && of@.len() == c,
            forall|i: int|
                #![trigger of@[i]]
                #![trigger stores.1@[i]]
                0 <= i < c ==> stores.1@[i] < stores.0@.len()
                    && stores.0@[stores.1@[i] as int].table == Some(of@[i]),
        decreases n - c,
    {
        let s = stores.1[c];
        if s >= stores.0.len() {
            return Err(PathRefused::Stores);
        }
        match stores.0[s].table {
            Some(t) if t < tables => of.push(t),
            _ => return Err(PathRefused::TablePool { cache: c }),
        }
        c += 1;
    }
    Ok(of)
}

/// The tables in the form that the checks of the plans take.
fn build_table_shapes<U>(
    t: &OpenTables,
    of: Ghost<(DeploymentData, int, Seq<PlanOpened<U>>)>,
) -> (r: Vec<TableShape>)
    requires
        tables_opened(
            of@.0,
            of@.1,
            of@.2,
            t.update,
            table_shapes(t.tables@),
            table_pools(t.tables@),
        ) && sizes_are(t.sizes@, table_shapes(t.tables@)),
    ensures
        dens(r@) == rows_list(t.update, table_shapes(t.tables@)),
{
    let ghost (us, shapes) = (t.update, table_shapes(t.tables@));
    let mut out: Vec<TableShape> = Vec::with_capacity(t.update.rows());
    let mut i: usize = 0;
    proof {
        reveal(tables_opened);
        reveal(sizes_are);
        lemma_rows_list(us, shapes);
    }
    while i < t.update.rows()
        invariant
            i <= t.update@.len() && us == t.update && shapes == table_shapes(t.tables@)
                && shapes.len() == t.update@.len() && t.sizes@.len() == shapes.len(),
            tables_opened(of@.0, of@.1, of@.2, us, shapes, table_pools(t.tables@)) && sizes_are(
                t.sizes@,
                shapes,
            ) && out@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] out@[j]).den() == rows_of(us@[j], Some(shapes[j])),
        decreases t.update@.len() - i,
    {
        proof {
            lemma_one_opened(of@.0, of@.1, of@.2, us, shapes, table_pools(t.tables@), i as int);
            reveal(sizes_are);
            assert(us@[i as int] == t.update@[i as int] && shapes[i as int] == (
                t.sizes@[i as int].0 as int,
                t.sizes@[i as int].1 as int,
            ));
        }
        let (rows, width) = t.sizes[i];
        out.push(TableShape { buffers: buffers_of(&t.update.row(i)[0]), rows, width });
        i += 1;
    }
    assert(dens(out@) =~= rows_list(us, shapes));
    out
}

/// Checks the records of every plan, store by store, and what the block of a plan that only
/// proposes leaves open, against table `at`, that of the store which has its passes' positions.
fn check_plan_tables<U>(o: &OpenedPlans<U>, n: usize, ts: &[TableShape], at: usize) -> (r: Result<
    (),
    PathRefused,
>)
    requires
        n == o.spec_plans().len(),
    ensures
        r is Ok ==> plans_tabled(o.spec_plans(), dens(ts@), at as int),
{
    let none = TableShape { buffers: Vec::new(), rows: 0, width: 0 };
    let first = if at >= ts.len() {
        &none
    } else {
        &ts[at]
    };
    assert(first.den() == pass_table(dens(ts@), at as int)) by {
        assert(none.den().buffers =~= Seq::empty());
    }
    let mut q: usize = 0;
    while q < n
        invariant
            q <= n == o.spec_plans().len() && first.den() == pass_table(dens(ts@), at as int),
            forall|p: int|
                0 <= p < q ==> steps_tabled(#[trigger] o.spec_plans()[p], dens(ts@)) && pass_tabled(
                    o.spec_plans()[p],
                    first.den(),
                ),
        decreases n - q,
    {
        let passes = matches!(o.plan(q).plan_invocation_kind(), InvocationKind::Proposes);
        if passes {
            if let Err(why) = check_facts_placed(o.plan(q).uploads(), first) {
                return Err(PathRefused::PassTable { plan: q, why });
            }
            if let Some(w) = o.plan(q).plain_writer() {
                if let Err(why) = check_first_on(w.first.as_slice(), first) {
                    return Err(PathRefused::PassTable { plan: q, why });
                }
            }
        }
        let cells = o.plan(q).table_places().cells.as_slice();
        let found = if passes {
            check_passes_on(cells, first)
        } else {
            check_stores_on(cells, ts)
        };
        if let Err(why) = found {
            return Err(PathRefused::PlanTables { plan: q, why });
        }
        q += 1;
    }
    proof {
        reveal(plans_tabled);
    }
    Ok(())
}

/// Decides `passes_aside`. Refused with the first plan whose passes load more pages by a fixed
/// place than the store that has their positions reserves.
fn check_passes_aside<U>(o: &OpenedPlans<U>, n: usize, stores: &[StoreShape]) -> (r: Result<
    (),
    PathRefused,
>)
    requires
        n == o.spec_plans().len(),
    ensures
        r is Ok ==> passes_aside(o.spec_plans(), stores@),
{
    let at = find_pass_store(stores);
    let kept = if at >= stores.len() {
        0
    } else {
        stores[at].reserved_pages
    };
    let mut q: usize = 0;
    while q < n
        invariant
            q <= n == o.spec_plans().len() && kept == (if stores@.len() > 0 {
                stores@[pass_store_from(stores@, 0)].reserved_pages
            } else {
                0
            }),
            forall|p: int|
                0 <= p < q && (#[trigger] o.spec_plans()[p]).spec_plan_invocation_kind() is Proposes
                    ==> pages_aside(o.spec_plans()[p]) <= kept,
        decreases n - q,
    {
        if let (InvocationKind::Proposes, Some(w)) = (
            o.plan(q).plan_invocation_kind(),
            o.plan(q).plain_writer(),
        ) {
            if w.aside > kept {
                return Err(PathRefused::PassFront { plan: q, loads: w.aside, reserved: kept });
            }
        }
        q += 1;
    }
    proof {
        reveal(passes_aside);
    }
    Ok(())
}

/// No buffer is a copy of two tables. `tables_apart` says this, and more, of the copies that the
/// update plans write.
proof fn lemma_rows_apart<U>(
    raw: DeploymentData,
    load: int,
    plans: Seq<PlanOpened<U>>,
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
    pools: Seq<int>,
)
    requires
        tables_opened(raw, load, plans, update, shapes, pools),
    ensures
        rows_apart(rows_list(update, shapes)),
{
    let ts = rows_list(update, shapes);
    lemma_rows_list(update, shapes);
    assert(update@.len() == shapes.len() && tables_apart(raw, update)) by {
        reveal(tables_opened);
    }
    assert forall|e: int, f: int, b: BufferIx|
        0 <= e < ts.len() && 0 <= f < ts.len() && #[trigger] is_table(ts[e], b)
            && #[trigger] is_table(ts[f], b) implies e == f by {
        if e != f {
            lemma_one_opened(raw, load, plans, update, shapes, pools, f);
            reveal(is_table);
            let c = choose|c: int| 0 <= c < ts[e].buffers.len() && #[trigger] ts[e].buffers[c] == b;
            let k = choose|k: int| 0 <= k < ts[f].buffers.len() && #[trigger] ts[f].buffers[k] == b;
            assert(copies_apart(raw, update@[e], update@[f])) by {
                reveal(tables_apart);
            }
            reveal(copies_apart);
            assert(update@[e][0].copies@[c].table == b && update@[f][0].copies@[k].table == b);
            assert(buffers_apart(
                raw.plans@[update@[f][0].plan as int].frame,
                update@[e][0].copies@[c].table,
                update@[f][0].copies@[k].table,
            ));
        }
    }
    reveal(rows_apart);
}

/// `pages_tabled` still holds after the units are moved, since the places are the same.
pub(super) proof fn lemma_tabled_moved<U>(
    raw: DeploymentData,
    o: (OpenedPlans<U>, OpenedPlans<U>),
    list: Seq<U>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
)
    requires
        o.1.spec_plans().len() == o.0.spec_plans().len(),
        forall|p: int|
            0 <= p < o.0.spec_plans().len() ==> units_listed(
                o.0.spec_plans()[p],
                #[trigger] o.1.spec_plans()[p],
                list,
            ),
        pages_tabled(raw, o.0.spec_plans(), pools, update, shapes),
    ensures
        pages_tabled(raw, o.1.spec_plans(), pools, update, shapes),
{
    reveal(pages_tabled);
    reveal(plans_tabled);
    reveal(passes_aside);
    let ts = rows_list(update, shapes);
    let t = pass_table(ts, pass_table_index(pools.1.0));
    assert forall|q: int| 0 <= q < o.1.spec_plans().len() implies steps_tabled(
        #[trigger] o.1.spec_plans()[q],
        ts,
    ) && pass_tabled(o.1.spec_plans()[q], t) by {
        assert(units_listed(o.0.spec_plans()[q], o.1.spec_plans()[q], list));
        reveal(units_listed);
        assert(steps_tabled(o.0.spec_plans()[q], ts) && pass_tabled(o.0.spec_plans()[q], t));
    }
    assert(passes_aside(o.1.spec_plans(), pools.1.0)) by {
        assert(passes_aside(o.0.spec_plans(), pools.1.0));
        assert forall|q: int|
            0 <= q < o.1.spec_plans().len() && (
            #[trigger] o.1.spec_plans()[q]).spec_plan_invocation_kind() is Proposes implies pages_aside(
        o.1.spec_plans()[q]) <= if pools.1.0.len() > 0 {
            pools.1.0[pass_store_from(pools.1.0, 0)].reserved_pages
        } else {
            0
        } by {
            assert(units_listed(o.0.spec_plans()[q], o.1.spec_plans()[q], list));
            reveal(units_listed);
            assert(pages_aside(o.0.spec_plans()[q]) == pages_aside(o.1.spec_plans()[q])
                && o.0.spec_plans()[q].spec_plan_invocation_kind() is Proposes);
        }
    }
}

} // verus!
