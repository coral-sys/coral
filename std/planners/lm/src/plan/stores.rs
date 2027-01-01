//! The stores of pages of a deployment: the parameters that count their pages, and, read off its
//! serving plans, the table that finds the pages of each store and the number of its pages.
use super::frame::{Home, PoolRegion, PoolUnits, Table};
use super::load::by_buffer;
use super::named::page_named;
use super::{has_picks, visit, BuildError, PlanOut, PlanRole, Target, Walk, WalkStep, OF_A_TOKEN};
use crate::walk::Item;
use coral_plan_schema::data::{AssertWire, CellWire, ContractWire, LinearWire, PlanWire};
use coral_plan_schema::graph::{ModelGraph, Node, Reach};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::{BufferRoleWire, NeedWire, BatchBucketWire, StateShapeWire, SECOND};
use coral_plan_schema::planned::PagedStore;
use std::collections::{BTreeMap, BTreeSet};

impl Target {
    /// The range for the pages of the first store of pages, and the ranges for the further stores,
    /// whose parameters come last.
    pub(super) fn pages(&self) -> ((i64, i64), &[(i64, i64)]) {
        self.pages
            .split_first()
            .map_or(((0, 0), &[]), |(first, rest)| (*first, rest))
    }

    /// What a kernel is told of `region`, if the pool has it.
    pub(super) fn shape(&self, region: u64) -> Option<StateShapeWire> {
        let r = self.pool.regions.get(region as usize)?;
        Some(StateShapeWire {
            unit_stride_bytes: r.unit_bytes,
            cells_per_unit: r.cells_per_unit,
            layer: self.pool.place(region as usize),
            max_requests: self.slots,
            store: r.store,
            units: match r.units {
                PoolUnits::Pages(_) => None,
                PoolUnits::Fixed(units) => Some(units),
            },
            steps_read: r.steps_read,
        })
    }

    /// The range of the parameter S, the number of requests in a plan invocation, for the class
    /// `rows` with at most `most` requests. It starts at 1, or at `most` where S has no name.
    /// The facts about pages name it, and so does the one about the state before a piece of several
    /// rows. Without a page and with one row a request, N counts the requests, so S gets one value
    /// and nobody reads it. Verified startup refuses a
    /// parameter that has several values and no name, and a kernel that runs over S without a fact
    /// that names it.
    pub(super) fn requests(&self, bucket: BatchBucketWire, most: u64) -> (i64, i64) {
        let fewest = if self.pages.is_empty() && bucket.requests == bucket.tokens {
            most
        } else {
            1
        };
        (fewest as i64, most as i64)
    }

    /// The range of the parameter that counts the outputs of a plan invocation, in a plan of
    /// `graph` for a class with at most `most`. It starts at 0, since a step may give no output, or
    /// at `most` where the parameter has no name. Its name comes from the units that run over the
    /// outputs, in whichever plan has one: the units of the nodes that only emitting steps compute,
    /// in a class with a pick table. Without such a unit nobody reads it, and verified startup
    /// refuses a parameter that has several values and no name.
    pub(super) fn outputs_counted(&self, graph: &ModelGraph, most: u64) -> (i64, i64) {
        let named = !graph.emitting.is_empty() && self.classes.iter().any(|c| has_picks(self, *c));
        (if named { 0 } else { most as i64 }, most as i64)
    }

    /// The ranges of the `n` parameters of a plan that runs no step: the pages and the slots as in
    /// every plan, and 0 for all others.
    pub(super) fn sizes_alone(&self, n: usize) -> Vec<(i64, i64)> {
        let (first, further) = self.pages();
        let mut params = vec![
            first,
            (0, 0),
            (0, 0),
            (0, 0),
            (self.slots as i64, self.slots as i64),
        ];
        params.resize(n.saturating_sub(further.len()), (0, 0));
        params.extend(further);
        params
    }
}

impl Walk<'_> {
    /// The regions in stores of pages that `steps` touch, each with its store, in the steps' order.
    /// A step that computes touches the regions of the kept values that it reads, in the order of
    /// its inputs. A step that stores a value touches that value's region.
    fn touched<'s>(&'s self, steps: &'s [WalkStep]) -> impl Iterator<Item = (u64, u64)> + 's {
        let nodes = steps.iter().flat_map(move |s| match s.item {
            Item::Compute(n) => {
                let inputs = &self.graph.nodes[n.0 as usize].inputs;
                inputs
                    .iter()
                    .filter(|(_, reach)| reach.reads_many_steps())
                    .map(|(source, _)| *source)
                    .collect()
            }
            Item::Store(n) => vec![n],
            Item::Gather(_) => vec![],
        });
        let of = move |region: u64| Some((region, self.t.pool.regions.get(region as usize)?));
        let paged = |(region, r): (u64, &PoolRegion)| {
            matches!(r.units, PoolUnits::Pages(_)).then_some((region, r.store))
        };
        nodes
            .filter_map(move |n| (self.layer_of)(n))
            .filter_map(of)
            .filter_map(paged)
    }

    /// The region of the first of `steps` that has one. A kernel may begin with steps that have
    /// none, for example one that looks up an angle before it rotates and stores a row.
    fn first_region(&self, steps: &[WalkStep]) -> Option<u64> {
        steps.iter().find_map(|s| (self.layer_of)(s.item.node()))
    }

    /// The store whose tables a kernel of `steps` names without a suffix: that of the first step
    /// that has one, or store 0 where none has.
    pub(super) fn named_store(&self, steps: &[WalkStep]) -> u64 {
        self.first_region(steps)
            .and_then(|r| self.t.pool.regions.get(r as usize))
            .map_or(0, |r| r.store)
    }

    /// The same if it is a store of pages. `None`: it holds states, and its kernel is told of no
    /// pages.
    fn first_store(&self, steps: &[WalkStep]) -> Option<u64> {
        match self
            .first_region(steps)
            .and_then(|region| self.t.pool.regions.get(region as usize))
        {
            None => Some(0),
            Some(r) => matches!(r.units, PoolUnits::Pages(_)).then_some(r.store),
        }
    }

    /// The regions of states that `steps` read, each with its store, in the steps' order.
    fn states_read<'s>(&'s self, steps: &'s [WalkStep]) -> impl Iterator<Item = (u64, u64)> + 's {
        let nodes = steps.iter().filter_map(|s| match s.item {
            Item::Compute(n) => Some(&self.graph.nodes[n.0 as usize].inputs),
            Item::Store(_) | Item::Gather(_) => None,
        });
        let read = nodes.flatten().filter(|(_, r)| *r == Reach::Before);
        let region = read.filter_map(move |(source, _)| (self.layer_of)(*source));
        region.filter_map(move |at| {
            let r = self.t.pool.regions.get(at as usize)?;
            matches!(r.units, PoolUnits::Fixed(_)).then_some((at, r.store))
        })
    }

    /// The first region that `steps` touch in another store than their first, which is one of
    /// pages: another store of pages, or the states that they read beside the pages.
    fn second_region(&self, steps: &[WalkStep]) -> Option<u64> {
        let first = self.first_store(steps)?;
        self.touched(steps)
            .chain(self.states_read(steps))
            .find(|(_, store)| *store != first)
            .map(|(region, _)| region)
    }

    /// The stores that a kernel of `steps` touches whose first store has pages, that one in front,
    /// each once. Empty for a kernel of states.
    fn stores_touched(&self, steps: &[WalkStep]) -> Vec<u64> {
        let Some(first) = self.first_store(steps) else {
            return vec![];
        };
        let mut all = vec![first];
        for (_, store) in self.touched(steps).chain(self.states_read(steps)) {
            if !all.contains(&store) {
                all.push(store);
            }
        }
        all
    }

    /// The stores of pages for which one pair of tables gives the rows and the lengths of the
    /// requests ([`BY_REQUEST`]): all of them in a model that reads what is kept once a block, and
    /// none in any other. Such a read needs no pair of its own. So in a store that has only these
    /// reads, nothing else would tie a row of the step to its position in the request.
    pub(super) fn by_one_pair(&self) -> Vec<u64> {
        let of_blocks = |n: &Node| {
            n.inputs
                .iter()
                .any(|(_, reach)| matches!(reach, Reach::Ends(_)))
        };
        if !self.graph.nodes.iter().any(of_blocks) {
            return vec![];
        }
        let paged = self
            .t
            .pool
            .regions
            .iter()
            .filter(|r| matches!(r.units, PoolUnits::Pages(_)));
        paged.map(|r| r.store).collect()
    }

    /// `need` for the steps `window`, with what the kernel is told of their stores: the layout of
    /// the first and of the second, and the parameters that count their pages. **These are the
    /// stores of the steps that the kernel takes alone**, at most as many as the largest matching
    /// entry covers. The need also lists the steps after those, which have stores of their own.
    pub(super) fn with_stores<'n>(
        &self,
        mut need: NeedWire<'n>,
        window: &[WalkStep],
    ) -> NeedWire<'n> {
        let fits = self
            .catalog
            .entries
            .iter()
            .filter(|e| e.covers.matches(&need));
        let steps = &window[..fits.map(|e| e.covers.ops.len()).max().unwrap_or(0)];
        let regions = [self.first_region(steps), self.second_region(steps)];
        [need.state_layout, need.second_state_layout] =
            regions.map(|region| region.and_then(|r| self.t.shape(r)));
        let [first, second] =
            regions.map(
                |region| match self.t.pool.regions.get(region? as usize)?.units {
                    PoolUnits::Pages(p) => Some(p),
                    PoolUnits::Fixed(_) => None,
                },
            );
        for (_, p) in need.params.iter_mut().filter(|(role, _)| role == "pages") {
            *p = first.unwrap_or(*p);
        }
        need.params
            .extend(second.map(|p| (format!("pages{SECOND}"), p)));
        need
    }

    /// The second store that the steps `covered` by the kernel `entry` touch. Refused: more than
    /// two stores, and a contract that counts the pages of a store which the steps do not touch.
    pub(super) fn second_touched(
        &self,
        entry: &str,
        covered: &[WalkStep],
        need: &NeedWire,
        contract: &ContractWire,
    ) -> Result<Option<u64>, BuildError> {
        let touched = self.stores_touched(covered);
        if touched.len() > 2 {
            return Err(BuildError::ManyStores {
                entry: entry.into(),
                stores: touched,
            });
        }
        match others_pages(need, contract, self.t) {
            Some(param) => Err(BuildError::OtherPages {
                entry: entry.into(),
                param: param.0,
            }),
            None => Ok(touched.get(1).copied()),
        }
    }
}

/// The tables that say where each request's rows start in a step and how long the request is with
/// them. Every store of pages counts the same positions, so a plan may have one of each for all of
/// them ([`Walk::by_one_pair`]). A value that the kernels of two stores write and read in one step
/// then has one name by these tables. A store of states has its own.
const BY_REQUEST: [&str; 2] = ["starts", "lens"];

/// The tables that count closed blocks of so many positions, the number behind the word:
/// `closed_4`, those at a row's position, and `before_4`, those before the step. A block of a text
/// is the same block whatever store a kernel finds it in, so a plan has one table of each size.
const OF_BLOCKS: [&str; 2] = ["closed_", "before_"];

/// Whether the table `name` counts closed blocks of a size that its name says ([`OF_BLOCKS`]).
fn counts_blocks(name: &str) -> bool {
    let of = OF_BLOCKS.iter().find_map(|word| name.strip_prefix(word));
    of.is_some_and(|size| size.parse::<u64>().is_ok())
}

/// The name in the frame of the table `role` of the kernel `entry`, and the store that the table is
/// of: the kernel's first, `store`, or its second. Two stores do not share tables, except those
/// that describe a row alone ([`OF_A_TOKEN`]), those that count closed blocks ([`OF_BLOCKS`]) and
/// [`BY_REQUEST`], of which the stores in `pages` have one each. A table of the second store has
/// the name that a kernel of that store alone gives it.
pub(super) fn table_of(
    role: &BufferRoleWire,
    entry: &str,
    store: u64,
    second: Option<u64>,
    pages: &[u64],
) -> Result<(String, u64), BuildError> {
    if role.scratch {
        return Ok((role.role.clone(), store));
    }
    let (name, store) = match role.role.strip_suffix(SECOND) {
        Some(name) => {
            let none = || BuildError::NoSecondStore {
                entry: entry.into(),
                role: role.role.clone(),
            };
            (name, second.ok_or_else(none)?)
        }
        None => (role.role.as_str(), store),
    };
    let one = store == 0
        || OF_A_TOKEN.contains(&name)
        || counts_blocks(name)
        || (BY_REQUEST.contains(&name) && pages.contains(&store));
    Ok((
        if one {
            name.to_string()
        } else {
            format!("{name}.{store}")
        },
        store,
    ))
}

/// A table's name as [`table_of`] gives it, without the store behind it, and that store. `None`:
/// the name says none, so the table is of store 0 or of all.
pub(super) fn split_store(name: &str) -> (&str, Option<u64>) {
    let numbered = |(name, store): (&str, &str)| Some((name.len(), store.parse().ok()?));
    match name.rsplit_once('.').and_then(numbered) {
        Some((end, store)) => (&name[..end], Some(store)),
        None => (name, None),
    }
}

/// The stores of pages of the serving plans `plans`, whose homes `out` has, in the order in which
/// their entry facts first name the stores. Every plan must give the same list. `tables` are the
/// buffers that outlive a plan invocation: a table that is written for each plan invocation is no
/// block table. Refused: two stores with one table, a store with two tables, a store without one
/// beside another store of pages, and plans whose lists differ. If the only store of pages has no
/// table, its kernels find a page in another way, and the list is empty.
pub(super) fn paged_stores(
    plans: &[PlanWire],
    out: &[PlanOut],
    t: &Target,
    tables: &[Table],
) -> Result<Vec<PagedStore>, BuildError> {
    let mut all: Option<Vec<PagedStore>> = None;
    for (at, (plan, o)) in plans.iter().zip(out).enumerate() {
        let mine = of_plan(plan, o, t, tables)?;
        if *all.get_or_insert_with(|| mine.clone()) != mine {
            return Err(BuildError::StoreLists { plan: at });
        }
    }
    Ok(all.unwrap_or_default())
}

/// [`paged_stores`] for one plan.
fn of_plan(
    plan: &PlanWire,
    o: &PlanOut,
    t: &Target,
    tables: &[Table],
) -> Result<Vec<PagedStore>, BuildError> {
    let homes = by_buffer(&o.homes);
    let bytes = page_bytes(o, t);
    let mut all: Vec<PagedStore> = vec![];
    let views = plan.entry.iter().filter_map(|a| {
        if let AssertWire::Stores { view, .. } = a {
            Some(view)
        } else {
            None
        }
    });
    for cell in views.flat_map(|v| &v.cells) {
        let Some((_, Home::Pool(region))) = homes.get(&cell.buffer.0) else {
            continue;
        };
        let Some(r) = t.pool.regions.get(*region as usize) else {
            continue;
        };
        let PoolUnits::Pages(count) = r.units else {
            continue;
        };
        let units = plan
            .frame
            .params
            .get(count.0 as usize)
            .map_or(0, |(_, most)| most.unsigned_abs());
        for (_, word) in &cell.offset.words {
            let Some((_, home @ Home::Shared(table))) = homes.get(&word.buffer.0) else {
                continue;
            };
            if !tables
                .iter()
                .any(|(_, named, _)| named.first().is_some_and(|(first, _)| first == *home))
            {
                continue;
            }
            let mut of_store = t.pool.regions.iter().filter(|x| x.store == r.store);
            let pass_rows = of_store.any(|x| !x.stated);
            let found = PagedStore {
                store: r.store,
                table: table.clone(),
                table_bytes: bytes_of(plan, word.buffer),
                units,
                reserved_pages: 0,
                // What all ranks of a device keep once lies in a part for each of them.
                parts: if t.pool.once { t.most_on_a_device() } else { 1 },
                cells: r.cells_per_unit,
                unit_bytes: bytes.get(&r.store).copied().unwrap_or(0),
                back: r.steps_read,
                pass_rows,
            };
            match all
                .iter()
                .find(|s| s.store == found.store || s.table == found.table)
            {
                None => all.push(found),
                Some(s) if *s == found => {}
                Some(_) => {
                    return Err(BuildError::StoreTables {
                        store: r.store,
                        table: found.table,
                    })
                }
            }
        }
    }
    let paged = t
        .pool
        .regions
        .iter()
        .filter(|r| matches!(r.units, PoolUnits::Pages(_)));
    match paged
        .map(|r| r.store)
        .find(|store| !all.iter().any(|s| s.store == *store))
    {
        Some(store) if t.pages.len() > 1 => Err(BuildError::StoreWithoutTable { store }),
        _ => Ok(all),
    }
}

/// The bytes of a page of each store on a device: each rank there has its share, in regions of its
/// own. A region that the plan has on some ranks alone counts on those, and one that it does not
/// touch on every rank, or on the first where all ranks keep it once.
fn page_bytes(o: &PlanOut, t: &Target) -> BTreeMap<u64, u64> {
    let of_pool = |(rank, home, _): &(u64, Home, BufferIxWire)| match home {
        Home::Pool(region) => Some((*region, *rank)),
        _ => None,
    };
    let has: BTreeSet<(u64, u64)> = o.homes.iter().filter_map(of_pool).collect();
    let mut most: BTreeMap<u64, u64> = BTreeMap::new();
    for device in t.ranks.iter().collect::<BTreeSet<_>>() {
        let mut here: BTreeMap<u64, u64> = BTreeMap::new();
        for (region, of) in (0..).zip(&t.pool.regions) {
            let untouched = has.range((region, 0)..=(region, u64::MAX)).next().is_none();
            let ranks = (0..).zip(&t.ranks).filter(|(_, d)| *d == device);
            let count = ranks
                .filter(|(rank, _)| match untouched {
                    true => !t.pool.once || *rank == 0,
                    false => has.contains(&(region, *rank)),
                })
                .count();
            *here.entry(of.store).or_default() += of.unit_bytes * count as u64;
        }
        for (store, bytes) in here {
            let known = most.entry(store).or_default();
            *known = bytes.max(*known);
        }
    }
    most
}

/// Reserves page 0 of a store if a kernel loads the store's pages at a place that no word of memory
/// names, neither in the offset nor through the view's guards (`page_named`). Its list says nothing
/// of such a page, so no request may have it. Plans that copy pages or states are left out. Whether
/// reserving that one page is enough is checked by verified startup.
pub(super) fn set_aside(
    stores: &mut [PagedStore],
    plans: &[PlanWire],
    out: &[PlanOut],
    contracts: &[ContractWire],
    t: &Target,
) {
    for (plan, o) in plans.iter().zip(out) {
        if matches!(
            o.role,
            PlanRole::MovesPages { .. } | PlanRole::MovesState { .. }
        ) {
            continue;
        }
        let homes = by_buffer(&o.homes);
        let events = plan
            .units
            .iter()
            .filter_map(|u| contracts.get(u.contract.0 as usize))
            .flat_map(|c| &c.events);
        let cells = events
            .flat_map(|e| &e.reads)
            .flat_map(|v| v.cells.iter().map(move |c| (v, c)));
        for (view, cell) in cells.filter(|(_, c)| c.offset.words.iter().all(|w| w.0 == 0)) {
            let Some((_, Home::Pool(region))) = homes.get(&cell.buffer.0) else {
                continue;
            };
            let Some(r) = t.pool.regions.get(*region as usize) else {
                continue;
            };
            if matches!(r.units, PoolUnits::Pages(_))
                && !page_named(&plan.frame.params, view, cell, r.unit_bytes)
            {
                stores
                    .iter_mut()
                    .filter(|s| s.store == r.store)
                    .for_each(|s| s.reserved_pages = 1);
            }
        }
    }
}

/// The store of each cache of `plans`, as its index in `stores`. A cache is the rows that one cell
/// of an entry fact names through a store's table. The caches are in the order in which the plan
/// verifier lists them: plan after plan, fact after fact, each once.
pub(super) fn store_of_caches(
    plans: &[PlanWire],
    out: &[PlanOut],
    stores: &[PagedStore],
) -> Vec<u64> {
    let mut seen: Vec<(&CellWire, Option<&LinearWire>)> = vec![];
    let mut of = vec![];
    for (plan, o) in plans.iter().zip(out) {
        let homes = by_buffer(&o.homes);
        for a in &plan.entry {
            let AssertWire::Stores { view, .. } = a else {
                continue;
            };
            let [cell] = &view.cells[..] else { continue };
            let mut tables =
                cell.offset
                    .words
                    .iter()
                    .filter_map(|(_, w)| match homes.get(&w.buffer.0) {
                        Some((_, Home::Shared(name))) => {
                            stores.iter().zip(0..).find(|(s, _)| s.table == *name)
                        }
                        _ => None,
                    });
            let Some((_, at)) = tables.next() else {
                continue;
            };
            // The last bound of the view is the number of rows of a page.
            let cache = (cell, view.bounds.last());
            if !seen.contains(&cache) {
                seen.push(cache);
                of.push(at);
            }
        }
    }
    of
}

/// The size in bytes of buffer `b` of `plan`, each of whose tiles has a constant size.
fn bytes_of(plan: &PlanWire, b: BufferIxWire) -> u64 {
    let Some(b) = plan.frame.buffers.get(b.0 as usize) else {
        return 0;
    };
    let tiles = plan
        .frame
        .allocs
        .get(b.alloc as usize)
        .map_or(&[][..], |a| &a.tiles);
    tiles
        .iter()
        .skip(b.first as usize)
        .take(b.count as usize)
        .map(|t| t.constant.unsigned_abs())
        .sum()
}

/// The parameter by which `contract`, made for `need`, counts the pages of a store that none of its
/// nodes touches. Such a kernel would leave out pages that the session gives to requests, or read
/// past its own store.
fn others_pages(need: &NeedWire, contract: &ContractWire, t: &Target) -> Option<ParamIxWire> {
    let own = [need.param("pages"), need.param(&format!("pages{SECOND}"))];
    // Each count once, in the order of the regions: the regions of many layers have one.
    let mut others: Vec<ParamIxWire> = vec![];
    for r in &t.pool.regions {
        if let PoolUnits::Pages(p) = r.units {
            if !own.contains(&Some(p)) && !others.contains(&p) {
                others.push(p);
            }
        }
    }
    others
        .into_iter()
        .find(|p| visit::contract_names(contract, &|named| named == p.0))
}
