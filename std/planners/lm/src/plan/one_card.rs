//! **Where the plans of a model run** ([`target`]), for any model whose step takes one token: the
//! devices with their own numbers as a [`Placement`], the size classes from the catalog, and the
//! pool of what outlives a plan invocation, of which each device has a share. Nothing here names a
//! model.
use super::feed::pages_param;
use super::frame::{Pool, PoolRegion, PoolUnits};
use super::{BuildError, Target};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{PromptForm, Proposer, StoreWire, TokenModel};
use std::num::NonZeroU64;

/// The size classes that `catalog` lists for `devices` GPUs, in its order. Refused: no list for
/// that number of GPUs (the list for another number is never used instead), a list without a class
/// that takes one live row, and a list in which the classes with the same number of requests do not
/// have rising numbers of steps.
pub(crate) fn classes(
    catalog: &KernelCatalogWire,
    device_kind: &str,
    devices: usize,
) -> Result<Vec<BatchBucketWire>, BuildError> {
    let devices = devices as u64;
    let list = catalog
        .classes_on(devices)
        .ok_or_else(|| BuildError::NoClasses {
            device_kind: device_kind.to_string(),
            devices,
        })?;
    // Any class can run one request alone: the rows after its own are padding.
    if !list.iter().any(|c| c.requests >= 1 && c.tokens >= 1) {
        return Err(BuildError::NoOneTokenClass);
    }
    for (class, rows) in list.iter().enumerate() {
        if let Some(earlier) = list[..class]
            .iter()
            .find(|c| c.requests == rows.requests && c.tokens >= rows.tokens)
        {
            return Err(BuildError::ClassNotAbove {
                class,
                bucket: *rows,
                earlier: *earlier,
            });
        }
    }
    Ok(list.to_vec())
}

/// The number of plan invocations in flight for which units of states are counted. A session with
/// more in flight (`--max-in-flight`) needs more units, and its startup counts them.
const RECORDS: u64 = 1;

/// What a decode rule asks of the stores of states.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepsKept {
    /// The most steps of one request that the rule keeps in one plan invocation.
    pub width: NonZeroU64,
    /// The most states that a plan invocation writes beside those that it reads. `None`: one for
    /// each request of the largest plan invocation.
    pub fresh: Option<u64>,
}

impl StepsKept {
    /// One step of a request in a plan invocation, and the state after it.
    pub const ONE_STEP: StepsKept = StepsKept {
        width: NonZeroU64::MIN,
        fresh: None,
    };
}

/// The fewest units that store `s` needs, if a plan invocation has at most `rows` requests. A store
/// of states has unit 0, which belongs to nobody, one unit for each request held, and one for each
/// state that a plan invocation in flight writes beside the one that it read. That is enough only
/// if a request holds one state between two plan invocations: the unit that a row read is given
/// back when its plan invocation is collected, and so are all units that it wrote except the one
/// that counts.
fn least_units(s: &StoreWire, slots: u64, rows: u64, kept: StepsKept) -> Option<u64> {
    let fresh = if s.in_place {
        0
    } else {
        kept.fresh.unwrap_or(rows).checked_mul(RECORDS)?
    };
    1u64.checked_add(slots)?.checked_add(fresh)
}

/// Checks that every value which a later step of `m` reads lies in an existing region, in a store
/// that is read as the graph reads the value. Refused, each with the number of the node, region or
/// store: the variants of [`BuildError`] from `KeptOutsideLayers` to `DraftsInPlace`, and `Stated`.
/// `drafter`: a network beside the model may keep values of its own in a store of pages, in regions
/// of its own.
fn check_regions(m: &TokenModel, drafter: Option<&Proposer>) -> Result<(), BuildError> {
    for (store, s) in (0..).zip(&m.stores) {
        if s.cells == Some(0) || s.steps_read == Some(0) {
            return Err(BuildError::EmptyStore { store });
        }
        if s.in_place && s.cells != Some(1) {
            return Err(BuildError::DraftsInPlace { store });
        }
    }
    for (region, r) in (0..).zip(&m.regions) {
        if r.store >= m.stores.len() as u64 {
            return Err(BuildError::NoStore {
                region,
                store: r.store,
            });
        }
        if r.cell_bytes == 0 {
            return Err(BuildError::EmptyRegion { region });
        }
    }
    let region_of = |n: NodeIxWire| m.region_of.get(n.0 as usize).copied().flatten();
    for node in 0..m.region_of.len() as u64 {
        if let Some(region) = region_of(NodeIxWire(node)).filter(|r| *r >= m.regions.len() as u64) {
            return Err(BuildError::NoRegion { node, region });
        }
    }
    let recurrent_states = m.graph.carried();
    let mut keeps = vec![false; m.regions.len()];
    for (nodes, state) in [
        (m.graph.nodes_read_over_steps(), false),
        (recurrent_states.clone(), true),
    ] {
        for n in nodes {
            m.graph
                .block_ends_read(n)
                .map_err(BuildError::KeptInTwoWays)?;
            let region = region_of(n).ok_or(BuildError::KeptOutsideLayers(n.0))? as usize;
            let store = m.regions[region].store;
            let s = &m.stores[store as usize];
            if s.cells.is_some() != state || (state && s.steps_read != Some(1)) {
                return Err(BuildError::WrongStore { node: n.0, store });
            }
            keeps[region] = true;
        }
    }
    for region in drafter
        .iter()
        .flat_map(|p| &p.parts)
        .flat_map(|p| &p.region_by_node)
        .flatten()
    {
        let pages = m
            .regions
            .get(*region as usize)
            .is_some_and(|r| m.stores[r.store as usize].cells.is_none());
        if !pages || m.region_of.contains(&Some(*region)) {
            return Err(BuildError::Proposer(format!(
                "region {region} is no region of its own in a store of pages"
            )));
        }
        keeps[*region as usize] = true;
    }
    if let Some((region, _)) = (0..).zip(&keeps).find(|(_, k)| !**k) {
        return Err(BuildError::KeepsNothing(region));
    }
    // Every region now belongs either to the model or to the drafter.
    let own = |region: u64| {
        drafter.is_some_and(|p| {
            p.parts
                .iter()
                .any(|q| q.region_by_node.contains(&Some(region)))
        })
    };
    if let Some((region, r)) = (0..)
        .zip(&m.regions)
        .find(|(region, r)| r.has_stated_values == own(*region))
    {
        return Err(BuildError::Stated {
            region,
            stated: r.has_stated_values,
        });
    }
    for (node, reads) in (0..).map(NodeIxWire).zip(&m.graph.nodes) {
        // The step that makes a state also reads it from the state's region. A fed read finds the
        // last outputs, which lie in no region.
        let back = |reach: &Reach| reach.reads_many_steps() || *reach == Reach::Before;
        let there = reads
            .inputs
            .iter()
            .filter(|(s, reach)| back(reach) || recurrent_states.contains(s));
        // The first value read has to lie in the node's own region. Further pages that the node
        // reads, or a state, may lie in one more region, of another store. A node whose first value
        // is a state reads no pages.
        let store = |region: Option<u64>| region.map(|r| m.regions[r as usize].store);
        let paged = |region: Option<u64>| {
            store(region).is_some_and(|s| m.stores[s as usize].cells.is_none())
        };
        let (own, mut second) = (region_of(node), None);
        for (at, (source, reach)) in there.enumerate() {
            let region = region_of(*source);
            let further = || at > 0 && back(reach) && store(region) != store(own) && paged(own);
            if region != own && !(further() && *second.get_or_insert(region) == region) {
                return Err(BuildError::ReadsAnotherLayer {
                    node: node.0,
                    source: source.0,
                });
            }
        }
    }
    Ok(())
}

/// A network beside the model, whose regions are in the pool too.
#[derive(Clone, Copy)]
pub struct WithNetwork<'a> {
    /// The network.
    pub network: &'a Proposer,
    /// The regions that hold what each device keeps whole for the network.
    pub whole: &'a [u64],
}

/// The number of devices among which each region of `m` is divided: `cards`, or 1 where the
/// region's values are in `whole`, which each device keeps whole. Refused: a region with values of
/// both kinds, since a region has one size.
fn shared_by(m: &TokenModel, cards: u64, whole: &[NodeIxWire]) -> Result<Vec<u64>, BuildError> {
    let mut by: Vec<Option<u64>> = vec![None; m.regions.len()];
    for n in m
        .graph
        .nodes_read_over_steps()
        .into_iter()
        .chain(m.graph.carried())
    {
        let region = m
            .region_of
            .get(n.0 as usize)
            .copied()
            .flatten()
            .unwrap_or(u64::MAX);
        let of = if whole.contains(&n) { 1 } else { cards };
        let Some(by) = by.get_mut(region as usize) else {
            continue;
        };
        if by.is_some_and(|known| known != of) {
            return Err(BuildError::NoSplit(format!(
                "region {region}: each card keeps one of its values whole, and a share of another"
            )));
        }
        *by = Some(of);
    }
    Ok(by.into_iter().map(|by| by.unwrap_or(cards)).collect())
}

/// The pool of `m` on each device of `at`, for plans of `classes`: the model's regions with the
/// units of their stores. Each device has an equal share of a region's cells, or all of them where
/// the region's values are in `whole`. Refused: what [`check_regions`] refuses; no row or no slot;
/// page counts for more or fewer stores of pages than the model has; more pages or slots than plan
/// data can express; fewer states than the plan invocations need; a cell that has no equal shares;
/// and a region with more bytes than plan data can express.
fn pool(
    m: &TokenModel,
    at: &Placement,
    classes: &[BatchBucketWire],
    kept: StepsKept,
    beside: Option<WithNetwork<'_>>,
    whole: &[NodeIxWire],
) -> Result<Pool, BuildError> {
    if at.rows_per_page == 0 || at.slots == 0 {
        return Err(BuildError::EmptyPageOrNoSlots);
    }
    if at
        .pages
        .iter()
        .chain([&at.slots])
        .any(|n| i64::try_from(*n).is_err())
    {
        return Err(BuildError::TooMany {
            pages: at.pages.clone(),
            slots: at.slots,
        });
    }
    check_regions(m, beside.map(|b| b.network))?;
    let stores = m.stores.iter().filter(|s| s.cells.is_none()).count();
    if at.pages.len() != stores {
        return Err(BuildError::PageCounts {
            stores,
            given: at.pages.len(),
        });
    }
    let mut shared = shared_by(m, at.devices.len() as u64, whole)?;
    for region in beside.iter().flat_map(|b| b.whole) {
        shared
            .iter_mut()
            .skip(*region as usize)
            .take(1)
            .for_each(|of| *of = 1);
    }
    let most = classes
        .iter()
        .map(|c| c.requests.min(at.slots))
        .max()
        .unwrap_or(0);
    let mut regions = vec![];
    for ((region, r), cards) in (0..).zip(&m.regions).zip(shared) {
        let store = &m.stores[r.store as usize];
        if !r.cell_bytes.is_multiple_of(cards) {
            let what = if store.cells.is_some() {
                "state"
            } else {
                "page row"
            };
            return Err(BuildError::NoSplit(format!(
                "a {what} of {} bytes has no {cards} equal shares",
                r.cell_bytes
            )));
        }
        let least = least_units(store, at.slots, most, kept);
        if let (Some(_), Some(least), Some(given)) = (store.cells, least, at.recurrent_states) {
            if given < least {
                return Err(BuildError::FewStates {
                    store: r.store,
                    least,
                    given,
                });
            }
        }
        let cells = store.cells.unwrap_or(at.rows_per_page);
        let sized = || {
            let unit_bytes = cells.checked_mul(r.cell_bytes / cards)?;
            let (n, units) = match store.cells {
                Some(_) => least
                    .map(|n| at.recurrent_states.unwrap_or(n))
                    .map(|n| (n, PoolUnits::Fixed(n)))?,
                None => {
                    // The store's place among the stores of pages.
                    let of = m.stores[..r.store as usize]
                        .iter()
                        .filter(|s| s.cells.is_none())
                        .count();
                    (
                        *at.pages.get(of)?,
                        PoolUnits::Pages(pages_param(&m.graph, of as u64)),
                    )
                }
            };
            // The size of one unit is checked by itself too: the frame states a region of pages as
            // so many bytes a page, whatever the number of pages.
            i64::try_from(unit_bytes).ok()?;
            i64::try_from(unit_bytes.checked_mul(n)?).ok()?;
            Some(PoolRegion {
                store: r.store,
                cells_per_unit: cells,
                unit_bytes,
                units,
                steps_read: store.steps_read,
                stated: r.has_stated_values,
            })
        };
        regions.push(sized().ok_or(BuildError::TooLarge { region })?);
    }
    Ok(Pool { regions })
}

/// Where the plans of `m` run on the devices of `at`: the classes that `catalog` lists for that
/// number of devices, and the pool of what outlives a plan invocation. `whole`: the values that
/// each device keeps whole ([`Split::whole`](super::halves::Split::whole)). For a caller that puts
/// its layout together itself and then calls [`build`](super::build). Refused before anything else:
/// no device at all.
pub fn target(
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
    beside: Option<WithNetwork<'_>>,
    whole: &[NodeIxWire],
) -> Result<Target, BuildError> {
    if at.devices.is_empty() {
        return Err(BuildError::OtherCards {
            given: 0,
            serves: vec![],
        });
    }
    let classes = classes(catalog, &at.device_kind, at.devices.len())?;
    Ok(Target {
        device_kind: at.device_kind.clone(),
        backend: at.backend.clone(),
        ranks: at.devices.clone(),
        pool: pool(m, at, &classes, kept, beside, whole)?,
        pages: at.pages.iter().map(|n| (*n as i64, *n as i64)).collect(),
        slots: at.slots,
        width: kept.width,
        // A prompt that goes in one token a plan invocation gives no output before its last token.
        silent_steps: m.prompt == PromptForm::OneToken,
        copy_digest: at.copy_digest.clone(),
        host_copy_digest: at.host_copy_digest.clone(),
        host_read_digest: at.host_read_digest.clone(),
        host_slice_digest: at.host_slice_digest.clone(),
        classes,
    })
}

#[cfg(test)]
pub(super) mod tests;
