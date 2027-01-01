//! An early check of the plans' device memory, and that each lasting buffer has the same place in
//! every plan. Nothing rests on it: the plan verifier and the session's own start refuse plans that
//! lay out or place such a buffer differently, and a GPU refuses memory that it does not have. Also
//! what the load plan takes of host memory ([`load_takes`]).
use crate::uses::{restored_bytes, value};
use coral_plan_schema::data::{DeploymentWire, LinearWire, PlanWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::model::{CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::planned::{
    fact_buffers, BufferContent, PlanPurpose, PlanUse, PlanUses, PlannedBuffer,
};
use std::collections::{BTreeMap, BTreeSet};

/// The plans' device memory on one device, with lines for the server to print.
#[derive(Debug)]
pub struct PlannedMemory {
    /// The bytes of all pieces together.
    pub bytes: u64,
    /// The lines: the total, the largest pieces, what is kept for draft plans if there are any, and
    /// the persistent buffers.
    pub report: Vec<String>,
}

/// Whether a buffer holds pages or states, which every plan invocation leaves to the next.
fn of_pool(b: &PlannedBuffer) -> bool {
    matches!(b.holds, BufferContent::Pages(_) | BufferContent::States(_))
}

/// Whether a plan runs after another, and so states no value.
fn after_another(u: &PlanUse) -> bool {
    matches!(u.purpose, PlanPurpose::RunsAfter(_))
}

/// The names of the buffers whose bytes a later batch reads. A buffer of
/// each is named by an entry fact of some plan, or a plan that runs after another reads there what
/// that one left. The engine tells lasting memory from a batch's own by the same facts
/// (`place_allocation_ranges` of coral-runtime-execution).
fn found_later<'a>(d: &DeploymentWire, uses: &'a PlanUses) -> BTreeSet<&'a str> {
    let of = |(p, u): (&PlanWire, &'a PlanUse)| {
        let named: BTreeSet<u64> = if after_another(u) {
            BTreeSet::new()
        } else {
            p.entry.iter().flat_map(fact_buffers).map(|b| b.0).collect()
        };
        let later = move |b: &&PlannedBuffer| b.read_later || named.contains(&b.buffer.0);
        u.buffers.iter().filter(later).map(|b| b.name.as_str())
    };
    d.plans.iter().zip(&uses.plans).flat_map(of).collect()
}

/// What a start takes of host memory beside the checkpoint's files. The scales and most of the
/// pinned memory go when the load is over, except the few slots that a step may use too. The host
/// cache (`kept`) stays as long as the server runs, and `opening` is over before the load begins.
///
/// The pinned bytes here are the slots' own. The driver layer pins whole blocks and cuts the slots
/// from them, so it pins somewhat more.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LoadTakes {
    /// The bytes of the scales that startup makes from those in the files. All other bytes of the
    /// weights are read where the files have them.
    pub made: u64,
    /// The bytes of the upload slots that stay pinned until the load is over: those that a later
    /// step may use too, and the short ones.
    pub staged: u64,
    /// The bytes of the longest of the other upload slots. Such a slot has memory only from when it
    /// is filled until its one copy ends, so only one of them exists at a time.
    pub largest_transient_slot_bytes: u64,
    /// The bytes of the pinned rings that those slots are copied through, one for each GPU.
    pub rings: u64,
    /// The bytes of the host cache, pinned at startup. 0: the start asks for none.
    pub kept: u64,
    /// The bytes that opening the card's collective library takes for a moment, with only the files
    /// beside it ([`MultiGpu::opening_bytes`](crate::MultiGpu::opening_bytes)). 0 on one GPU, which
    /// opens none.
    pub opening: u64,
    /// Where the card's driver takes each weight as a copy of its own: the bytes of [`load_held`],
    /// which stand in place of `staged`, `largest_transient_slot_bytes` and `rings`. `None`: the
    /// slots are pinned memory, and those three count.
    pub held: Option<u64>,
}

/// **What a card's driver holds of a load in the host's memory**, where it takes each weight as a
/// copy of its own and gives that back once the card has it
/// ([`Card::load_holds`](crate::Card::load_holds)).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LoadHolds {
    /// The most bytes that the driver holds of longer copies on their way, each of them twice until
    /// the card has it. Before one that would pass this the load waits, until nothing else is on
    /// its way if it passes it alone.
    pub on_the_way: u64,
    /// A copy with fewer bytes stays for as long as the server runs.
    pub keeps_below: u64,
    /// The bytes that the server itself has beside the checkpoint's files and those copies.
    pub server: u64,
}

impl LoadHolds {
    /// The most bytes that the host has at once of the longer copies `long`: those on their way,
    /// and those whose pieces come meanwhile. No copy is there more than twice.
    fn most_on_the_way(&self, long: LongCopies) -> u64 {
        let going = self.on_the_way.max(long.longest.saturating_mul(2));
        let all = long.all.saturating_mul(2);
        all.min(going.saturating_add(long.open))
    }
}

/// The copies of a load that do not stay with the driver, in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct LongCopies {
    all: u64,
    longest: u64,
    /// The most that are begun and not whole at the same time, each counted whole. A plan that
    /// brings one after another has the longest here; one that goes layer by layer through arrays
    /// of all layers has them all.
    open: u64,
}

impl LongCopies {
    /// Of copies, each its bytes and the units that bring its first and its last piece.
    fn of(copies: &[(u64, [usize; 2])]) -> LongCopies {
        let mut ends: Vec<(usize, bool, u64)> = vec![];
        for (bytes, [first, last]) in copies {
            ends.extend([(*first, false, *bytes), (*last, true, *bytes)]);
        }
        // Of one unit, what begins there comes before what ends.
        ends.sort_unstable();
        let mut long = LongCopies::default();
        let mut open = 0u64;
        for (_, over, bytes) in ends {
            if over {
                open -= bytes;
                continue;
            }
            open += bytes;
            long.all += bytes;
            long.longest = long.longest.max(bytes);
            long.open = long.open.max(open);
        }
        long
    }
}

/// The bytes of the ring that a GPU's one-copy slots go through
/// (`coral_backend_gpu::device::RING_BYTES`).
pub const RING_BYTES: u64 = 256 << 20;
/// Slots of up to this many bytes are counted as pinned until the load is over. Among them are all
/// that are as long as a run of a block table's rows, which the session keeps.
const SHORT: u64 = 4 << 20;

impl LoadTakes {
    /// The bytes that are pinned during the load, with the host cache, which stays pinned after it.
    pub(crate) fn pinned(&self) -> Option<u64> {
        self.staged.checked_add(self.rings)?.checked_add(self.kept)
    }

    /// The bytes that a load of `files` has at once where the card's driver says what it holds:
    /// the files, the scales, what the driver and the server hold, and the host cache. `None`: the
    /// driver says nothing. Refused: a sum over 64 bits.
    pub fn at_once(&self, files: &[u64]) -> Result<Option<u64>, String> {
        let Some(held) = self.held else {
            return Ok(None);
        };
        [self.made, held, self.kept]
            .iter()
            .chain(files)
            .try_fold(0u64, |sum, n| sum.checked_add(*n))
            .map(Some)
            .ok_or_else(|| "the load takes over 2^64 bytes of host memory".to_string())
    }
}

/// **What the load plan of `d` takes of host memory**, at frame parameters `sizing`, for the
/// model's `weights` and the GPUs in the device rows `gpus`. It counts every allocation of the
/// plan's frame that is on no GPU; of a weight's own buffer only the scales behind its
/// codes count, since the files have the rest.
/// `host_cache_sizes` adds the host cache: the pages of each store, in the order of
/// [`PlanUses::stores`], and the number of states. `opening` is left 0 for the caller to set.
/// Refused: plans without a load plan, and a host cache whose bytes do not fit in 64 bits.
pub fn load_takes(
    d: &DeploymentWire,
    uses: &PlanUses,
    sizing: &[i64],
    gpus: &[u64],
    weights: &[WeightSourceWire],
    host_cache_sizes: (&[u64], u64),
) -> Result<LoadTakes, String> {
    let load = uses.load_plan as usize;
    let (plan, of_load) = d
        .plans
        .get(load)
        .zip(uses.plans.get(load))
        .ok_or("the plans have no load plan")?;
    let frame = &plan.frame;
    let bytes = |tiles: &[LinearWire]| tiles.iter().map(|t| value(t, sizing) as u64).sum::<u64>();
    let host: u64 = frame
        .allocs
        .iter()
        .filter(|a| !gpus.contains(&a.device))
        .map(|a| bytes(&a.tiles))
        .sum();
    // How many codes the files have of each weight whose scales startup makes: a byte each at
    // least.
    let codes: BTreeMap<u64, u64> = weights
        .iter()
        .filter(|w| w.scales.is_some())
        .map(|w| {
            let numbers = |t: &CheckpointTensorWire| t.shape.iter().product::<u64>();
            (w.node.0, w.tensors.iter().map(numbers).sum())
        })
        .collect();
    // The lengths of the other plans' buffers on the host. A step may use a slot of the load that
    // has one of these lengths.
    let others = d.plans.iter().enumerate().filter(|(p, _)| *p != load);
    let others: BTreeSet<u64> = others
        .flat_map(|(_, p)| {
            p.frame
                .buffers
                .iter()
                .map(move |b| (b, &p.frame.allocs[b.alloc as usize]))
        })
        .filter(|(_, a)| !gpus.contains(&a.device))
        .map(|(b, a)| bytes(&a.tiles[b.first as usize..(b.first + b.count) as usize]))
        .collect();
    let (mut whole, mut made, mut passes, mut largest_transient_slot_bytes, mut rings) =
        (0, 0, 0, 0, 0);
    for b in &of_load.buffers {
        let buffer = &frame.buffers[b.buffer.0 as usize];
        let tiles = &frame.allocs[buffer.alloc as usize].tiles;
        let n = bytes(&tiles[buffer.first as usize..(buffer.first + buffer.count) as usize]);
        match b.holds {
            BufferContent::WholeWeight(node) => {
                whole += n;
                made += codes.get(&node).map_or(0, |codes| n.saturating_sub(*codes));
            }
            BufferContent::UploadSlot if !others.contains(&n) => {
                // The session sends a short one through the ring too, unless it is as long as a run
                // of a block table's rows, which is not known here.
                rings = RING_BYTES * gpus.len() as u64;
                if n > SHORT {
                    passes += n;
                    largest_transient_slot_bytes = largest_transient_slot_bytes.max(n);
                }
            }
            _ => {}
        }
    }
    let kept = host_cache_bytes(d, uses, host_cache_sizes)
        .ok_or("the places of the host cache take over 2^64 bytes of host memory")?;
    // No plan names the collective library. The caller, who knows the card, sets this.
    Ok(LoadTakes {
        made,
        staged: host - whole - passes,
        largest_transient_slot_bytes,
        rings,
        kept,
        opening: 0,
        // The caller knows the card, and sets this too.
        held: None,
    })
}

/// **What the load plan of `d` takes of host memory where the card's driver holds it as `holds`
/// says**, beside the checkpoint's files and the scales. An allocation of weights goes to the card
/// whole, as one array, though its bytes may come in several upload slots. So this counts every
/// slot shorter than `keeps_below`, which may stay; of the allocations that are not shorter those
/// on their way ([`LoadHolds::on_the_way`]) and those that are begun and not whole, in the order in
/// which the load plan brings them; whatever else of the plan's frame is on the host; and the
/// server itself. The arguments are those of [`load_takes`]. Refused: plans without a load plan, a
/// long allocation of weights of which it does not bring every byte, and a sum over 64 bits.
pub fn load_held(
    d: &DeploymentWire,
    uses: &PlanUses,
    sizing: &[i64],
    gpus: &[u64],
    holds: LoadHolds,
) -> Result<u64, String> {
    let load = uses.load_plan as usize;
    let (plan, of_load) = d
        .plans
        .get(load)
        .zip(uses.plans.get(load))
        .ok_or("the plans have no load plan")?;
    let frame = &plan.frame;
    let bytes = |tiles: &[LinearWire]| tiles.iter().map(|t| value(t, sizing) as u64).sum::<u64>();
    let host: u64 = frame
        .allocs
        .iter()
        .filter(|a| !gpus.contains(&a.device))
        .map(|a| bytes(&a.tiles))
        .sum();
    let of = |b: BufferIxWire| {
        let buffer = &frame.buffers[b.0 as usize];
        let tiles = &frame.allocs[buffer.alloc as usize].tiles;
        bytes(&tiles[buffer.first as usize..(buffer.first + buffer.count) as usize])
    };
    let mut whole = 0;
    // Of each long allocation of weights: the units that bring its first and its last piece, and
    // the slots of all.
    let mut long: BTreeMap<u64, (Option<[usize; 2]>, BTreeSet<BufferIxWire>)> = BTreeMap::new();
    for b in &of_load.buffers {
        match b.holds {
            BufferContent::WholeWeight(_) => whole += of(b.buffer),
            BufferContent::Weight => {
                let alloc = frame.buffers[b.buffer.0 as usize].alloc;
                if bytes(&frame.allocs[alloc as usize].tiles) >= holds.keeps_below {
                    long.entry(alloc).or_default();
                }
            }
            _ => {}
        }
    }
    for (u, unit) in plan.units.iter().enumerate() {
        for e in &d.contracts[unit.contract.0 as usize].events {
            for b in e.writes.iter().flat_map(|v| &v.cells).map(|c| c.buffer) {
                let alloc = frame.buffers[b.0 as usize].alloc;
                if let Some((pieces, slots)) = long.get_mut(&alloc) {
                    pieces.get_or_insert([u, u])[1] = u;
                    slots.extend(e.reads.iter().flat_map(|v| &v.cells).map(|c| c.buffer));
                }
            }
        }
    }
    let on_host = |b: &&BufferIxWire| {
        let alloc = frame.buffers[b.0 as usize].alloc;
        !gpus.contains(&frame.allocs[alloc as usize].device)
    };
    let (mut copies, mut slots) = (vec![], 0);
    for (alloc, (pieces, its)) in &long {
        let pieces = pieces.ok_or("the load plan brings nothing of a weight")?;
        let all = bytes(&frame.allocs[*alloc as usize].tiles);
        let brought = its.iter().filter(on_host).map(|b| of(*b)).sum::<u64>();
        // The driver sends an array early once it has every byte of it.
        if brought < all {
            return Err(format!(
                "the load brings {brought} of the {all} bytes of an array of weights, which would \
                 stay on the host whole"
            ));
        }
        copies.push((all, pieces));
        // A short piece may stay: if a program takes it alone, the driver has it as a short copy.
        // No start sees that, so it is counted twice, here and in its array.
        let long = its.iter().filter(on_host).map(|b| of(*b));
        slots += long.filter(|n| *n >= holds.keeps_below).sum::<u64>();
    }
    let stays = host
        .checked_sub(whole)
        .and_then(|others| others.checked_sub(slots))
        .ok_or("the load plan's slots are longer than its memory on the host")?;
    [
        stays,
        holds.most_on_the_way(LongCopies::of(&copies)),
        holds.server,
    ]
    .iter()
    .try_fold(0u64, |sum, n| sum.checked_add(*n))
    .ok_or_else(|| "the load takes over 2^64 bytes of host memory".to_string())
}

/// The bytes in host memory of so many pages of each store and so many states, by the host buffers
/// of the plans that bring one back. A store without a number in `pages` has none. `None`: the sum
/// does not fit in 64 bits.
pub(crate) fn host_cache_bytes(
    d: &DeploymentWire,
    uses: &PlanUses,
    (pages, recurrent_states): (&[u64], u64),
) -> Option<u64> {
    let mut all = 0u64;
    for (s, units) in uses.stores.iter().zip(pages) {
        let bytes = restored_bytes(d, uses, |h| h == BufferContent::Pages(s.store));
        all = all.checked_add(bytes.checked_mul(*units)?)?;
    }
    let states: BTreeSet<u64> = uses
        .plans
        .iter()
        .flat_map(|u| &u.buffers)
        .filter_map(|b| match b.holds {
            BufferContent::States(store) => Some(store),
            _ => None,
        })
        .collect();
    for store in states {
        let bytes = restored_bytes(d, uses, |h| h == BufferContent::States(store));
        all = all.checked_add(bytes.checked_mul(recurrent_states)?)?;
    }
    Some(all)
}

/// The prefix of the names of the pool's regions.
const PAGES: &str = "pages.";

/// A name for what each allocation of plan `plan` holds, by its number. It is the same in every
/// plan, so plans that name the same home share one piece of memory. A region of the pool is
/// `pages.<alloc>`; anything else goes by the first of its buffers that the builder names.
///
/// A region goes by the allocation's number, which is the same in every plan, and not by the layer
/// that the plan says lies in it. So a plan with two layers swapped has them in different pieces
/// than the other plans. An allocation without any buffer of the plan also goes by its number: it
/// counts as a piece of its own, never as less memory.
pub(crate) fn pieces_of(d: &DeploymentWire, uses: &PlanUses, plan: usize) -> Vec<String> {
    let frame = &d.plans[plan].frame;
    let used: BTreeSet<u64> = frame.buffers.iter().map(|b| b.alloc).collect();
    let mut held: BTreeMap<u64, &PlannedBuffer> = BTreeMap::new();
    for b in &uses.plans[plan].buffers {
        held.entry(frame.buffers[b.buffer.0 as usize].alloc)
            .or_insert(b);
    }
    let name = |alloc: u64| match held.get(&alloc) {
        _ if !used.contains(&alloc) => format!("unused.{alloc}"),
        Some(b) if of_pool(b) => format!("{PAGES}{alloc}"),
        Some(b) => b.name.clone(),
        None => format!("unnamed.{alloc}"),
    };
    (0..frame.allocs.len() as u64).map(name).collect()
}

/// What the pieces are called that only one batch uses, and that all plans share.
pub(crate) const BATCH_OWN: &str = "a batch's own";

/// Of each plan, the allocations whose bytes a later batch reads. What they are called is gathered
/// over all plans, once.
pub(crate) fn lasting_allocations(d: &DeploymentWire, uses: &PlanUses) -> Vec<BTreeSet<u64>> {
    let later = found_later(d, uses);
    let of = |(plan, u): (&PlanWire, &PlanUse)| {
        u.buffers
            .iter()
            .filter(|b| of_pool(b) || later.contains(b.name.as_str()))
            .map(|b| plan.frame.buffers[b.buffer.0 as usize].alloc)
            .collect()
    };
    d.plans.iter().zip(&uses.plans).map(of).collect()
}

/// Whether the bytes of a buffer outlive a batch and its place is compared between plans: a region
/// of the pool, a block table or a weight.
fn persistent(b: &PlannedBuffer) -> bool {
    of_pool(b)
        || matches!(
            b.holds,
            BufferContent::BlockTable(_) | BufferContent::Weight
        )
}

/// **Checks the device memory of the plans of `d` on device `dev` at frame parameters `sizing`, and
/// that every persistent buffer has one place.**
///
/// The bytes of all pieces are added up, reported with the largest ones, and refused above `limit`.
/// What a later batch reads is one piece for each home, at its largest size in any plan. What only
/// one batch uses lies in pieces that all plans share, by size.
///
/// Then each persistent home (the pool's regions, the block table, the weights) is compared over
/// all plans that name it. Its piece, its first byte there and its size must be the same
/// everywhere, and the refusal names the differences.
pub fn check_placement(
    d: &DeploymentWire,
    uses: &PlanUses,
    sizing: &[i64],
    dev: u64,
    limit: u64,
) -> Result<PlannedMemory, String> {
    let mut pieces: BTreeMap<String, u64> = BTreeMap::new();
    let names: Vec<Vec<String>> = (0..d.plans.len()).map(|p| pieces_of(d, uses, p)).collect();
    let lasting = lasting_allocations(d, uses);
    for (p, plan) in d.plans.iter().enumerate() {
        // What only this batch uses. The largest such allocation of every plan shares one piece,
        // the next largest another, as in the engine.
        let mut own = vec![];
        for (a, alloc) in plan
            .frame
            .allocs
            .iter()
            .enumerate()
            .filter(|(_, x)| x.device == dev)
        {
            // The engine asks a GPU for at least one byte.
            let n: u64 = alloc
                .tiles
                .iter()
                .map(|t| value(t, sizing) as u64)
                .sum::<u64>()
                .max(1);
            if lasting[p].contains(&(a as u64)) {
                let e = pieces.entry(names[p][a].clone()).or_insert(0);
                *e = (*e).max(n);
            } else {
                own.push(n);
            }
        }
        own.sort_unstable_by_key(|n| std::cmp::Reverse(*n));
        for (k, n) in own.into_iter().enumerate() {
            let e = pieces
                .entry(format!("{BATCH_OWN}, number {k}"))
                .or_insert(0);
            *e = (*e).max(n);
        }
    }
    let total: u64 = pieces.values().sum();
    let pages: u64 = pieces
        .iter()
        .filter(|(w, _)| w.starts_with(PAGES))
        .map(|(_, n)| n)
        .sum();
    let gb = |n: u64| n as f64 / 1e9;
    let mut report = vec![format!(
        "device memory planned: {:.2} GB in {} pieces (KV pages {:.2} GB, the rest {:.2} GB); limit {:.0} GB",
        gb(total),
        pieces.len(),
        gb(pages),
        gb(total - pages),
        gb(limit)
    )];
    let mut big: Vec<(&String, &u64)> = pieces.iter().collect();
    big.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (w, n) in big.iter().take(6) {
        report.push(format!("  {:.3} GB {w}", gb(**n)));
    }
    if total > limit {
        return Err(format!(
            "the plans need {total} bytes of device memory, over {limit}: {report:?}"
        ));
    }
    let of_load = uses.plans.get(uses.load_plan as usize);
    let weights = of_load
        .into_iter()
        .flat_map(|u| &u.buffers)
        .filter(|b| b.holds == BufferContent::Weight)
        .count();
    // For each persistent home, by plan: its piece, its first byte there, and its size.
    let mut seen: BTreeMap<String, Vec<(usize, String, u64, u64)>> = BTreeMap::new();
    for (p, plan) in d.plans.iter().enumerate() {
        for b in uses.plans[p].buffers.iter().filter(|b| persistent(b)) {
            let buf = &plan.frame.buffers[b.buffer.0 as usize];
            let alloc = &plan.frame.allocs[buf.alloc as usize];
            if alloc.device != dev {
                continue;
            }
            let before: u64 = alloc.tiles[..buf.first as usize]
                .iter()
                .map(|t| value(t, sizing) as u64)
                .sum();
            let bytes: u64 = alloc.tiles[buf.first as usize..(buf.first + buf.count) as usize]
                .iter()
                .map(|t| value(t, sizing) as u64)
                .sum();
            seen.entry(b.name.clone()).or_default().push((
                p,
                names[p][buf.alloc as usize].clone(),
                before,
                bytes,
            ));
        }
    }
    let mut bad = vec![];
    for (h, v) in &seen {
        let first = &v[0];
        for x in v
            .iter()
            .filter(|x| (&x.1, x.2) != (&first.1, first.2) || x.3 != first.3)
        {
            bad.push(format!(
                "{h}: plan {} has it in piece {} at {} ({} bytes), plan {} in piece {} at {} ({} bytes)",
                first.0, first.1, first.2, first.3, x.0, x.1, x.2, x.3
            ));
        }
    }
    if let Some(line) = lasting_for_draft_plans(d, uses)? {
        report.push(line);
    }
    report.push(format!(
        "persistent buffers: {} homes (pool layers, table, {} weights) over {} plans, {} at another place",
        seen.len(),
        weights,
        d.plans.len(),
        bad.len()
    ));
    if !bad.is_empty() {
        return Err(format!(
            "persistent buffers at another place in some plan: {:?}",
            &bad[..bad.len().min(20)]
        ));
    }
    Ok(PlannedMemory {
        bytes: total,
        report,
    })
}

/// Checks that what a draft plan reads of earlier batches, the model's output and its own cache, is
/// the same buffer in EVERY plan. No fact of such a plan says that these bytes last, and the
/// session can know it only by that (`place_allocation_ranges`). Refused: a buffer that some plan
/// has otherwise. The draft tokens would then be computed from memory that others write: each
/// answer would still be right, but no draft token would be accepted. `None`: there is no draft
/// plan.
fn lasting_for_draft_plans(d: &DeploymentWire, uses: &PlanUses) -> Result<Option<String>, String> {
    let mut names = BTreeSet::new();
    for (q, p) in uses
        .plans
        .iter()
        .enumerate()
        .filter(|(_, u)| after_another(u))
    {
        // The allocations that every plan has as this one. Many buffers lie in one, and its tiles
        // are compared once.
        let mut alike = BTreeSet::new();
        for b in p.buffers.iter().filter(|b| of_pool(b) || b.read_later) {
            let of = |p: usize| {
                let f = &d.plans[p].frame;
                let buffer = f.buffers.get(b.buffer.0 as usize)?;
                Some((buffer, f.allocs.get(buffer.alloc as usize)?))
            };
            let differs = |p: &usize| match (of(*p), of(q)) {
                (Some((theirs, there)), Some((mine, here))) => {
                    theirs != mine || !alike.contains(&mine.alloc) && there != here
                }
                _ => true,
            };
            if let Some(other) = (0..d.plans.len()).find(differs) {
                return Err(format!(
                    "draft plan {q} reads {} of earlier batches, and plan {other} has another buffer there",
                    b.name
                ));
            }
            alike.extend(of(q).map(|(mine, _)| mine.alloc));
            names.insert(b.name.as_str());
        }
    }
    if !uses.plans.iter().any(after_another) {
        return Ok(None);
    }
    if names.is_empty() {
        return Err("a draft plan reads nothing that the model left".into());
    }
    Ok(Some(format!(
        "kept for the draft plans: {} homes, the same buffer in every plan: {names:?}",
        names.len()
    )))
}

#[cfg(test)]
mod tests {
    use super::{LoadHolds, LongCopies};

    const GIB: u64 = 1 << 30;

    /// The driver holds 4 GiB on their way. One copy of up to half of that comes beside them; a
    /// longer one is on its way alone, twice, while the bytes of the next one come. Copies that are
    /// fewer than that are there twice at most.
    #[test]
    fn a_long_copy_is_held_twice_and_the_next_one_beside_it() {
        let holds = LoadHolds {
            on_the_way: 4 * GIB,
            keeps_below: 4 << 20,
            server: 0,
        };
        let most = |all: u64, longest: u64| {
            let open = longest;
            let long = LongCopies { all, longest, open };
            holds.most_on_the_way(long) / GIB
        };
        assert_eq!(most(70 * GIB, GIB), 5);
        assert_eq!(most(70 * GIB, 2 * GIB), 6);
        assert_eq!(most(70 * GIB, 5 * GIB), 15);
        assert_eq!(most(GIB, GIB), 2);
    }

    /// Three arrays of two pieces each. One after another only the longest is open; layer by layer
    /// all of them are.
    #[test]
    fn arrays_that_wait_for_the_last_layer_are_all_open() {
        let open = |pieces: [[usize; 2]; 3]| {
            let long = LongCopies::of(&[(3, pieces[0]), (5, pieces[1]), (1, pieces[2])]);
            assert_eq!((long.all, long.longest), (9, 5));
            long.open
        };
        assert_eq!(open([[1, 3], [5, 7], [9, 11]]), 5);
        assert_eq!(open([[1, 7], [3, 9], [5, 11]]), 9);
    }
}
