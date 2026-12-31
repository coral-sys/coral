//! **Puts weights side by side in one allocation on each GPU.** A driver gives an allocation whole
//! pieces of memory, 2 MiB each on an H100, so a weight that is slightly longer than a number of
//! pieces takes one more: a matrix of 8 MiB with 2,048 bytes of scales after it takes 10 MiB. Here
//! the weights in a range of sizes share one allocation on each GPU, each as a tile of it. A buffer
//! keeps its number and its size, so no contract, fact or copy changes, only where the buffer lies.
//! This works on finished plans, and only for a target that asks for it.
use super::frame::Home;
use super::{PlanRole, Plans};
use coral_plan_schema::data::{AllocWire, BufferWire, DeviceKindWire, FrameWire, LinearWire};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;

/// Every tile starts at a multiple of this many bytes.
const ALIGN: i64 = super::frame::TILE_ALIGN as i64;

/// The bytes of an allocation of one tile whose size depends on no parameter.
fn fixed(a: &AllocWire) -> Option<i64> {
    match &a.tiles[..] {
        [LinearWire {
            constant,
            terms,
            stride_terms,
        }] if terms.is_empty() && stride_terms.is_empty() => Some(*constant),
        _ => None,
    }
}

/// The allocations of `f` that belong to one buffer alone, which is their first tile.
fn of_one_buffer(f: &FrameWire) -> BTreeSet<u64> {
    let mut named: BTreeMap<u64, u64> = BTreeMap::new();
    f.buffers
        .iter()
        .for_each(|b| *named.entry(b.alloc).or_default() += 1);
    let whole = |b: &&BufferWire| named[&b.alloc] == 1 && (b.first, b.count) == (0, 1);
    f.buffers.iter().filter(whole).map(|b| b.alloc).collect()
}

/// The allocations of `load`, one of `frames`, that move. Each holds one of the buffers `weights`
/// and nothing else, lies on a GPU, has a size in `sizes`, and is the same in every frame.
fn movable(
    frames: &[&FrameWire],
    load: &FrameWire,
    weights: impl Iterator<Item = u64>,
    on_card: impl Fn(u64) -> bool,
    sizes: &RangeInclusive<i64>,
) -> BTreeSet<u64> {
    let alone: Vec<BTreeSet<u64>> = frames.iter().map(|f| of_one_buffer(f)).collect();
    let moves = |b: u64| {
        let own = load.buffers.get(b as usize)?;
        let alloc = load
            .allocs
            .get(own.alloc as usize)
            .filter(|a| on_card(a.device))?;
        fixed(alloc).filter(|n| sizes.contains(n))?;
        let alike = |f: &FrameWire| {
            f.buffers.get(b as usize) == Some(own)
                && f.allocs.get(own.alloc as usize) == Some(alloc)
        };
        let all = frames
            .iter()
            .zip(&alone)
            .all(|(f, alone)| alike(f) && alone.contains(&own.alloc));
        all.then_some(own.alloc)
    };
    weights.filter_map(moves).collect()
}

/// Puts the weights of `plans` whose size in bytes is in `sizes` side by side, those of one GPU in
/// one allocation, and returns how many buffers moved. The weights are the values that the load
/// plan has on a GPU. A weight that some plan has elsewhere, cut differently or together with
/// another buffer stays where it is, since every plan invocation finds a weight by the same
/// allocation.
pub fn side_by_side(plans: &mut Plans, sizes: RangeInclusive<i64>) -> usize {
    let d = &mut plans.deployment;
    let Some(at) = plans.plans.iter().position(|o| o.role == PlanRole::Load) else {
        return 0;
    };
    let on_card = |device: u64| {
        d.devices
            .get(device as usize)
            .is_some_and(|x| matches!(x.kind, DeviceKindWire::Device { .. }))
    };
    let frames: Vec<&FrameWire> = d.plans.iter().map(|p| &p.frame).collect();
    let weights = plans.plans[at]
        .homes
        .iter()
        .filter(|(_, home, _)| matches!(home, Home::Value(..) | Home::ByInput(..)));
    let moved = movable(
        &frames,
        frames[at],
        weights.map(|(_, _, b)| b.0),
        on_card,
        &sizes,
    );
    d.plans
        .iter_mut()
        .for_each(|p| p.frame = beside(&p.frame, &moved));
    moved.len()
}

/// `f` with its allocations `moved` as tiles, in their order, of one allocation a device, which
/// stands where the first of them stood.
fn beside(f: &FrameWire, moved: &BTreeSet<u64>) -> FrameWire {
    let mut allocs: Vec<AllocWire> = vec![];
    // Where each allocation's first tile lies in the new frame.
    let mut at: Vec<(u64, u64)> = vec![];
    let mut shared: BTreeMap<u64, usize> = BTreeMap::new();
    for (i, a) in (0..).zip(&f.allocs) {
        let Some(bytes) = fixed(a).filter(|_| moved.contains(&i)) else {
            at.push((allocs.len() as u64, 0));
            allocs.push(a.clone());
            continue;
        };
        let to = *shared.entry(a.device).or_insert_with(|| {
            allocs.push(AllocWire {
                device: a.device,
                tiles: vec![],
            });
            allocs.len() - 1
        });
        at.push((to as u64, allocs[to].tiles.len() as u64));
        let constant = (bytes + ALIGN - 1) / ALIGN * ALIGN;
        allocs[to].tiles.push(LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        });
    }
    let buffer = |b: &BufferWire| {
        let (alloc, first) = at.get(b.alloc as usize).copied().unwrap_or((b.alloc, 0));
        BufferWire {
            alloc,
            first: first + b.first,
            count: b.count,
        }
    };
    FrameWire {
        params: f.params.clone(),
        allocs,
        buffers: f.buffers.iter().map(buffer).collect(),
    }
}

#[cfg(test)]
mod tests;
