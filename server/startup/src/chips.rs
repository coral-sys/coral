//! **The memory of each chip**, of a device that is several chips and one to a plan.
//! [`check_placement`](crate::check_placement) adds up what lies on the device; here each chip is
//! added up by itself, since a value that lies whole on every chip takes its bytes on each of them.
//!
//! Where an array lies its program's data say, which the verified start holds against the launch.
//! Nothing rests on this check: without it a chip that is full ends the server by the driver's
//! error at some launch.
//!
//! **What lies on a chip at once.**
//! - What a later batch reads: the weights, the pages, the states and the tables that stay. One
//!   piece for each, in any plan. An array that two programs read by two types is there twice.
//! - What only one batch uses. The plans share the places of these, the largest of each with the
//!   largest of the others (as in the session). A result stays on its chip until another array is
//!   laid over its place, so what one plan left is still there while the next one runs.
//! - What a launch's result, or a batch's input, was laid over: such an array is freed only when
//!   the launches that ran then are over. **At the latest that is when their batch is**, since the
//!   session takes a batch for finished only once every event of it is (`wait_oldest` of
//!   `coral-runtime-execution`, `session/path`), and it begins a batch only when fewer than all
//!   that may be in flight are. So for each batch in flight what it writes counts once more: its
//!   own arrays, and any result that goes into something that stays. A place that a batch writes
//!   twice counts twice there: one that two launches give, and one of its own that has an input
//!   first and then a result. How many launches these are makes no difference. An array that comes
//!   back in the place of an argument is the argument's own memory.
//!
//! A weight is sent before the first launch and is laid in the place of the host's bytes, so there
//! is one of it. What a program needs inside itself is not counted here: it is part of what a chip
//! keeps free beside the plans (`TargetConstants::max_plan_device_bytes`), and `inside` adds it up.
use crate::placement::{lasting_allocations, pieces_of, BATCH_OWN};
use crate::uses::value;
use coral_plan_schema::data::{ArgWire, DeploymentWire, DeviceKindWire, LaunchWire};
use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::planned::PlanUses;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramResultWire, ProgramWire,
};
use std::collections::{BTreeMap, BTreeSet};

/// The chips that one device of a plan is made of.
#[derive(Clone, Copy, Debug)]
pub struct ChipMemory {
    /// How many there are.
    pub count: usize,
    /// The data of the program with this text's SHA-256. `None`: no such program.
    pub program: fn(&[u8; 32]) -> Option<ProgramWire>,
    /// What a chip holds beside the arrays.
    pub beside: BesideArrays,
}

/// **What a kind of chip holds beside the arrays of the plans and the programs' code**, as it was
/// read of such chips.
#[derive(Clone, Copy, Debug)]
pub struct BesideArrays {
    /// All programs that are under way share one region for the values inside them. `false`: each
    /// batch in flight has its own, or nobody knows.
    pub inner_shared: bool,
    /// The bytes that are kept for the driver library itself.
    pub library: u64,
}

/// An array in an allocation: its first byte, its type and shape, and where it lies.
type Seen = (i64, ElementWire, Vec<u64>, Lies);

/// Where an array lies, as [`ProgramPlaceWire`] says it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Lies {
    /// On this chip.
    On(u32),
    /// On each chip, whole.
    Whole,
    /// In so many equal parts, one on each of the first chips.
    Cut(u32),
}

impl Lies {
    fn of(place: ProgramPlaceWire) -> Lies {
        match place {
            ProgramPlaceWire::OnChip(k) => Lies::On(k),
            ProgramPlaceWire::Whole => Lies::Whole,
            ProgramPlaceWire::Cut { parts, .. } => Lies::Cut(parts),
        }
    }

    /// The bytes on chip `chip` of an array of `bytes`.
    fn share(self, bytes: u64, chip: usize) -> u64 {
        match self {
            Lies::On(k) if k as usize != chip => 0,
            Lies::On(_) | Lies::Whole => bytes,
            Lies::Cut(parts) if chip < parts as usize => bytes.div_ceil(u64::from(parts)),
            Lies::Cut(_) => 0,
        }
    }
}

/// The arrays that programs have in one allocation.
#[derive(Default)]
struct Arrays {
    /// Each of them, once.
    all: BTreeSet<Seen>,
    /// Those that a launch gives, each in a new piece of a chip's memory.
    anew: BTreeSet<Seen>,
    /// One for each time that a launch gives an array which a launch of the batch gave before.
    again: Vec<Seen>,
    /// Those that a launch took before any launch of the batch gave them, and that one gives later:
    /// in a place of the batch's own the input was a write too.
    over_input: Vec<Seen>,
}

/// The arrays that the programs of plan `plan` have in each of its allocations. A copy, which the
/// device makes by itself and no program, names none, nor does the host's own work on the weights.
/// That is the verified start's rule of what runs a program. Refused: the plan launches a program
/// that has no data, for nobody knows then what lies on a chip.
fn arrays(
    d: &DeploymentWire,
    plan: usize,
    sizing: &[i64],
    chips: &ChipMemory,
) -> Result<BTreeMap<u64, Arrays>, String> {
    let p = &d.plans[plan];
    let mut all: BTreeMap<u64, Arrays> = BTreeMap::new();
    let mut note = |l: &LaunchWire, slot: u32, array: &ProgramArrayWire, anew: bool| {
        let Some(ArgWire::Ptr { buffer, offset }) = l.args.get(slot as usize) else {
            return Err(format!(
                "plan {plan}: a program has an array in slot {slot}, and its launch gives no address there"
            ));
        };
        let of = &p.frame.buffers[buffer.0 as usize];
        let before: i64 = p.frame.allocs[of.alloc as usize].tiles[..of.first as usize]
            .iter()
            .map(|t| value(t, sizing))
            .sum();
        let seen = (
            before + value(&offset.linear, sizing),
            array.element,
            array.shape.clone(),
            Lies::of(array.place),
        );
        let of = all.entry(of.alloc).or_default();
        if anew {
            if of.anew.contains(&seen) {
                of.again.push(seen.clone());
            } else if of.all.contains(&seen) {
                of.over_input.push(seen.clone());
            }
            of.anew.insert(seen.clone());
        }
        of.all.insert(seen);
        Ok(())
    };
    let launches = p
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events)
        .flat_map(|e| &e.launches);
    let on_host = |l: &LaunchWire| {
        let of = d.devices.get(l.device as usize);
        of.is_some_and(|of| matches!(of.kind, DeviceKindWire::Host))
    };
    for l in launches.filter(|l| l.peer.is_none() && !on_host(l)) {
        let text = <[u8; 32]>::try_from(&l.digest[..]).ok();
        let Some(program) = text.and_then(|t| (chips.program)(&t)) else {
            let text: String = l.digest.iter().map(|b| format!("{b:02x}")).collect();
            return Err(format!(
                "the memory of each chip cannot be added up: plan {plan} launches a program without data, of the text {text}"
            ));
        };
        for t in &program.takes {
            note(l, t.slot, &t.array, false)?;
        }
        for g in &program.gives {
            // A result in place lies where the argument that it takes over does.
            if let ProgramResultWire::Fresh(slot) = g.into {
                note(l, slot, &g.array, true)?;
            }
        }
    }
    Ok(all)
}

/// **Checks that every chip of device `dev` has room for what the plans of `d` have there at
/// once** with `batches` in flight, at frame parameters `sizing`, by the constants `fixed` of the
/// target, whose memory is that of all its chips. The lines are for the server to print. Refused:
/// the fullest chip needs more than programs may use there, with its bytes and the limit; a launch
/// that gives no address for an array of its program; and a program without data, with which there
/// is no sum. The verified start refuses that program too, but no start goes on here without one.
pub fn check_chips(
    d: &DeploymentWire,
    uses: &PlanUses,
    sizing: &[i64],
    dev: u64,
    chips: &ChipMemory,
    batches: u32,
    fixed: &TargetConstants,
) -> Result<Vec<String>, String> {
    // What lasts, by its piece: its bytes, and the arrays that any plan has there.
    let mut lasts: BTreeMap<String, (u64, Arrays)> = BTreeMap::new();
    // What only a batch uses: for the `k`-th largest of each plan the most bytes on each chip.
    let mut own: Vec<Vec<u64>> = vec![];
    // What a batch writes over its own results, the most of any plan on each chip.
    let mut again = vec![0; chips.count];
    let share = |(_, element, shape, lies): &Seen, chip: usize| {
        lies.share(shape.iter().product::<u64>() * element.bytes(), chip)
    };
    let on = |bytes: u64, arrays: &BTreeSet<Seen>| -> Vec<u64> {
        let one = |chip: usize| {
            // Of what no program names nobody says where it lies: it counts on every chip.
            if arrays.is_empty() {
                bytes
            } else {
                arrays.iter().map(|a| share(a, chip)).sum()
            }
        };
        (0..chips.count).map(one).collect()
    };
    let lasting = lasting_allocations(d, uses);
    for (p, plan) in d.plans.iter().enumerate() {
        let (names, lasting) = (pieces_of(d, uses, p), &lasting[p]);
        let mut found = arrays(d, p, sizing, chips)?;
        for (chip, most) in again.iter_mut().enumerate() {
            let twice = found.iter().flat_map(|(a, of)| {
                let inputs = (!lasting.contains(a)).then_some(&of.over_input);
                of.again.iter().chain(inputs.into_iter().flatten())
            });
            *most = twice.map(|a| share(a, chip)).sum::<u64>().max(*most);
        }
        let mut mine: Vec<(u64, Vec<u64>)> = vec![];
        let there = (0..)
            .zip(&plan.frame.allocs)
            .filter(|(_, a)| a.device == dev);
        for (a, alloc) in there {
            let bytes: u64 = alloc.tiles.iter().map(|t| value(t, sizing) as u64).sum();
            let arrays = found.remove(&a).unwrap_or_default();
            if lasting.contains(&a) {
                let piece = lasts.entry(names[a as usize].clone()).or_default();
                piece.0 = piece.0.max(bytes);
                piece.1.all.extend(arrays.all);
                piece.1.anew.extend(arrays.anew);
            } else {
                mine.push((bytes, on(bytes, &arrays.all)));
            }
        }
        mine.sort_by_key(|(bytes, _)| std::cmp::Reverse(*bytes));
        for (k, (_, each)) in mine.into_iter().enumerate() {
            if own.len() == k {
                own.push(vec![0; chips.count]);
            }
            own[k]
                .iter_mut()
                .zip(each)
                .for_each(|(most, n)| *most = n.max(*most));
        }
    }
    let kept: Vec<Vec<u64>> = lasts
        .values()
        .map(|(bytes, of)| on(*bytes, &of.all))
        .collect();
    let written: Vec<Vec<u64>> = lasts
        .values()
        .filter(|(_, of)| !of.anew.is_empty())
        .map(|(bytes, of)| on(*bytes, &of.anew))
        .collect();
    let sum = |of: &[Vec<u64>], chip: usize| of.iter().map(|each| each[chip]).sum::<u64>();
    let anew = |chip: usize| sum(&own, chip) + sum(&written, chip) + again[chip];
    let needs = |chip: usize| sum(&kept, chip) + sum(&own, chip) + u64::from(batches) * anew(chip);
    let Some(full) = (0..chips.count).max_by_key(|c| (needs(*c), std::cmp::Reverse(*c))) else {
        return Err("the device has no chip".to_string());
    };
    let of_one = |bytes: u64| bytes / chips.count as u64;
    let (all, limit) = (needs(full), of_one(fixed.max_plan_device_bytes));
    let said = format!(
        "chip {full}, the fullest of {}: {} bytes that stay, {} of {BATCH_OWN}, and for each of {batches} batches in flight {} that it may have laid others over, together {all} of {limit}; {} more are kept free",
        chips.count,
        sum(&kept, full),
        sum(&own, full),
        anew(full),
        of_one(fixed.device_memory_bytes) - limit
    );
    if all > limit {
        return Err(format!("the plans do not fit on one chip: {said}"));
    }
    Ok(vec![said])
}
