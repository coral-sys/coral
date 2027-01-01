//! **The data of a merged unit's program, laid by the plan alone** ([`data_of`]), until the emitter
//! writes them: what the program is handed and what it gives, an array under each pointer of the
//! launch. Each array is read off the contract: as long as what the contract reads or writes of its
//! buffer there, in the number format that the contract gives those numbers, on the chip whose
//! buffer it is. So a check of a start that refuses it says something of the contract and the
//! launch; that a program is what its data say, nobody says here.
//!
//! **What the plan does not say and is laid here by rule**: a number that only moves is told as a
//! whole number of its width, as the emitter tells it, and a weight by its own format; the tables
//! of the host lie on all chips.
use coral_backend_compiled_fit::plans::is_running_program;
use coral_plan_ir::data::{
    AffineData, ArgData, ContractData, DeploymentData, FrameData, LaunchData, LinearData, VarData,
    ViewData,
};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_spec::model::value::WordKindData;
use std::collections::{BTreeMap, BTreeSet};

/// The chips of the mesh.
const CHIPS: u32 = 8;

/// An array's place: its buffer and its first byte there.
type At = (u64, u64);

/// A term at the most that its box allows, if it loads no word.
fn most(f: &FrameData, l: &LinearData, bounds: &[LinearData]) -> Option<i64> {
    let param = |p: u64| f.params.get(p as usize).map(|r| r.1);
    let mut sum = l.constant;
    for (k, v) in &l.terms {
        let top = match v {
            VarData::Param(p) => param(p.0)?,
            VarData::Dim(d) => most(f, bounds.get(*d as usize)?, &[])? - 1,
            VarData::ItemDiv(_) | VarData::ItemMod(_) => return None,
        };
        sum += (k * top).max(0);
    }
    l.stride_terms.is_empty().then_some(sum)
}

/// The bytes of a buffer where every count is at its most.
fn bytes_of(f: &FrameData, b: u64) -> u64 {
    let b = &f.buffers[b as usize];
    let tiles = f.allocs[b.alloc as usize].tiles.iter();
    let own = tiles.skip(b.first as usize).take(b.count as usize);
    let all = own.map(|t| most(f, t, &[]).unwrap_or_else(|| panic!("no size")));
    all.sum::<i64>().try_into().expect("a size")
}

/// The number formats that an array may have for the cells `k` of codec `id`, the whole number
/// first, as `compiled-fit::formats::allows` has them.
fn formats(id: &str, k: usize) -> &'static [ElementWire] {
    use ElementWire::{Bf16, F8E4M3Fn, F32, I32, I64, U16, U32, U8};
    match (id, k) {
        ("coral/bf16", _) => &[U16, Bf16],
        ("coral/f32", _) => &[U32, F32],
        ("coral/i32", _) => &[I32],
        ("coral/u32", _) => &[U32],
        ("coral/i64" | "coral/i64-within", _) => &[I64],
        ("coral/u8" | "coral/u8-within" | "coral/ue8m0" | "coral/fp8-e4m3", _) => &[U8],
        ("coral/fp8-e4m3-blk", 0) => &[F8E4M3Fn],
        ("coral/fp8-e4m3-blk", _) => &[F32],
        _ => &[],
    }
}

/// The whole number of `width` bytes: of an array that no port and no output reads as numbers, and
/// that is only handed on.
fn handed_on(width: u64) -> ElementWire {
    match width {
        2 => ElementWire::U16,
        4 => ElementWire::I32,
        8 => ElementWire::I64,
        _ => ElementWire::U8,
    }
}

/// What the contract says of one array.
#[derive(Default)]
struct Seen {
    /// The byte behind the last that it names, from the buffer's first.
    to: u64,
    /// The formats that all its numbers allow.
    formats: Option<Vec<ElementWire>>,
    /// The bytes of a number, where only the event names the array.
    width: u64,
    read: bool,
    written: bool,
}

/// Each array that the launch points to, with what the contract says of it.
struct Arrays<'a> {
    d: &'a DeploymentData,
    f: &'a FrameData,
    all: BTreeMap<At, Seen>,
}

impl Arrays<'_> {
    /// The array that has byte `from` of buffer `b`, and the byte where the next one begins.
    fn at(&self, b: u64, from: u64) -> Option<(At, u64)> {
        let at = *self.all.range(..=(b, from)).next_back()?.0;
        let next = self.all.range((b, from + 1)..).next();
        let to = next.filter(|n| n.0 .0 == b).map(|n| n.0 .1);
        (at.0 == b).then(|| (at, to.unwrap_or_else(|| bytes_of(self.f, b))))
    }

    /// A number of `width` bytes at `offset` in buffer `b`, over the box `bounds`.
    fn see(
        &mut self,
        (b, offset, width): (u64, &AffineData, u64),
        bounds: &[LinearData],
        formats: &[ElementWire],
        mark: impl FnOnce(&mut Seen),
    ) -> Result<(), String> {
        let from = u64::try_from(offset.linear.constant).map_err(|_| "a place before a buffer")?;
        let (at, next) = self
            .at(b, from)
            .ok_or_else(|| format!("buffer {b} has no pointer for byte {from}"))?;
        // A place that a table names may be anywhere in the array.
        let to = if offset.words.is_empty() {
            most(self.f, &offset.linear, bounds).map_or(next, |x| x as u64 + width)
        } else {
            next
        };
        let seen = self.all.get_mut(&at).expect("an array");
        seen.to = seen.to.max(to.min(next));
        seen.width = match seen.width {
            0 => width,
            had => had.min(width),
        };
        mark(seen);
        if !formats.is_empty() {
            let old = seen.formats.take().unwrap_or_else(|| formats.to_vec());
            let both: Vec<_> = old
                .iter()
                .filter(|e| formats.contains(e))
                .copied()
                .collect();
            if both.is_empty() {
                return Err(format!("buffer {b} from {}: {old:?} and {formats:?}", at.1));
            }
            seen.formats = Some(both);
        }
        Ok(())
    }

    /// The words that `a` loads over the box `bounds`.
    fn words(&mut self, a: &AffineData, bounds: &[LinearData]) -> Result<(), String> {
        for (_, w) in &a.words {
            let (width, e): (u64, _) = match w.kind {
                WordKindData::U8 => (1, ElementWire::U8),
                WordKindData::U32 => (4, ElementWire::U32),
                WordKindData::I32 => (4, ElementWire::I32),
                WordKindData::I64 => (8, ElementWire::I64),
                WordKindData::U64 => return Err("a word of 64 bits without a sign".into()),
            };
            // A word's place counts words.
            let scaled = AffineData {
                linear: LinearData {
                    constant: w.index.constant * width as i64,
                    terms: w
                        .index
                        .terms
                        .iter()
                        .map(|(k, v)| (k * width as i64, v.clone()))
                        .collect(),
                    stride_terms: w.index.stride_terms.clone(),
                },
                words: vec![],
            };
            self.see((w.buffer.0, &scaled, width), bounds, &[e], |s| {
                s.read = true
            })?;
        }
        Ok(())
    }

    /// The cells of a view that the event reads, or its write units.
    fn event(&mut self, v: &ViewData, writes: bool) -> Result<(), String> {
        let cells = if writes { &v.write_units } else { &v.cells };
        for c in cells {
            let cell = (c.buffer.0, &c.offset, c.width);
            self.see(cell, &v.bounds, &[], |s| {
                if writes {
                    s.written = true;
                } else {
                    s.read = true;
                }
            })?;
            self.words(&c.offset, &v.bounds)?;
        }
        v.guards.iter().try_for_each(|g| self.words(g, &v.bounds))
    }

    /// The number formats of a port's cells or an output's write units.
    fn numbers(&mut self, v: &ViewData, writes: bool) -> Result<(), String> {
        let id = self.d.policy.codecs[v.codec as usize].id.clone();
        let cells = if writes { &v.write_units } else { &v.cells };
        for (k, c) in cells.iter().enumerate() {
            let of = formats(&id, k);
            if of.is_empty() {
                return Err(format!("no array is known for {id}"));
            }
            self.see((c.buffer.0, &c.offset, c.width), &v.bounds, of, |_| ())?;
        }
        Ok(())
    }
}

/// Of each buffer of plan `q`: its chip, or none where the host's table has one buffer for all.
/// What a program gives back lies on the chip that the plan names for it, also where the name is
/// one of the host's.
fn chips(p: &Plans, d: &DeploymentData, q: usize) -> BTreeMap<u64, Option<u32>> {
    let units = d.plans[q].units.iter();
    let events = units.flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let run = events.filter(|e| e.launches.iter().any(|l| is_running_program(&d.devices, l)));
    let given: BTreeSet<u64> = run
        .flat_map(|e| &e.writes)
        .flat_map(|v| &v.write_units)
        .map(|c| c.buffer.0)
        .collect();
    let of = p.plans[q].homes.iter().map(|(rank, home, b)| {
        let shared = matches!(home, Home::Shared(_) | Home::Block(..) | Home::Run { .. });
        (
            b.0,
            (!shared || given.contains(&b.0)).then_some(*rank as u32),
        )
    });
    of.collect()
}

/// The buffers of weights: what the load plan leaves, without the pages.
fn weights(p: &Plans) -> BTreeSet<u64> {
    let load = p.plans.iter().filter(|o| matches!(o.role, PlanRole::Load));
    let homes = load.flat_map(|o| &o.homes);
    let is = |h: &Home| matches!(h, Home::Value(..) | Home::ByInput(..));
    homes.filter(|h| is(&h.1)).map(|h| h.2 .0).collect()
}

/// The buffers of the pages.
fn pools(p: &Plans, q: usize) -> BTreeSet<u64> {
    let homes = p.plans[q].homes.iter();
    homes
        .filter(|h| matches!(h.1, Home::Pool(_)))
        .map(|h| h.2 .0)
        .collect()
}

/// The data of the program that unit `u` of plan `q` launches, under the digest `text`. A weight is
/// told in its own format if `computes`; a program that only hands its rows on has whole numbers.
///
/// # Errors
/// A pointer or a number for which no array can be laid, in words.
pub fn data_of(
    p: &Plans,
    d: &DeploymentData,
    (q, u): (usize, usize),
    text: [u8; 32],
    computes: bool,
) -> Result<ProgramWire, String> {
    let c: &ContractData = &d.contracts[d.plans[q].units[u].contract.0 as usize];
    let [event] = &c.events[..] else {
        return Err(format!("{} events", c.events.len()));
    };
    let [l] = &event.launches[..] else {
        return Err(format!("{} launches", event.launches.len()));
    };
    let f = &d.plans[q].frame;
    let mut slots: Vec<At> = vec![];
    for (n, a) in l.args.iter().enumerate() {
        match a {
            ArgData::Ptr { buffer, offset }
                if offset.words.is_empty() && offset.linear.terms.is_empty() =>
            {
                let from = u64::try_from(offset.linear.constant).map_err(|e| e.to_string())?;
                slots.push((buffer.0, from));
            }
            _ => return Err(format!("argument {n} is no fixed address")),
        }
    }
    let mut all = Arrays {
        d,
        f,
        all: slots.iter().map(|at| (*at, Seen::default())).collect(),
    };
    if all.all.len() != slots.len() {
        return Err("two pointers to one array".into());
    }
    event.reads.iter().try_for_each(|v| all.event(v, false))?;
    event.writes.iter().try_for_each(|v| all.event(v, true))?;
    c.inputs
        .iter()
        .try_for_each(|i| all.numbers(&i.view, false))?;
    c.outputs
        .iter()
        .try_for_each(|o| all.numbers(&o.view, true))?;
    let (chips, weights, pools) = (chips(p, d, q), weights(p), pools(p, q));
    let mut w = ProgramWire {
        text_sha256: text,
        mesh: CHIPS,
        takes: vec![],
        gives: vec![],
    };
    for (slot, at) in (0..).zip(&slots) {
        let seen = &all.all[at];
        let pool = pools.contains(&at.0);
        if seen.width == 0 {
            return Err(format!(
                "slot {slot}, buffer {at:?}: the contract names no byte of it"
            ));
        }
        let only = [handed_on(seen.width)];
        let of = seen.formats.as_deref().unwrap_or(&only);
        let element = if computes && weights.contains(&at.0) {
            of[of.len() - 1]
        } else {
            of[0]
        };
        // A store has all its pages, and what else is given is given whole.
        let to = if pool { bytes_of(f, at.0) } else { seen.to };
        let place = match chips.get(&at.0) {
            Some(Some(chip)) => ProgramPlaceWire::OnChip(*chip),
            Some(None) => ProgramPlaceWire::Whole,
            None => return Err(format!("slot {slot}, buffer {at:?} has no home")),
        };
        let array = ProgramArrayWire {
            element,
            shape: vec![(to - at.1) / element.bytes()],
            place,
        };
        let (takes, gives) = (seen.read || pool, seen.written);
        if takes {
            w.takes.push(ProgramTakesWire {
                slot,
                array: array.clone(),
                donated: gives,
            });
        }
        if gives {
            let into = if takes {
                ProgramResultWire::InPlace(w.takes.len() as u32 - 1)
            } else {
                ProgramResultWire::Fresh(slot)
            };
            w.gives.push(ProgramGivesWire { into, array });
        }
    }
    Ok(w)
}

/// **The data of every unit of `d` that runs a program**, each under a digest of its own, which its
/// launch is given too. What cannot be laid is said, with its plan and unit.
pub fn lay(p: &Plans, d: &mut DeploymentData) -> (Vec<ProgramWire>, Vec<String>) {
    let (mut all, mut faults) = (vec![], vec![]);
    let mut asked = BTreeSet::new();
    for q in 0..d.plans.len() {
        for u in 0..d.plans[q].units.len() {
            let c = d.plans[q].units[u].contract.0 as usize;
            let runs = |l: &LaunchData| is_running_program(&d.devices, l);
            let any = d.contracts[c]
                .events
                .iter()
                .flat_map(|e| &e.launches)
                .any(runs);
            if !any || !asked.insert(c) {
                continue;
            }
            let mut text = [0; 32];
            text[..8].copy_from_slice(&(c as u64 + 1).to_le_bytes());
            match data_of(p, d, (q, u), text, true) {
                Ok(w) => {
                    d.contracts[c].events[0].launches[0].digest = text.to_vec();
                    all.push(w);
                }
                Err(why) => faults.push(format!("plan {q} unit {u}, contract {c}: {why}")),
            }
        }
    }
    (all, faults)
}
