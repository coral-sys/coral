//! **Whose each array is, in a plan that is cut into ranks**: a unit has the operator of all ranks,
//! each rank's arguments in slots of their own, `x0` to `x7`, and each buffer lies on the chip of
//! its rank. So where an array lies follows from the planner's word about its buffer and from
//! nothing else, and here that word is held against the slot's number. What all ranks have as one
//! has one slot, without a number, and lies whole on every chip: a table that the host writes, a
//! weight that is not cut, a value that is made once for all. A pool that is dealt to the chips is
//! one buffer in a slot a rank, each behind the one before.
use crate::mesh_texts::{place, runs, At, Mesh, Runs};
use coral_plan_schema::binary::{Binary, BinaryParam};
use coral_plan_schema::data::ArgWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramPlaceWire;
use std::collections::{BTreeMap, BTreeSet};

/// How many ranks a plan of the mesh has.
const RANKS: u64 = 8;

/// A slot's name in the operator's own program, and the rank whose it is: `x3` is `x` of rank 3.
pub fn slot_of(name: &str) -> (&str, Option<u64>) {
    match name.as_bytes() {
        [_, .., n @ b'0'..=b'7'] => (&name[..name.len() - 1], Some(u64::from(n - b'0'))),
        _ => (name, None),
    }
}

/// The rank whose slot `n` is in a launch of `args` arguments: that of its number, if each rank has
/// one there. A launch may lack the last slots of a program; a value that would come out in eight
/// arrays and comes out in the first alone is every chip's.
fn rank_of(b: &Binary, args: usize, n: usize) -> Option<u64> {
    let (name, rank) = slot_of(b.params[n].name);
    let of_all = |p: &BinaryParam| slot_of(p.name).0 == name;
    let last = b.params.iter().rposition(of_all);
    rank.filter(|_| last.is_some_and(|last| last < args))
}

/// Whether a program has the operator of all ranks.
pub fn over_ranks(b: &Binary) -> bool {
    b.params.iter().any(|p| slot_of(p.name).1.is_some())
}

/// The name of a program without the word that it is over all ranks, or over a pool that is dealt
/// to the chips.
pub fn operator_of(entry: &str) -> &str {
    let of = |word| entry.strip_prefix(word);
    of("all8_").or_else(|| of("dealt8_")).unwrap_or(entry)
}

/// Whose the buffers of a plan are.
pub(crate) struct Ranks {
    homes: BTreeMap<BufferIxWire, BTreeSet<u64>>,
    /// Those that a program takes for all ranks at once.
    whole: BTreeSet<BufferIxWire>,
    /// Those that some program writes.
    made: BTreeSet<BufferIxWire>,
    /// Those that a program writes as a rank's, and whose.
    made_by: BTreeMap<BufferIxWire, u64>,
    /// Those that a program takes in a slot a rank, each at a place of its own.
    dealt: BTreeSet<BufferIxWire>,
}

/// The buffers that all ranks' slots of one name are places of.
fn dealt(b: &Binary, places: &[At]) -> BTreeSet<BufferIxWire> {
    let mut slots: BTreeMap<&str, BTreeMap<u64, At>> = BTreeMap::new();
    for (p, at) in b.params.iter().zip(places) {
        if let (name, Some(rank)) = slot_of(p.name) {
            slots.entry(name).or_default().insert(rank, *at);
        }
    }
    let one = |of: &BTreeMap<u64, At>| {
        let own: Vec<At> = of.values().copied().collect();
        let behind = |w: &[At]| w[0].0 == w[1].0 && w[0].1 < w[1].1;
        (own.len() > 1 && own.windows(2).all(behind)).then(|| own[0].0)
    };
    slots.values().filter_map(one).collect()
}

impl Ranks {
    /// As the planner says it of plan `plan`.
    pub(crate) fn whose(mesh: &Mesh, plan: usize) -> Self {
        let mut all = Ranks {
            homes: BTreeMap::new(),
            whole: BTreeSet::new(),
            made: BTreeSet::new(),
            made_by: BTreeMap::new(),
            dealt: BTreeSet::new(),
        };
        for (rank, _, b) in &mesh.plans.plans[plan].homes {
            all.homes.entry(*b).or_default().insert(*rank);
        }
        let several = all.homes.values().flatten().collect::<BTreeSet<_>>().len() > 1;
        let d = &mesh.plans.deployment;
        for (unit, u) in d.plans[plan].units.iter().enumerate() {
            let Runs::Program(b, launch) = runs(mesh, plan, unit) else {
                continue;
            };
            let events = &d.contracts[u.contract.0 as usize].events;
            let cells = events.iter().flat_map(|e| &e.writes);
            let cells = cells.flat_map(|v| v.cells.iter().chain(&v.write_units));
            let written: BTreeSet<BufferIxWire> = cells.map(|c| c.buffer).collect();
            all.made.extend(&written);
            if !over_ranks(b) && !several {
                continue;
            }
            let args: &[ArgWire] = &launch.args;
            let mut places = vec![];
            for a in args {
                places.push(place(a));
            }
            let places: Result<Vec<At>, String> = places.into_iter().collect();
            all.dealt
                .extend(places.map_or_else(|_| BTreeSet::new(), |p| dealt(b, &p)));
            for (n, a) in args.iter().enumerate() {
                let Ok((buffer, _)) = place(a) else {
                    continue;
                };
                match rank_of(b, args.len(), n) {
                    None => drop(all.whole.insert(buffer)),
                    Some(rank) if written.contains(&buffer) => {
                        all.made_by.insert(buffer, rank);
                    }
                    Some(_) => {}
                }
            }
        }
        all
    }

    /// Where the array of slot `name` lies, whose buffer is `b`; and in how many parts such a
    /// buffer is, of which the array is one.
    pub(crate) fn of_slot(&self, name: &str, b: BufferIxWire) -> (ProgramPlaceWire, u64) {
        match slot_of(name).1 {
            Some(rank) if self.dealt.contains(&b) => {
                let chip = rank.try_into().expect("a chip");
                (ProgramPlaceWire::OnChip(chip), RANKS)
            }
            _ => (self.lies_on(b), 1),
        }
    }

    /// Where a buffer lies: on the chip of the rank as whose it was written. A value that every
    /// chip gives in an array of its own is there eight times, and what reads it as one reads the
    /// first chip's.
    pub(crate) fn lies_on(&self, b: BufferIxWire) -> ProgramPlaceWire {
        if let Some(rank) = self.made_by.get(&b) {
            return ProgramPlaceWire::OnChip((*rank).try_into().expect("a chip"));
        }
        let ranks = self.homes.get(&b).into_iter().flatten();
        match ranks.collect::<Vec<_>>()[..] {
            [one] if !self.whole.contains(&b) => {
                ProgramPlaceWire::OnChip((*one).try_into().expect("a chip"))
            }
            _ => ProgramPlaceWire::Whole,
        }
    }

    /// Holds the slots of `b` against the places that it is given.
    ///
    /// # Errors
    /// A slot of one rank has another's buffer, or what a program wrote as a rank's lies whole on
    /// all chips.
    pub(crate) fn holds(&self, b: &Binary, places: &[At]) -> Result<(), String> {
        for (n, (p, (buffer, _))) in b.params.iter().zip(places).enumerate() {
            let rank = rank_of(b, places.len(), n);
            if self.dealt.contains(buffer) {
                continue;
            }
            match (rank, self.lies_on(*buffer)) {
                (Some(_), ProgramPlaceWire::Whole) if self.made.contains(buffer) => {
                    return Err(format!(
                        "{}: a program wrote buffer {}, and it is every chip's",
                        p.name, buffer.0
                    ))
                }
                (Some(r), ProgramPlaceWire::OnChip(c)) if r != u64::from(c) => {
                    return Err(format!("{}: buffer {} is rank {c}'s", p.name, buffer.0))
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// The control of [`Ranks::holds`]: a slot with its own rank's buffer is taken; one with another's,
/// and a rank's result that is every chip's, are refused by name. A result in a slot without a
/// number is every chip's, and two slots that are places of one buffer have a part of it each.
#[test]
fn a_slot_with_another_ranks_buffer_is_refused() {
    let b = |n: u64| BufferIxWire(n);
    let ranks = Ranks {
        homes: [
            (b(0), [0].into()),
            (b(1), [1].into()),
            (b(2), [0, 1].into()),
        ]
        .into(),
        whole: BTreeSet::new(),
        made: [b(2)].into(),
        made_by: BTreeMap::new(),
        dealt: BTreeSet::new(),
    };
    let like = coral_kernel_tpu::binaries::ALL[0][0];
    let named = |name| BinaryParam {
        name,
        ..like.params[0]
    };
    let params = [named("x0"), named("x1")];
    let two = Binary {
        params: params.to_vec().leak(),
        ..*like
    };
    assert_eq!(ranks.holds(&two, &[(b(0), 0), (b(1), 0)]), Ok(()));
    let said = ranks.holds(&two, &[(b(1), 0), (b(0), 0)]);
    assert_eq!(said, Err("x0: buffer 1 is rank 1's".into()));
    let said = ranks.holds(&two, &[(b(0), 0), (b(2), 0)]);
    let said = said.expect_err("a result on two chips");
    assert!(said.starts_with("x1: a program wrote"), "{said}");
    let once = Binary {
        params: vec![named("x")].leak(),
        ..*like
    };
    assert_eq!(ranks.holds(&once, &[(b(2), 0)]), Ok(()));
    // The first of two results alone is every chip's.
    assert_eq!(ranks.holds(&two, &[(b(2), 0)]), Ok(()));
    let own = |places: &[At]| dealt(&two, places);
    assert_eq!(own(&[(b(2), 0), (b(2), 64)]), [b(2)].into());
    assert_eq!(own(&[(b(2), 64), (b(2), 0)]), BTreeSet::new());
    assert_eq!(own(&[(b(2), 0), (b(2), 0)]), BTreeSet::new());
    let pooled = Ranks {
        dealt: [b(2)].into(),
        ..ranks
    };
    let second = (ProgramPlaceWire::OnChip(1), RANKS);
    assert_eq!(pooled.of_slot("x1", b(2)), second);
    assert_eq!(pooled.of_slot("x1", b(1)), (ProgramPlaceWire::OnChip(1), 1));
}
