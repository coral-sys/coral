//! What a step writes of the state: as the contracts of the plans say it ([`modeled`]), and as the
//! kernel does it on the device ([`stored`]).
use crate::{model_at, Three};
use coral_simulated_driver::device::{DeviceMem, OutOfRange};
use coral_plan_ir::data::{DeploymentData, UnitData, ViewData};
use rwkv7_run::plans_with;
use rwkv7_run::served::Tiny;
use std::cell::Cell;

/// The key's group of a value of the step before the row's own (`rwkv7_kernels::contract`).
pub const BEFORE: i64 = -3;

/// The bytes of the state of one request, for a model that reads so many steps back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Modeled {
    /// What a step writes.
    pub written: i64,
    /// What of it is new: one value.
    pub new: i64,
    /// What is kept from step to step.
    pub kept: i64,
}

/// The units of `d` that read the state of the step before, each by its plan and its place there.
pub fn readers(d: &DeploymentData) -> Vec<(usize, usize)> {
    let reads = |u: &UnitData| {
        u.binding
            .inputs
            .first()
            .is_some_and(|t| t.group.words.is_empty() && t.group.linear.constant == BEFORE)
    };
    let units = d
        .plans
        .iter()
        .enumerate()
        .flat_map(|(p, plan)| (0..plan.units.len()).map(move |u| (p, u)));
    units
        .filter(|(p, u)| reads(&d.plans[*p].units[*u]))
        .collect()
}

/// The bytes of a view for each of its rows.
fn bytes_a_row(v: &ViewData) -> i64 {
    v.bounds[1].constant
        * v.bounds[2].constant
        * v.cells.iter().map(|c| c.width as i64).sum::<i64>()
}

/// The numbers for `back` steps back, read off the contracts of the plans.
///
/// # Panics
/// Where the model or its plans are refused, or two plans say other numbers.
pub fn modeled(back: u64) -> Modeled {
    let m = model_at(back).unwrap_or_else(|e| panic!("the model: {e}"));
    let d = plans_with(&m, Three::catalog, 3)
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .deployment;
    let of = |(p, u): (usize, usize)| {
        let c = &d.contracts[d.plans[p].units[u].contract.0 as usize];
        // The state's place is the one that a word of the record says. The kernel's second input is
        // the row, of one value's numbers.
        let state = c.events[0]
            .writes
            .iter()
            .filter(|w| !w.cells[0].offset.words.is_empty());
        let new = 4 * c.inputs[1].view.bounds[2].constant;
        Modeled {
            written: state.map(bytes_a_row).sum(),
            new,
            kept: m.regions[0].cell_bytes as i64,
        }
    };
    let mut all: Vec<Modeled> = readers(&d).into_iter().map(of).collect();
    all.dedup();
    assert_eq!(all.len(), 1, "{all:?}");
    all[0]
}

thread_local! {
    static MEASURES: Cell<bool> = const { Cell::new(false) };
    static STORED: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// Whether the kernel is measured from here on, at each launch. The bytes of the state that it
/// stored since the last call, and for how many rows.
pub fn stored(on: bool) -> (usize, usize) {
    MEASURES.set(on);
    STORED.take()
}

/// **Measures one launch**, if asked: `run` is the kernel with that launch's own arguments. The
/// states of the rows are filled with numbers that are all different, the kernel runs, and each
/// number that has changed was stored. Twice, with other numbers, so that one which is stored as it
/// was by chance is seen too. Then all is put back, and the launch itself runs after this.
/// `(store, has, bytes)`: the store, the words that say whether a row has a state, and the bytes of
/// a state; `units`: those of the rows; `rows`: all rows, padding too.
pub(crate) fn measure(
    run: impl Fn(&mut DeviceMem) -> Result<(), OutOfRange>,
    mem: &mut DeviceMem,
    (store, has, bytes): (u64, u64, u64),
    units: &[u64],
    rows: usize,
) -> Result<(), OutOfRange> {
    if !MEASURES.get() {
        return Ok(());
    }
    let places: Vec<u64> = units.iter().map(|u| store + u * bytes).collect();
    let had = mem.read(has, 4 * rows)?;
    let were = places
        .iter()
        .map(|at| mem.read(*at, bytes as usize))
        .collect::<Result<Vec<_>, _>>()?;
    let numbers = bytes as usize / 4;
    let mut changed = vec![false; numbers * places.len()];
    for times in [1.0, 3.0] {
        let marks: Vec<u8> = (0..numbers)
            .flat_map(|i| (times * (i as f32 + 1.5)).to_le_bytes())
            .collect();
        for at in &places {
            mem.write(*at, &marks)?;
        }
        mem.write(has, &1u32.to_le_bytes().repeat(rows))?;
        run(mem)?;
        for (at, changed) in places.iter().zip(changed.chunks_mut(numbers)) {
            let now = mem.read(*at, bytes as usize)?;
            for ((new, old), changed) in now.chunks_exact(4).zip(marks.chunks_exact(4)).zip(changed)
            {
                *changed |= new != old;
            }
        }
    }
    for (at, was) in places.iter().zip(&were) {
        mem.write(*at, was)?;
    }
    mem.write(has, &had)?;
    let (all, of) = STORED.get();
    STORED.set((
        all + 4 * changed.iter().filter(|c| **c).count(),
        of + places.len(),
    ));
    Ok(())
}
