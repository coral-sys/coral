//! **Faults in one array of a program's data**: a shape, a place, a slot or an argument that is
//! otherwise than the launch gives it. Each says whether the program had such an array.
use super::rank;
use coral_backend_compiled::start_check::program_refusal;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramResultWire, ProgramTakesWire, ProgramWire};

/// The first new result that is rows of numbers.
fn new_rows(p: &mut ProgramWire) -> Option<&mut [u64]> {
    for g in &mut p.gives {
        if matches!(g.into, ProgramResultWire::Fresh(_)) && g.array.shape.len() == 2 {
            return Some(&mut g.array.shape);
        }
    }
    None
}

/// Gives one row less, and says so.
pub fn one_row_less(p: &mut ProgramWire) -> bool {
    let Some(rows) = new_rows(p) else {
        return false;
    };
    rows[0] -= 1;
    true
}

/// Gives twice as many rows of half the width, and says so.
pub fn another_shape(p: &mut ProgramWire) -> bool {
    let Some(rows) = new_rows(p) else {
        return false;
    };
    if rows[1] % 2 != 0 {
        return false;
    }
    rows[0] *= 2;
    rows[1] /= 2;
    true
}

/// Exchanges the slots of the only two lists of numbers that a program reads: those of an
/// attention, the lengths of the requests and their first rows.
pub fn exchange_lists(p: &mut ProgramWire) -> bool {
    let lists: Vec<usize> = (0..p.takes.len())
        .filter(|i| rank(&p.takes[*i]) == 1)
        .collect();
    let [one, two] = lists[..] else { return false };
    let slot = p.takes[one].slot;
    p.takes[one].slot = p.takes[two].slot;
    p.takes[two].slot = slot;
    true
}

/// Says of a new result that it comes back in place of an argument that is the same array.
pub fn new_as_in_place(p: &mut ProgramWire) -> bool {
    for g in &mut p.gives {
        if !matches!(g.into, ProgramResultWire::Fresh(_)) {
            continue;
        }
        for (at, t) in (0u32..).zip(&mut p.takes) {
            if !t.donated && t.array == g.array {
                g.into = ProgramResultWire::InPlace(at);
                t.donated = true;
                return program_refusal(p).is_none();
            }
        }
    }
    false
}

/// An argument of a step's rows, which another program gave.
fn step_rows(p: &mut ProgramWire) -> Option<&mut ProgramTakesWire> {
    for t in &mut p.takes {
        if !t.donated && rank(t) == 2 && matches!(t.array.shape[0], 32 | 512) {
            return Some(t);
        }
    }
    None
}

/// Lays such an argument otherwise.
pub fn lie_otherwise(p: &mut ProgramWire) -> bool {
    let parts = p.mesh;
    let Some(t) = step_rows(p) else { return false };
    t.array.place = match t.array.place {
        ProgramPlaceWire::Whole => ProgramPlaceWire::Cut { axis: 0, parts },
        _ => ProgramPlaceWire::Whole,
    };
    true
}

/// Lays such an argument on one chip. That makes the plan one over ranks, and no program of this
/// one has that form.
///
/// On a mesh of one chip that is where a whole array lies too, and no fault.
pub fn one_on_a_chip(p: &mut ProgramWire) -> bool {
    if p.mesh == 1 {
        return false;
    }
    let Some(t) = step_rows(p) else { return false };
    t.array.place = ProgramPlaceWire::OnChip(0);
    true
}

/// Leaves out the last argument, if it is only read.
pub fn leave_out_the_last(p: &mut ProgramWire) -> bool {
    match p.takes.pop() {
        Some(last) => !last.donated,
        None => false,
    }
}
