//! **The example text of the emitter is what the emitter writes**:
//! `std/lowerings/stablehlo/texts/llama_gate_32_rows.mlir`, the gate of Llama 3.1 8B's layers over
//! eight chips in a step of 32 rows. It is emitted here from the plan's own units and held against
//! the file, byte for byte.
//!
//! After a change of the emitter: `CORAL_WRITE_EXAMPLE=1 cargo test -p coral-test-plans --test mesh
//! example_text` writes the file anew.
use crate::facts::{place, program, Read};
use crate::plans::{PLANS, RANKS};
use coral_lowering_stablehlo::calls::plain;
use coral_lowering_stablehlo::emit;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_plan_schema::data::LaunchWire;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire};
use coral_planner_lm::plan::Plans;
use std::collections::BTreeSet;
use std::path::Path;

/// The program, the contract `all_gate` at 32 rows, and its file.
const PROGRAM: &str = "all8_gate_w1792_r32_bf16";
const FILE: &str = "../../std/lowerings/stablehlo/texts/llama_gate_32_rows.mlir";
/// A layer has one gate.
const LAYERS: usize = 32;
const WRITE: &str = "CORAL_WRITE_EXAMPLE";

/// The arrays under a launch's pointers: each on the chip of the rank whose slot it has, as the
/// bits of bf16 numbers.
fn arrays(launch: &LaunchWire) -> BufferArrays {
    let known = program(launch).expect("a program whose slots are known");
    let slots = launch.args.iter().zip(&known.args);
    let arrays = slots.map(|(a, (name, array, rank))| {
        let (buffer, offset) = place(a).expect("a buffer");
        assert_eq!(array.element, "ui16", "{name}");
        let rank = rank.unwrap_or_else(|| panic!("{name}: a slot of one rank"));
        ArrayAt {
            buffer,
            offset,
            array: ProgramArrayWire {
                element: ElementWire::U16,
                shape: array.shape.clone(),
                place: ProgramPlaceWire::OnChip(rank as u32),
            },
        }
    });
    BufferArrays {
        arrays: arrays.collect(),
    }
}

/// The texts of `entry` in these plans, and of how many units.
fn texts(p: &Plans, entry: &str) -> (BTreeSet<String>, usize) {
    let mesh = MeshShape {
        chips: RANKS as u64,
    };
    let (mut texts, mut units) = (BTreeSet::new(), 0);
    for plan in 0..p.deployment.plans.len() {
        let read = Read::of(p, plan);
        for unit in 0..read.plan.units.len() {
            let events = &read.contract(unit).events;
            let mut launches = events.iter().flat_map(|e| &e.launches);
            let ours = |l: &&LaunchWire| program(l).is_some_and(|k| k.entry == entry);
            let Some(launch) = launches.find(ours) else {
                continue;
            };
            let arrays = arrays(launch);
            let made = emit(
                &p.deployment,
                plan as u64,
                unit as u64,
                &arrays,
                mesh,
                &plain(),
            );
            let text = made.unwrap_or_else(|why| panic!("{why:?}")).text();
            texts.insert(String::from_utf8(text).expect("a text is UTF-8"));
            units += 1;
        }
    }
    (texts, units)
}

/// The first line in which two texts differ, from 1; the end of a text counts as one.
fn first_difference(file: &str, text: &str) -> Option<usize> {
    if file == text {
        return None;
    }
    let (mut a, mut b) = (file.split('\n'), text.split('\n'));
    (1..).find(|_| {
        let (a, b) = (a.next(), b.next());
        a != b || a.is_none()
    })
}

#[test]
fn it_is_the_text_of_every_layer() {
    let (texts, units) = texts(&PLANS, PROGRAM);
    assert_eq!(units, LAYERS, "units that launch {PROGRAM}");
    assert_eq!(texts.len(), 1, "the layers have one text");
    let text = texts.first().expect("one");
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join(FILE);
    if std::env::var_os(WRITE).is_some() {
        std::fs::write(&file, text).expect("the example is written");
    }
    let has = std::fs::read_to_string(&file).unwrap_or_default();
    if let Some(line) = first_difference(&has, text) {
        panic!("{FILE} is not what the emitter writes, from line {line} on. If the emitter is right, write it anew: {WRITE}=1 cargo test -p coral-test-plans --test mesh example_text");
    }
    // The comparison sees one other byte, a line less and a line more.
    let other = text.replacen("multiply", "maximum", 1);
    assert!(first_difference(&other, text).is_some());
    assert_eq!(first_difference("", text), Some(1));
    assert!(first_difference(text.trim_end(), text).is_some());
    assert!(first_difference(&format!("{text}\n"), text).is_some());
}

/// A program that no plan launches gives nothing to compare, and that is no agreement: the count of
/// units is asked first.
#[test]
fn a_program_that_is_not_launched_has_no_text() {
    let (texts, units) = texts(&PLANS, "all8_gate_w1_r32_bf16");
    assert_eq!((texts.len(), units), (0, 0));
}
