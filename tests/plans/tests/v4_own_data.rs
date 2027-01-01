//! **What a start asks of the data of DeepSeek-V4's own programs**, over the target's own plans
//! (`std/devices/tpu`, `check_data` and `check_texts`): each launch against what the program that
//! the emitter writes for it takes and gives, read from the first lines of its text. Here the data
//! are the programs' own, where `v4_start_data.rs` lays them by the plan; so a yes says that a
//! start takes these programs for these plans. One layer of each kind, and all 43 behind
//! `--ignored`.
//!
//! Planted: the launch of each step is handed chip 4's store where the program takes chip 3's, and
//! the other way. The plan verifier says yes to that, since it speaks of no chip's buffers in a
//! launch.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_backend_compiled::start_check::program_refusal;
use coral_backend_compiled_fit::named::check_copies_named;
use coral_backend_compiled_fit::plans::{check_moves, check_plans, is_cut_inside};
use coral_lowering_stablehlo::calls::{pinned, Generation};
use coral_lowering_stablehlo::emit;
use coral_lowering_stablehlo::head::program_of;
use coral_lowering_stablehlo::layout::{BufferArrays, MeshShape};
use coral_plan_program_head::check_head;
use coral_plan_schema::data::{ArgWire, DeploymentWire};
use coral_plan_schema::program::{ElementWire, ProgramPlaceWire, ProgramTakesWire, ProgramWire};
use coral_tcb::digest::sha256;
use coral_test_plans::read::checked;
use coral_test_plans::v4_slice::{cut, SliceForm};
use std::time::Instant;

#[allow(dead_code, reason = "the walk asks more of it")]
#[path = "support/v4_arrays.rs"]
mod v4_arrays;
#[path = "support/v4_programs.rs"]
mod v4_programs;
use v4_programs::{own_programs, OwnPrograms};

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// The plans with each program's launch under the digest of its own text, and the programs' data,
/// one for each unit that launches one.
fn with_own_texts(p: OwnPrograms) -> (DeploymentWire, Vec<ProgramWire>) {
    let calls = pinned(Generation::V6e);
    let (mut d, mut all) = (p.deployment, vec![]);
    for unit in &p.units {
        let given = BufferArrays {
            arrays: unit.given.clone(),
        };
        let (plan, at, mesh) = (unit.plan as u64, unit.unit as u64, MeshShape { chips: 8 });
        let made = emit(&d, plan, at, &given, mesh, &calls);
        let text = made.unwrap_or_else(|e| panic!("no text: {e:?}")).text();
        let digest = sha256(&text);
        let said = String::from_utf8(text.clone()).expect("a text is UTF-8");
        let wire = program_of(&said, digest).expect("its own head");
        assert!(check_head(&text, &wire), "the start reads another head");
        let c = d.plans[unit.plan].units[unit.unit].contract.0 as usize;
        for l in d.contracts[c]
            .events
            .iter_mut()
            .flat_map(|e| &mut e.launches)
        {
            l.digest = digest.to_vec();
        }
        println!(
            "OWN {} rows, unit {}: {} taken, {} given",
            unit.rows,
            unit.unit,
            wire.takes.len(),
            wire.gives.len()
        );
        all.push(wire);
    }
    (d, all)
}

/// What a start has against the programs of the plans, each question that it asks.
fn against(d: &DeploymentWire, all: &[ProgramWire]) -> Vec<String> {
    let (d, programs) = (checked(d), all.iter().collect::<Vec<_>>());
    let mut said: Vec<String> = all.iter().filter_map(program_refusal).collect();
    if is_cut_inside(&programs) {
        said.push("a value is cut over the chips inside a program".into());
    }
    let asks = [
        ("moves", check_moves(&d, &programs).err()),
        ("fits", check_plans(&d, &programs).err()),
        ("copies", check_copies_named(&d, &programs).err()),
    ];
    for (what, why) in asks {
        if let Some(e) = why {
            said.push(format!(
                "{what}: plan {} unit {}: {:?}",
                e.plan, e.unit, e.why
            ));
        }
    }
    said
}

/// `d` where the launch of `wire`'s program is handed a store of chip 3 and the same one of chip 4
/// the other way round: the first store that it has. The words that a chip keeps for the next step,
/// 64-bit, are no store: all chips write one value there and nobody reads any but chip 0's, so
/// exchanging two of them is no fault, and a start takes it.
fn exchanged(d: &DeploymentWire, wire: &ProgramWire) -> Option<DeploymentWire> {
    let on = ProgramPlaceWire::OnChip;
    let is_store = |t: &ProgramTakesWire| t.donated && t.array.element != ElementWire::I64;
    let at = (wire.takes.iter()).position(|t| is_store(t) && t.array.place == on(3))?;
    let (one, other) = (&wire.takes[at], &wire.takes[at + 1]);
    assert_eq!((other.array.place, other.donated), (on(4), true));
    assert_eq!(one.array.shape, other.array.shape);
    let mut d = d.clone();
    let launches = d.contracts.iter_mut().flat_map(|c| &mut c.events);
    for l in launches.flat_map(|e| &mut e.launches) {
        if l.digest == wire.text_sha256 {
            let (a, b) = (one.slot as usize, other.slot as usize);
            assert!(matches!(
                (&l.args[a], &l.args[b]),
                (ArgWire::Ptr { .. }, ArgWire::Ptr { .. })
            ));
            l.args.swap(a, b);
        }
    }
    Some(d)
}

/// A start takes the programs of these plans, and none with two chips' arrays exchanged.
fn takes(config: &str) {
    let from = Instant::now();
    let (d, all) = with_own_texts(own_programs(config));
    println!("OWN {:.0} s: the texts", from.elapsed().as_secs_f64());
    let said = against(&d, &all);
    for why in &said {
        println!("STOP {why}");
    }
    println!(
        "OWN {:.0} s: {} refusals",
        from.elapsed().as_secs_f64(),
        said.len()
    );
    let mut planted = vec![];
    for wire in &all {
        if let Some(wrong) = exchanged(&d, wire) {
            let said = against(&wrong, &all);
            println!("PLANTED chips 3 and 4 exchanged: {said:?}");
            planted.push(!said.is_empty());
        }
    }
    assert_eq!(said, Vec::<String>::new());
    // The head has no store.
    assert_eq!(planted, [true, true], "one for each step");
}

#[test]
fn a_start_takes_the_programs_of_one_layer_of_each_kind() {
    takes(&cut(SliceForm::AsStored).expect("the published file"));
}

#[test]
#[ignore = "all 43 layers: minutes, by hand"]
fn a_start_takes_the_programs_of_all_layers() {
    takes(FLASH);
}
