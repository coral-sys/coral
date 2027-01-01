//! **The start's check of a program's data, asked of DeepSeek-V4's one unit** on the mesh
//! (`coral_backend_compiled_fit::plans`): each launch against the data of its program, which are
//! laid here by the plan (`support/v4_data.rs`), since no program is written yet. So a yes says
//! that the contracts and the launches of the unit leave room for a program whose data a start
//! takes, and what those data are; it says nothing of a program.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "support/v4_data.rs"]
mod v4_data;
#[path = "support/v4_eight_stand_ins.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod v4_eight_stand_ins;
#[path = "support/v4_mesh_plans.rs"]
mod v4_mesh_plans;

use coral_backend_compiled::start_check::program_refusal;
use coral_backend_compiled_fit::sent_back::check_none_sent_back;
use coral_backend_compiled_fit::ProgramMisfit;
use coral_backend_compiled_fit::named::check_copies_named;
use coral_backend_compiled_fit::plans::{check_moves, check_plans, is_cut_inside};
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::program::ProgramWire;
use coral_planner_lm::plan::Plans;
use coral_test_plans::read::checked;
use std::time::Instant;
use v4_data::{data_of, lay};
use v4_mesh_plans::{built, model, Of};

/// Tells the weights of each program that only hands them on as whole numbers, as the emitter does:
/// a chip can change the smallest floats on the way.
fn hand_on(p: &Plans, d: &DeploymentData, all: &mut [ProgramWire]) {
    let mut last = None;
    loop {
        let programs: Vec<&ProgramWire> = all.iter().collect();
        let Err(e) = check_moves(d, &programs) else {
            return;
        };
        if !matches!(e.why, ProgramMisfit::FloatsMoved) || last == Some((e.plan, e.unit)) {
            return;
        }
        last = Some((e.plan, e.unit));
        let k = d.plans[e.plan].units[e.unit].contract.0 as usize;
        let digest = &d.contracts[k].events[0].launches[0].digest;
        let w = all.iter_mut().find(|w| w.text_sha256[..] == digest[..]);
        let w = w.expect("its program");
        println!("DATA of plan {} unit {} are whole numbers", e.plan, e.unit);
        *w = data_of(p, d, (e.plan, e.unit), w.text_sha256, false).expect("as before");
    }
}

/// What a start says of the data of all programs of the plans, in words: none if it takes them.
fn refused(of: Of) -> Vec<String> {
    let p = built(&model(of.whole), of);
    let mut d = checked(&p.deployment);
    let (mut all, mut said) = lay(&p, &mut d);
    hand_on(&p, &d, &mut all);
    let programs: Vec<&ProgramWire> = all.iter().collect();
    let arrays = |w: &ProgramWire| (w.takes.len(), w.gives.len());
    println!(
        "DATA of {} programs, arrays taken and given {:?}",
        all.len(),
        all.iter().map(arrays).collect::<Vec<_>>()
    );
    said.extend(all.iter().filter_map(program_refusal));
    let from = Instant::now();
    let fits = check_plans(&d, &programs);
    println!("FITS {fits:?} in {:?}", from.elapsed());
    if let Err(why) = fits {
        let unit = &d.plans[why.plan].units[why.unit];
        let c = &d.contracts[unit.contract.0 as usize];
        let mut ops: Vec<&str> = c
            .body
            .iter()
            .map(|b| &*d.policy.ops[b.op as usize].id)
            .collect();
        ops.dedup();
        ops.truncate(12);
        said.push(format!(
            "plan {} unit {}: {:?}, {ops:?}",
            why.plan, why.unit, why.why
        ));
    }
    println!("CUT {}", is_cut_inside(&programs));
    if is_cut_inside(&programs) {
        said.push("a value is cut over the chips inside a program".into());
    }
    // What a program copies lies inside what its event names, and no plan sends a page back.
    let from = Instant::now();
    let named = check_copies_named(&d, &programs);
    println!("NAMED {:?} in {:?}", named.as_ref().err(), from.elapsed());
    if let Err(why) = named {
        said.push(format!(
            "plan {} unit {}: {:?}",
            why.plan, why.unit, why.why
        ));
    }
    if !check_none_sent_back(&d) {
        said.push("a plan sends a page back from the host".into());
    }
    if let Err(why) = check_moves(&d, &programs) {
        said.push(format!(
            "plan {} unit {}: {:?}",
            why.plan, why.unit, why.why
        ));
    }
    said
}

fn takes(of: Of) {
    let said = refused(of);
    for s in &said {
        println!("STOP {s}");
    }
    assert!(said.is_empty(), "{} refusals", said.len());
}

#[test]
fn a_start_takes_the_data_of_a_unit_an_operator() {
    takes(Of {
        whole: false,
        merged: false,
    });
}

#[test]
fn a_start_takes_the_data_of_the_one_unit() {
    takes(Of {
        whole: false,
        merged: true,
    });
}

#[test]
#[ignore = "all 43 layers: minutes"]
fn a_start_takes_the_data_of_all_layers() {
    takes(Of {
        whole: true,
        merged: true,
    });
}
