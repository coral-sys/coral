//! **Gemma 3 27B on the mesh, as far as a start goes without chips**: the plans of the target
//! `tpu-gemma3`, all 62 layers in one program a step, through the plan verifier, the check of each
//! program's data against its launches, and the memory of each chip. No chip is opened and no text
//! is read: that a program does what its contract says is not asked here.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_backend_compiled_fit::plans::{check_moves, check_plans};
use coral_gemma3_tpu::{served_plans, tpu_gemma3, PAGES};
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::program::ProgramWire;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_server_startup::{check_chips, Application, BootConfig, Card, Options, WorldConfig};
use coral_tcb::digest::sha256;
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::checked;
use std::collections::BTreeMap;

/// The programs with data that the plans of `d` launch, by the digests of their texts.
fn programs(
    d: &DeploymentWire,
    data: fn(&[u8; 32]) -> Option<ProgramWire>,
) -> BTreeMap<[u8; 32], ProgramWire> {
    let units = d.plans.iter().flat_map(|p| &p.units);
    let events = units.flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let digests = events.flat_map(|e| &e.launches).map(|l| &l.digest[..]);
    let texts = digests.map(|digest| <[u8; 32]>::try_from(digest).expect("a digest"));
    texts.filter_map(|t| Some((t, data(&t)?))).collect()
}

/// **A start takes the plans of the target with its 16 programs**: the plan verifier with the
/// mesh's own table of kernels, the data of every program against each launch of it, and the
/// fullest chip, with as many steps under way as the target has. Planted: any one of the 16 whose
/// data the table has not.
#[test]
fn a_start_without_chips_takes_the_plans_of_all_layers() -> Result<(), String> {
    let target = tpu_gemma3();
    let options = Options::default();
    let sizing = target.sizing(TWENTY_SEVEN_B.as_bytes(), &options, None)?;
    let at = sizing.placement(PAGES[0], false)?;
    assert_eq!(at.pages, PAGES);
    let read = config(TWENTY_SEVEN_B).expect("a config");
    let p = served_plans(read, &sizing.model, &sizing.catalog, &at)?;
    let uses = p.uses()?;

    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let data = model_of(sizing.model.reference.data.clone());
    let verdict = verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&data, &d, &origins);
    verdict.map_err(|e| format!("the plan verifier: {e:?}"))?;

    let chips = target.card.chips.expect("the mesh has chips");
    let all = programs(&p.deployment, chips.program);
    assert_eq!(all.len(), 16, "the programs of the set");
    let fit = |without: Option<&[u8; 32]>| {
        let own = all.iter().filter(|(text, _)| Some(*text) != without);
        let refs: Vec<&ProgramWire> = own.map(|(_, program)| program).collect();
        check_moves(&d, &refs)
            .and_then(|()| check_plans(&d, &refs))
            .map_err(|e| format!("plan {} unit {}: {:?}", e.plan, e.unit, e.why))
    };
    println!("{} launches fit their programs", fit(None)?);
    for text in all.keys() {
        let why = fit(Some(text)).expect_err("a launch without its program's data");
        assert!(why.ends_with("NoProgram"), "{why}");
    }

    let frames = p.deployment.plans.iter().map(|q| &q.frame.params);
    let most = frames.max_by_key(|params| params.len()).expect("a plan");
    let most: Vec<i64> = most.iter().map(|range| range.1).collect();
    let batches = target.config.world.max_in_flight_batches;
    let fixed = (target.card.root.constants)();
    let held = check_chips(&p.deployment, &uses, &most, 1, &chips, batches, &fixed)?.join("; ");
    println!("{held}");
    assert!(held.contains("the fullest of 8: "), "{held}");
    Ok(())
}

/// **The plans of a start are the same with one step under way and with two**: only the pages that
/// the window's store keeps free follow from that number. They are told by the digest under which
/// the check of the programs' texts names the plans that it asked (`support/pinned_set.rs`).
#[test]
fn the_plans_do_not_follow_from_the_steps_under_way() -> Result<(), String> {
    let digest = |batches: u32, kept: u32| -> Result<String, String> {
        let target = Application {
            card: Card {
                several_beside_a_window: true,
                ..tpu_gemma3().card
            },
            config: BootConfig {
                world: WorldConfig {
                    max_in_flight_batches: batches,
                    window_kept_pages: Some(kept),
                    ..tpu_gemma3().config.world
                },
                ..tpu_gemma3().config
            },
            ..tpu_gemma3()
        };
        let options = Options::default();
        let sizing = target.sizing(TWENTY_SEVEN_B.as_bytes(), &options, None)?;
        let (_, planned) = sizing.sized(&[])?;
        let all = sha256(format!("{:?}", planned.deployment).as_bytes());
        Ok(all.iter().map(|b| format!("{b:02x}")).collect())
    };
    let (one, two) = (digest(1, 760)?, digest(2, 744)?);
    println!("PLANS with one step under way {one}, with two {two}");
    assert_eq!(one, two);
    Ok(())
}
