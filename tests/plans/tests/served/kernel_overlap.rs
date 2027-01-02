//! **What a kernel writes lies on nothing else that it is given**, on the plans of Qwen3.6 on one
//! H100: by the lengths that the kernel's declaration states, and those are not short of what it
//! reads and writes itself. A kernel that works in place says so by naming one buffer for two
//! arguments, and is taken. Each is asked once of a kernel with plain arguments and once of one
//! that gets them as fields of structs passed by value.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_kernel_declarations::kernel_of;
use coral_device_h100::H100Kernels;
use coral_plan_ir::data::{
    ArgData, ContractData, DeploymentData, EventData, LaunchData, PlanData, ViewData,
};
use coral_plan_ir::ids::{ContractIx, PlanIx, UnitIx};
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_devices::declared::{
    buffers_meet, check_lengths_kept, DeclarationCheck, DeclaredVerdict,
};
use coral_plan_analysis::contract_check::{check_contract, SHARED_STORAGE};
use coral_plan_devices::launch_args::check_args;
use coral_plan_verifier::from_wire::origins_of;
use coral_qwen36_h100::H100_QWEN36;
use coral_test_plans::libraries::H100LmLibrary;
use coral_test_plans::wrong_launches::{builds, Build};
use std::collections::BTreeSet;
use std::sync::Arc;

use crate::served_plans::{served, ServedPlans};

/// A kernel, whether its pointers are fields of structs, the two that are one buffer, and a table
/// that it only reads.
struct Case {
    name: &'static str,
    packed: bool,
    in_place: [&'static str; 2],
    read: &'static str,
}

const CASES: [Case; 2] = [
    Case {
        name: "gated_delta_step",
        packed: false,
        in_place: ["h0", "ht"],
        read: "ssm_state_indices",
    },
    Case {
        name: "gated_delta_prompt",
        packed: true,
        in_place: ["g_init_state.ptr", "g_state.ptr"],
        read: "cu_seqlens.ptr",
    },
];

fn buffers(vs: &[ViewData]) -> BTreeSet<u64> {
    vs.iter()
        .flat_map(|v| v.cells.iter().chain(&v.write_units))
        .map(|c| c.buffer.0)
        .collect()
}

/// The buffer that `l`, a launch of `b`, has at the parameter `name`.
fn given(b: &Build, l: &LaunchData, name: &str) -> Option<u64> {
    match l.args.get(b.params.iter().position(|p| *p == name)?)? {
        ArgData::Ptr { buffer, .. } => Some(buffer.0),
        _ => None,
    }
}

/// The launch of `k` that has the arguments of `case`, with its event: the buffer that it works on
/// in place and the table.
fn found<'a>(
    known: &[Build],
    k: &'a ContractData,
    case: &Case,
) -> Option<(&'a EventData, u64, u64)> {
    let launches = k
        .events
        .iter()
        .flat_map(|e| e.launches.iter().map(move |l| (e, l)));
    launches.into_iter().find_map(|(e, l)| {
        let b = known.iter().find(|b| b.digest == l.digest)?;
        let [old, new] = case.in_place.map(|name| given(b, l, name));
        (old == new).then_some((e, old?, given(b, l, case.read)?))
    })
}

/// What a start asks of contract `c` of `d` as unit `u` of plan `p` runs it.
type Asked = (DeclaredVerdict, Result<(), Box<Refusal>>);

fn asked(d: &DeploymentData, origins: &[Option<OriginData>], (p, u, c): (u64, u64, u64)) -> Asked {
    let declared = DeclarationCheck::<H100LmLibrary<H100Kernels>>::of(d, origins)
        .contract_verdict(PlanIx(p), ContractIx(c));
    let mut steps: u64 = 0;
    let alone = match check_contract(d, PlanIx(p), UnitIx(u), &mut steps) {
        Err(e) => Err(Box::new(e)),
        Ok(()) => {
            let plan = &d.plans[p as usize];
            let k = plan.units[u as usize].contract;
            let site = Site {
                plan: Some(p),
                unit: Some(UnitIx(u)),
                contract: Some(k),
                ..Site::none()
            };
            check_args(
                &d.devices,
                &plan.frame,
                &d.contracts[k.0 as usize],
                site,
                &mut steps,
            )
            .map_err(Box::new)
        }
    };
    (declared, alone)
}

fn qwen36() -> Result<Arc<ServedPlans>, String> {
    served(|t| t.name == H100_QWEN36.name)?
        .pop()
        .ok_or_else(|| "no such target".to_string())
}

/// The state that a request starts from and the one that it leaves are one buffer, by the kernel's
/// own declaration: taken. The table of rows put on that buffer, which the kernel writes, is
/// refused for that reason: by the kernel's own buffers, and by the plan's.
#[test]
fn a_table_on_what_the_kernel_writes_is_refused_and_work_in_place_is_not() -> Result<(), String> {
    use coral_kernel_h100::{binaries::code, launch_digests::LAUNCH_DIGESTS};
    let plans = qwen36()?;
    let (origins, mut deployment) = (
        origins_of(plans.built.origins.clone()),
        plans.deployment.clone(),
    );
    let known = builds(code::ALL, LAUNCH_DIGESTS);
    for case in CASES {
        let named = |c: u64| {
            origins[c as usize]
                .as_ref()
                .is_some_and(|o| o.name == case.name)
        };
        let units = (0u64..).zip(&deployment.plans).flat_map(|(p, plan)| {
            (0u64..)
                .zip(&plan.units)
                .map(move |(u, unit)| (p, u, unit.contract.0))
                .collect::<Vec<_>>()
        });
        let at = units
            .into_iter()
            .find(|(_, _, c)| named(*c))
            .ok_or(case.name)?;
        let own = &deployment.contracts[at.2 as usize];
        let (e, state, table) =
            found(&known, own, &case).ok_or("no launch with these arguments")?;
        for name in case.in_place.iter().chain([&case.read]) {
            assert_eq!(
                name.contains('.'),
                case.packed,
                "{name}: a field's name is its path in the struct"
            );
        }
        let (reads, writes) = (buffers(&e.reads), buffers(&e.writes));
        assert!(
            reads.contains(&state) && writes.contains(&state),
            "{}: works in place",
            case.name
        );
        assert!(
            state != table && !writes.contains(&table),
            "{}: only reads the table",
            case.name
        );
        let right = asked(&deployment, &origins, at);
        assert!(
            matches!(right, (DeclaredVerdict::Declared, Ok(()))),
            "{}: {right:?}",
            case.name
        );

        let of = &mut deployment.plans[at.0 as usize].frame.buffers;
        let store = of[state as usize].clone();
        let old = std::mem::replace(&mut of[table as usize], store);
        let (declared, alone) = asked(&deployment, &origins, at);
        assert_eq!(
            declared,
            DeclaredVerdict::Lacks(buffers_meet()),
            "{}",
            case.name
        );
        let shares = |r: &Refusal| matches!(r, Refusal::Failed { rule: Rule::Contract, cause, .. } if *cause == SHARED_STORAGE);
        assert!(
            alone.as_ref().is_err_and(|r| shares(r)),
            "{}: {alone:?}",
            case.name
        );
        deployment.plans[at.0 as usize].frame.buffers[table as usize] = old;
    }
    Ok(())
}

/// The same two declarations are taken with their own lengths, and with the store or the table one
/// number shorter they are not.
#[test]
fn a_length_one_number_short_is_refused() -> Result<(), String> {
    let known = builds(
        coral_kernel_h100::binaries::code::ALL,
        coral_kernel_h100::launch_digests::LAUNCH_DIGESTS,
    );
    let plans = qwen36()?;
    let origins = origins_of(plans.built.origins.clone());
    for case in CASES {
        let named = |c: u64| origins[c as usize].as_ref().filter(|o| o.name == case.name);
        let of_plan = |p: &PlanData| p.units.iter().find_map(|u| named(u.contract.0));
        let (frame, o) = plans
            .deployment
            .plans
            .iter()
            .find_map(|p| of_plan(p).map(|o| (&p.frame, o)))
            .ok_or(case.name)?;
        let text =
            coral_kernel_h100::declared::declared(&o.name, o.variant, &o.args).and_then(kernel_of);
        let mut x = text.ok_or("no declaration")?;
        assert!(check_lengths_kept(&x, frame, o), "{}", case.name);
        let (_, state, table) =
            found(&known, &x.contract, &case).ok_or("no launch with these arguments")?;
        for b in [state, table] {
            let own = x.roles[b as usize].bytes.ok_or("no told length")?;
            x.roles[b as usize].bytes = Some(own - 4);
            assert!(
                !check_lengths_kept(&x, frame, o),
                "{}, buffer {b} of {own} bytes",
                case.name
            );
            x.roles[b as usize].bytes = Some(own);
        }
    }
    Ok(())
}
