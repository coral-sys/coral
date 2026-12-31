//! Every launch of the real Llama 3.1 8B serving plans on one MI210 and on two is packed once at
//! open, so a record packs none of them again. A launch that the device does not take in a whole
//! record either is refused, by its event and the device's code; one that only reads a parameter,
//! or names a buffer that moves, is left to the records. The session's sides pack, as an engine's
//! do (`Sides::pack_once`), on the CPU backend; no kernel runs. That backend has no collective, so
//! the two-GPU plans' are packed here without their communicator: what is shown of them is that
//! they read no parameter and name no host buffer.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges, UNFIT, UNKNOWN_KERNEL};
use coral_cpu_kernels::TARGET;
use crate::names::device_table::{given, open_table};
use coral_runtime_runner::runner::packed::PackedLaunches;
use coral_runtime_runner::runner::sides::Sides;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AffineData, ArgData, DeploymentData, LaunchData, LinearData, PlanData, VarData,
};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_runtime_plugin::plugin::backend::{Fault, InvocationFrame};
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_contract_scaffold::launch_table;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{block, llama};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const HOST: u64 = 0;
const DEV: u64 = 1;

/// A kernel for each launch of `events`, none of which runs: the device takes no launch of a kernel
/// that it does not have.
fn kernels(events: &[&[LaunchData]]) -> KernelTable {
    let digest = |l: &LaunchData| <[u8; 32]>::try_from(l.digest.as_slice()).expect("a digest");
    let digests: BTreeSet<_> = events.iter().copied().flatten().map(digest).collect();
    let never = |_, _, _: &[KernelArg], _: &mut DeviceMem| Err(OutOfRange);
    KernelTable::new(
        digests
            .into_iter()
            .map(|d| (d, never as CpuKernel))
            .collect(),
    )
    .expect("each digest once")
}

/// The sides of a session on GPUs 1 to `gpus` of a table whose row 0 is the host, with the kernels
/// of `events`.
fn sides(gpus: u64, events: &[&[LaunchData]]) -> Sides<CpuBackend> {
    let opener = |g: u64| {
        let table = kernels(events);
        let ranges = CpuRanges {
            host_first: (1 << 40) + (g << 30),
            host_size: 1 << 20,
            dev_first: (1 << 32) + (g << 24),
            dev_size: 1 << 20,
        };
        AtDevice {
            device_id: g,
            home: 0,
            opener: CpuOpener {
                number: g - 1,
                table,
                ranges,
            },
        }
    };
    let rows: Vec<Option<&str>> = (0..=gpus).map(|r| (r > 0).then_some(TARGET)).collect();
    let o = open_table(&rows, (1..=gpus).map(opener).collect()).expect("opened");
    let g = given(o.session, (o.devs, o.comms, o.hosts), &[], &[]).expect("no memory asked for");
    Sides::new(g.devs, g.sides, g.sealed)
}

/// What the one GPU's side packs of `events`, for buffers at `bases`, where a whole record is
/// `whole`.
fn packed<'p>(
    events: &[&'p [LaunchData]],
    bases: Vec<(u64, u64, u64)>,
    whole: &InvocationFrame,
) -> Result<PackedLaunches<'p, CpuBackend>, (usize, Fault)> {
    sides(1, events).pack_once(0, events, bases, whole)
}

/// `constant`, and the terms `terms`.
fn sum(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn one() -> AffineData {
    sum(1, vec![])
}

/// `constant` and `of` times parameter 0.
fn of_param(constant: i64, of: i64) -> AffineData {
    sum(constant, vec![(of, VarData::Param(ParamIx(0)))])
}

/// Buffer `b`'s address, as an argument.
fn ptr(b: u64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(b),
        offset: one(),
    }
}

/// A kernel's launch on `device` with the one argument `arg`.
fn launch(device: u64, arg: ArgData) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![9; 32],
        grid: vec![one(), one(), one()],
        block: vec![one(), one(), one()],
        peer: None,
        comm: None,
        args: vec![arg],
    }
}

/// A whole record of `p`: made-up places, one a buffer, each on its own device, and every parameter
/// at the top of its range.
fn whole(p: &PlanData) -> InvocationFrame {
    let f = &p.frame;
    let on = |alloc: u64| f.allocs[usize::try_from(alloc).expect("an index")].device;
    let bases = (0..)
        .zip(&f.buffers)
        .map(|(b, x)| (b, on(x.alloc), (1 << 33) + (b << 24)))
        .collect();
    InvocationFrame {
        bases,
        params: (0..).zip(&f.params).map(|(i, p)| (i, p.1)).collect(),
    }
}

/// Packs every launch of every plan of `d` on each of its GPUs, rows 1 to `gpus`; the other rows
/// are hosts. For each plan and each GPU, how many events it launches and how many of them are left
/// to the records. None is refused.
fn pack_all(d: &DeploymentData, gpus: u64) -> Vec<Vec<(usize, usize)>> {
    let each = |(i, p): (usize, &PlanData)| {
        let events: Vec<Vec<LaunchData>> = p
            .units
            .iter()
            .flat_map(|u| &d.contracts[usize::try_from(u.contract.0).expect("an index")].events)
            .filter(|e| {
                e.launches
                    .iter()
                    .all(|l| l.peer.is_none() && (1..=gpus).contains(&l.device))
            })
            .map(|e| {
                e.launches
                    .iter()
                    .cloned()
                    .map(|l| LaunchData { comm: None, ..l })
                    .collect()
            })
            .collect();
        let whole = whole(p);
        let all: Vec<&[LaunchData]> = events.iter().map(Vec::as_slice).collect();
        let mut s = sides(gpus, &all);
        let of_gpu = |g: u64| {
            let here: Vec<&[LaunchData]> = events
                .iter()
                .map(Vec::as_slice)
                .filter(|e| e.iter().any(|l| l.device == g))
                .collect();
            let places: Vec<_> = whole
                .bases
                .iter()
                .copied()
                .filter(|b| (1..=gpus).contains(&b.1))
                .collect();
            let t = s.pack_once(
                usize::try_from(g - 1).expect("an index"),
                &here,
                places,
                &whole,
            );
            let t =
                t.unwrap_or_else(|(e, f)| panic!("plan {i}, GPU {g}: event {e} is refused, {f:?}"));
            assert!(t.same_places(&whole));
            (here.len(), here.len() - t.packed_count())
        };
        (1..=gpus).map(of_gpu).collect()
    };
    d.plans.iter().enumerate().map(each).collect()
}

/// The Llama plans on one GPU and on two: the number of GPUs, the plans, and how many of them
/// serve.
fn llamas() -> [(u64, &'static ReadPlans, usize); 2] {
    [(1, llama::plans(1), 31), (2, llama::plans(2), 33)]
        .map(|(gpus, plans, serving)| (gpus, plans.expect("the plans"), serving))
}

#[test]
fn every_launch_of_the_serving_plans_is_packed_at_open() {
    for (gpus, plans, serving) in llamas() {
        let events = pack_all(&plans.deployment, gpus);
        let serve = events
            .iter()
            .zip(&plans.plans)
            .filter(|(_, p)| matches!(p.role, PlanRole::Serving(_)));
        let serve: Vec<_> = serve.map(|(e, _)| e).collect();
        assert_eq!(serve.len(), serving, "{gpus} GPUs");
        assert!(
            serve.into_iter().flatten().all(|n| n.0 > 300),
            "{gpus} GPUs: {events:?} launch events"
        );
        assert!(
            events.iter().flatten().all(|n| n.1 == 0),
            "{gpus} GPUs: some launch is packed in every record: {events:?}"
        );
    }
}

/// **Each served launch has the block that its kernel's manifest states**, by the manifest that
/// gives the launch's digest: the MI210 refuses another, and the CPU device above knows no
/// kernel's. A library call has no block in its manifest, and 1 by 1 by 1 in the plan.
#[test]
fn every_launch_of_the_serving_plans_has_its_kernels_block() {
    let kernels = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/mi210/kernels"
    ));
    let block = |entry: &str| -> Vec<i64> {
        let text =
            std::fs::read_to_string(kernels.join(format!("gfx90a/manifests/{entry}.manifest")));
        let line = text.ok().and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("block ").map(str::to_string))
        });
        let stated = line.unwrap_or_default();
        let sizes = stated
            .split('x')
            .filter(|n| !n.is_empty())
            .map(|n| n.parse().expect("a size"));
        sizes.chain([1, 1, 1]).take(3).collect()
    };
    let rows = launch_table::table(kernels).expect("the launch table");
    let blocks: BTreeMap<Vec<u8>, Vec<i64>> = rows
        .iter()
        .map(|r| (r.digest.to_vec(), block(&r.entry)))
        .collect();
    for (gpus, plans, _) in llamas() {
        let d = &plans.deployment;
        let launches = d
            .contracts
            .iter()
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.launches);
        let mut large = 0;
        for l in launches.filter(|l| (1..=gpus).contains(&l.device) && l.peer.is_none()) {
            let of: Vec<i64> = l.block.iter().map(|b| b.linear.constant).collect();
            let number = |b: &AffineData| {
                b.words.is_empty() && b.linear.terms.is_empty() && b.linear.stride_terms.is_empty()
            };
            assert!(
                l.block.iter().all(number),
                "kernel {}: a block that is no number",
                l.kernel
            );
            assert_eq!(
                blocks.get(&l.digest),
                Some(&of),
                "{gpus} GPUs, kernel {}",
                l.kernel
            );
            large += usize::from(of[0] > 1);
        }
        assert!(
            large > 100,
            "{gpus} GPUs: {large} launches of a kernel with a block"
        );
    }
}

/// Two launches of a block plan read a parameter of the record. They are left to the records, and
/// none is refused.
#[test]
fn the_block_plans_leave_the_launches_that_read_a_parameter() {
    let events = pack_all(
        &block::plans(block::config(6))
            .expect("the block plans")
            .data,
        1,
    );
    let left: Vec<usize> = events
        .iter()
        .flatten()
        .map(|n| n.1)
        .filter(|n| *n > 0)
        .collect();
    assert_eq!(left, [2], "{events:?}");
}

/// A launch that reads a parameter is left to the record, and another place for one buffer is
/// noticed.
#[test]
fn what_changes_between_records_is_not_kept() {
    let scalar = |value| ArgData::Scalar { value, width: 8 };
    let (fixed, live) = (
        [launch(DEV, scalar(sum(3, vec![])))],
        [launch(DEV, scalar(of_param(3, 1)))],
    );
    let places = vec![(0, DEV, 1 << 33), (1, DEV, 1 << 34)];
    let whole = InvocationFrame {
        bases: places.clone(),
        params: vec![(0, 9)],
    };
    let t = packed(&[&fixed, &live], places.clone(), &whole)
        .expect("both are launches that a record can send");
    assert!(t.packed(0).is_some() && t.packed(1).is_none());
    assert!(t.same_places(&InvocationFrame {
        bases: places.clone(),
        params: vec![]
    }));
    let mut moved = places;
    moved[1].2 += 256;
    assert!(!t.same_places(&InvocationFrame {
        bases: moved,
        params: vec![]
    }));
}

/// What the resolver says of a grid with an empty dimension.
const NO_ITEM: &str = "a dimension of a launch is 0 or too large";

/// The event and the reason of a refusal of event 1, `l`, after one that packs. Parameter 0 is at
/// most 9.
fn refused(l: LaunchData) -> Option<(usize, &'static str)> {
    let (good, bad) = ([launch(DEV, ptr(0))], [l]);
    let bases = vec![(0, DEV, 1 << 33), (1, HOST, 1 << 40), (2, 2, 1 << 34)];
    let whole = InvocationFrame {
        bases: bases.clone(),
        params: vec![(0, 9)],
    };
    packed(&[&good, &bad], bases[..1].to_vec(), &whole)
        .err()
        .map(|(event, f)| (event, f.reason))
}

/// **A launch that the device takes in no record is refused by its event and the cause**, also when
/// it reads a parameter besides.
#[test]
fn a_launch_that_no_record_can_send_is_refused() {
    let good = || launch(DEV, ptr(0));
    assert_eq!(refused(good()), None);
    assert_eq!(
        refused(LaunchData {
            grid: vec![],
            block: vec![],
            ..good()
        }),
        Some((1, UNFIT)),
        "no grid and no block"
    );
    assert_eq!(
        refused(launch(DEV, ptr(1))),
        Some((1, UNFIT)),
        "a pointer to a host buffer"
    );
    assert_eq!(
        refused(launch(DEV, ptr(2))),
        Some((1, UNFIT)),
        "a pointer to another GPU's buffer"
    );
    let empty = vec![one(), sum(0, vec![]), one()];
    assert_eq!(
        refused(LaunchData {
            grid: empty.clone(),
            ..good()
        }),
        Some((1, NO_ITEM)),
        "a grid without an item"
    );
    let reads = ArgData::Scalar {
        value: of_param(0, 1),
        width: 8,
    };
    assert_eq!(
        refused(launch(DEV, reads.clone())),
        None,
        "a parameter alone is no fault"
    );
    assert_eq!(
        refused(LaunchData {
            grid: empty,
            ..launch(DEV, reads)
        }),
        Some((1, NO_ITEM)),
        "both"
    );
}

/// **A launch of a kernel that the device does not have is refused** by that name. Control: the
/// device takes it once it has the kernel.
#[test]
fn a_launch_of_a_kernel_that_the_device_lacks_is_refused() {
    let (known, unknown) = (
        [launch(DEV, ptr(0))],
        [LaunchData {
            digest: vec![8; 32],
            ..launch(DEV, ptr(0))
        }],
    );
    let events: [&[LaunchData]; 2] = [&known, &unknown];
    let bases = vec![(0, DEV, 1 << 33)];
    let whole = InvocationFrame {
        bases: bases.clone(),
        params: vec![],
    };
    let refused = |kernels: &[&[LaunchData]]| {
        sides(1, kernels)
            .pack_once(0, &events, bases.clone(), &whole)
            .err()
            .map(|(event, f)| (event, f.reason))
    };
    assert_eq!(
        (refused(&events[..1]), refused(&events)),
        (Some((1, UNKNOWN_KERNEL)), None)
    );
}

/// **What the rule costs**: a grid that is empty at the top of a parameter's range is refused,
/// though a record below the top could be sent. The same grid counted up from the parameter is left
/// to the records.
#[test]
fn a_launch_that_only_the_top_of_a_parameter_empties_is_refused() {
    let rows = |x: AffineData| LaunchData {
        grid: vec![x, one(), one()],
        ..launch(DEV, ptr(0))
    };
    assert_eq!(
        refused(rows(of_param(9, -1))),
        Some((1, NO_ITEM)),
        "none are left at 9"
    );
    assert_eq!(refused(rows(of_param(10, -1))), None, "one is left at 9");
    assert_eq!(
        refused(rows(of_param(0, 1))),
        None,
        "none are left at 0, which is not asked"
    );
}

/// A record's copies are slots, whose addresses are others in every record. A table without the
/// host's buffers takes such a record, whatever the slot; a launch that names a buffer outside the
/// table is left to the record; and a GPU buffer that moved, one that is missing, and a list that
/// is not in the order of the buffers are each noticed.
#[test]
fn a_records_slots_may_be_anywhere() {
    let (stays, moves) = ([launch(DEV, ptr(0))], [launch(DEV, ptr(3))]);
    let gpu = vec![(0, DEV, 1 << 33), (2, DEV, 1 << 34)];
    let record = |slot: u64, last: u64| InvocationFrame {
        bases: vec![
            (0, DEV, 1 << 33),
            (1, HOST, slot),
            (2, DEV, last),
            (3, DEV, 1 << 35),
        ],
        params: vec![(0, 5)],
    };
    let t = packed(&[&stays, &moves], gpu, &record(1 << 40, 1 << 34))
        .expect("both are launches that a record can send");
    assert!(t.packed(0).is_some() && t.packed(1).is_none());
    assert!(
        t.same_places(&record(1 << 40, 1 << 34))
            && t.same_places(&record((1 << 40) + 4096, 1 << 34))
    );
    assert!(
        !t.same_places(&record(1 << 40, (1 << 34) + 256)),
        "a GPU buffer moved"
    );
    let mut short = record(1 << 40, 1 << 34);
    short.bases.truncate(2);
    assert!(!t.same_places(&short), "a GPU buffer is missing");
    let mut mixed = record(1 << 40, 1 << 34);
    mixed.bases.swap(0, 1);
    assert!(!t.same_places(&mixed), "entry i is not buffer i's");
}

/// Each of two GPUs packs its own part of an event that launches on both, against its own buffers:
/// a buffer that moved on one GPU changes that GPU's table alone.
#[test]
fn each_gpu_packs_its_own_launches() {
    let both = [launch(1, ptr(0)), launch(2, ptr(1))];
    let mut s = sides(2, &[&both]);
    let record = |b1: u64| InvocationFrame {
        bases: vec![(0, 1, 1 << 33), (1, 2, b1)],
        params: vec![],
    };
    let whole = record(1 << 34);
    let first = s
        .pack_once(0, &[&both], vec![(0, 1, 1 << 33)], &whole)
        .expect("GPU 1's");
    let second = s
        .pack_once(1, &[&both], vec![(1, 2, 1 << 34)], &whole)
        .expect("GPU 2's");
    assert_eq!((first.packed_count(), second.packed_count()), (1, 1));
    assert!(first.same_places(&record(1 << 34)) && second.same_places(&record(1 << 34)));
    assert!(
        first.same_places(&record((1 << 34) + 256))
            && !second.same_places(&record((1 << 34) + 256))
    );
}
