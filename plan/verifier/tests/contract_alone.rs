//! `check_contract` and `launch_args::check_args` on the shapes of served kernels: a matmul over a
//! class of rows, the paged KV write and read, and more. Each refusal has a plan that differs from
//! a passing one in one number.
#![allow(clippy::panic, reason = "a test fails by panicking")]
use coral_plan_verifier::accesses_in_frame::check_accesses_in_frame;
use coral_plan_analysis::contract_check::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_devices::launch_args::*;
use coral_plan_devices::launch_comm::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64, dims: &[(i64, u64)], params: &[(i64, u64)]) -> LinearData {
    let mut terms: Vec<(i64, VarData)> = dims.iter().map(|t| (t.0, VarData::Dim(t.1))).collect();
    terms.extend(params.iter().map(|t| (t.0, VarData::Param(ParamIx(t.1)))));
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(l: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear: l, words }
}

/// One launch on device 0 with these arguments.
fn launch(args: Vec<ArgData>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args,
        comm: None,
    }
}

/// A pointer to the start of buffer `b`.
fn ptr(b: u64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(b),
        offset: aff(lin(0, &[], &[]), vec![]),
    }
}

/// An event of one launch, which passes one pointer to every buffer the views touch.
fn event(reads: Vec<ViewData>, writes: Vec<ViewData>, int_pre: Vec<AssertData>) -> EventData {
    let mut touched = std::collections::BTreeSet::new();
    for v in reads.iter().chain(&writes) {
        for c in v.cells.iter().chain(&v.write_units) {
            touched.insert(c.buffer.0);
            touched.extend(c.offset.words.iter().map(|w| w.1.buffer.0));
        }
        touched.extend(v.guards.iter().flat_map(|g| &g.words).map(|w| w.1.buffer.0));
    }
    let launches = vec![launch(touched.into_iter().map(ptr).collect())];
    EventData {
        launches,
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    }
}

/// One plan of one unit. Buffer `b` has an allocation of its own, one tile of `sizes[b]` bytes.
fn plan(params: Vec<(i64, i64)>, sizes: Vec<LinearData>, events: Vec<EventData>) -> DeploymentData {
    let one = || aff(lin(1, &[], &[]), vec![]);
    let contract = ContractData {
        events,
        items: one(),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let binding = BindingData {
        body_nodes: vec![],
        item_group: one(),
        item_index: one(),
        inputs: vec![],
        outputs: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let buffers = (0..sizes.len() as u64)
        .map(|alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    let allocs = sizes
        .into_iter()
        .map(|t| AllocData {
            device: 0,
            tiles: vec![t],
        })
        .collect();
    let frame = FrameData {
        params,
        allocs,
        buffers,
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        contracts: vec![contract],
        plans: vec![plan],
        ..empty()
    }
}

/// A deployment with no model, contract or plan.
fn empty() -> DeploymentData {
    let policy = PolicyData {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let g1 = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    DeploymentData {
        policy,
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

fn check_unit(d: &DeploymentData, plan: PlanIx, unit: UnitIx) -> Result<(), Box<Refusal>> {
    let mut steps: u64 = 0;
    check_contract(d, plan, unit, &mut steps).map_err(Box::new)?;
    let p = &d.plans[plan.0 as usize];
    let c = p.units[unit.0 as usize].contract;
    let site = Site {
        plan: Some(plan.0),
        unit: Some(unit),
        contract: Some(c),
        ..Site::none()
    };
    check_args(
        &d.devices,
        &p.frame,
        &d.contracts[c.0 as usize],
        site,
        &mut steps,
    )
    .map_err(Box::new)
}

fn check(d: &DeploymentData) -> Result<(), (&'static str, Vec<i64>)> {
    match check_unit(d, PlanIx(0), UnitIx(0)) {
        Ok(_) => Ok(()),
        Err(refusal) => match *refusal {
            Refusal::Failed {
                rule,
                cause,
                site,
                values,
            } => {
                assert_eq!(rule, Rule::Contract);
                assert_eq!((site.plan, site.unit), (Some(0), Some(UnitIx(0))));
                Err((cause, values))
            }
            e => panic!("unexpected refusal {e:?}"),
        },
    }
}

// ---------------------------------------------------------------- A matmul: d[n, 4096] =
// x[n, 14336] * w[4096, 14336]
const IN: i64 = 14336;
const OUT: i64 = 4096;
/// Bytes of a bf16.
const W: i64 = 2;

/// `rows x cols` bf16 of buffer `b`, `cols` a row; `rows` is parameter 0.
fn rows(b: u64, cols: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(lin(0, &[(W * cols, 0), (W, 2)], &[]), vec![]),
        width: W as u64,
    };
    let bounds = vec![
        lin(0, &[], &[(1, 0)]),
        lin(1, &[], &[]),
        lin(cols, &[], &[]),
    ];
    ViewData {
        rank: 3,
        bounds,
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, &[], &[]),
    }
}

/// The whole weight, for every row.
fn weight() -> ViewData {
    let mut v = rows(1, OUT * IN);
    for c in v.cells.iter_mut().chain(v.write_units.iter_mut()) {
        c.offset.linear.terms.remove(0);
    }
    v
}

/// `x` is buffer 0, the weight buffer 1, `d` buffer 2 with room for `room` rows; the class has up
/// to 12 rows.
fn matmul(room: i64) -> DeploymentData {
    let sizes = vec![
        lin(12 * IN * W, &[], &[]),
        lin(OUT * IN * W, &[], &[]),
        lin(room * OUT * W, &[], &[]),
    ];
    let mut d = plan(
        vec![(1, 12)],
        sizes,
        vec![event(
            vec![rows(0, IN), weight()],
            vec![rows(2, OUT)],
            vec![],
        )],
    );
    d.contracts[0].inputs = vec![port(rows(0, IN)), port(weight())];
    d
}

/// An input port that reads `view`.
fn port(view: ViewData) -> PortData {
    PortData {
        view,
        members: aff(lin(1, &[], &[]), vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

#[test]
fn a_matmul_passes() {
    assert_eq!(check(&matmul(12)), Ok(()));
}

#[test]
fn a_write_past_its_buffer_is_refused() {
    // Event 0, a write, view 0. The planted control `mut-contract-view-leaves-buffer` removes this
    // refusal.
    assert_eq!(check(&matmul(11)), Err((LEAVES_BUFFER, vec![0, 1, 0])));
}

#[test]
fn a_read_that_spills_into_the_next_buffer_is_refused() {
    // The bytes after x exist in the plan (the weight), but they are not x's.
    let mut d = matmul(12);
    d.contracts[0].events[0].reads[0].bounds[2].constant += 1;
    assert_eq!(check(&d), Err((LEAVES_BUFFER, vec![0, 0, 0])));
}

#[test]
fn an_unlisted_buffer_and_an_unlisted_parameter_are_refused() {
    let mut d = matmul(12);
    d.contracts[0].events[0].reads[0].cells[0].buffer = BufferIx(3);
    assert_eq!(check(&d), Err((LEAVES_BUFFER, vec![0, 0, 0])));
    let mut d = matmul(12);
    d.contracts[0].events[0].reads[0]
        .lane
        .terms
        .push((1, VarData::Param(ParamIx(1))));
    assert_eq!(check(&d), Err((UNDEFINED, vec![0, 0, 0])));
}

/// The matmul with one launch that passes `args`.
fn launched(args: Vec<ArgData>) -> DeploymentData {
    let mut d = matmul(12);
    d.contracts[0].events[0].launches = vec![launch(args)];
    d
}

#[test]
fn a_launch_points_only_into_buffers_its_own_event_accesses() {
    let count = || ArgData::Scalar {
        value: aff(lin(0, &[], &[(1, 0)]), vec![]),
        width: 4,
    };
    assert_eq!(
        check(&launched(vec![
            ptr(0),
            ptr(1),
            ArgData::Null,
            ptr(2),
            count()
        ])),
        Ok(())
    );
    // A fourth buffer that exists in the frame but in no view: event 0, launch 0, slot 3.
    let with_scratch = || {
        let mut d = launched(vec![ptr(0), ptr(1), ptr(2), ptr(3)]);
        d.plans[0].frame.allocs.push(AllocData {
            device: 0,
            tiles: vec![lin(12 * OUT * W, &[], &[])],
        });
        d.plans[0].frame.buffers.push(BufferData {
            alloc: 3,
            first: 0,
            count: 1,
        });
        d
    };
    assert_eq!(
        check(&with_scratch()),
        Err((STRAY_POINTER, vec![0, 0, 3, 3]))
    );
    // Another event of the contract writes that buffer, and the event of the launch says nothing of
    // it: refused all the same. It passes once its own event says that it writes there.
    let mut d = with_scratch();
    d.contracts[0]
        .events
        .push(event(vec![], vec![rows(3, OUT)], vec![]));
    assert_eq!(check(&d), Err((STRAY_POINTER, vec![0, 0, 3, 3])));
    let mut d = with_scratch();
    d.contracts[0].events[0].writes.push(rows(3, OUT));
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn every_buffer_an_event_touches_is_passed_to_a_launch() {
    // The weight (buffer 1) is read but no argument points at it.
    assert_eq!(
        check(&launched(vec![ptr(0), ptr(2)])),
        Err((NOT_PASSED, vec![0, 1]))
    );
    // The output (buffer 2) is written but no argument points at it.
    assert_eq!(
        check(&launched(vec![ptr(0), ptr(1)])),
        Err((NOT_PASSED, vec![0, 2]))
    );
    // Another event's pointer does not count for this one.
    let mut d = launched(vec![ptr(0), ptr(2)]);
    d.contracts[0]
        .events
        .push(event(vec![weight()], vec![], vec![]));
    assert_eq!(check(&d), Err((NOT_PASSED, vec![0, 1])));
    // A second launch of the same event does: a joint step passes each rank its own pointers.
    let mut d = launched(vec![ptr(0), ptr(2)]);
    d.contracts[0].events[0].launches.push(launch(vec![ptr(1)]));
    assert_eq!(check(&d), Ok(()));
}

/// The matmul with a fourth buffer (3) of 12 rows of one bf16.
fn with_table() -> DeploymentData {
    let mut d = matmul(12);
    d.plans[0].frame.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(12 * W, &[], &[])],
    });
    d.plans[0].frame.buffers.push(BufferData {
        alloc: 3,
        first: 0,
        count: 1,
    });
    d
}

#[test]
fn a_table_the_kernel_never_receives_is_no_read_of_it() {
    // Declared as a read without a pointer: refused.
    let mut d = with_table();
    d.contracts[0].events[0].reads.push(rows(3, 1));
    assert_eq!(check(&d), Err((NOT_PASSED, vec![0, 3])));
    // Only an entry fact speaks of it, as the served sampler's pick table: accepted.
    let mut d = with_table();
    d.contracts[0].events[0].int_pre.push(AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(6, &[], &[])],
        guards: vec![],
        conclusion: aff(
            lin(0, &[], &[]),
            vec![(1, i32_word(3, lin(0, &[(1, 0)], &[])))],
        ),
    });
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn scratch_one_event_writes_and_another_reads_is_passed_to_both() {
    let two = |second: Vec<ArgData>| {
        let mut d = with_table();
        d.contracts[0]
            .events
            .push(event(vec![], vec![rows(3, 1)], vec![]));
        d.contracts[0]
            .events
            .push(event(vec![rows(3, 1)], vec![], vec![]));
        d.contracts[0].events[2].launches = vec![launch(second)];
        d
    };
    assert_eq!(check(&two(vec![ptr(3)])), Ok(()));
    // The reader is not handed it; and it is handed a buffer that it says nothing of.
    assert_eq!(
        check(&two(vec![ArgData::Null])),
        Err((NOT_PASSED, vec![2, 3]))
    );
    assert_eq!(
        check(&two(vec![ptr(3), ptr(0)])),
        Err((STRAY_POINTER, vec![2, 0, 1, 0]))
    );
}

/// A joint step on devices 0 and 1, whose launches pass `a` and `b`. Buffers 0 and 2 lie on device
/// 0, 1 and 3 on device 1; the step reads 0 and 1 and writes 2 and 3.
fn joint(a: Vec<ArgData>, b: Vec<ArgData>) -> DeploymentData {
    let mut e = event(
        vec![rows(0, OUT), rows(1, OUT)],
        vec![rows(2, OUT), rows(3, OUT)],
        vec![],
    );
    e.launches = vec![
        LaunchData {
            comm: Some(0),
            ..launch(a)
        },
        LaunchData {
            rank: 1,
            device: 1,
            comm: Some(0),
            ..launch(b)
        },
    ];
    let mut d = plan(
        vec![(1, 12)],
        (0..4).map(|_| lin(12 * OUT * W, &[], &[])).collect(),
        vec![e],
    );
    d.plans[0].frame.allocs[1].device = 1;
    d.plans[0].frame.allocs[3].device = 1;
    d
}

#[test]
fn each_device_of_a_joint_step_gets_its_own_pointers() {
    let own = |r: u64| vec![ptr(r), ptr(r + 2)];
    assert_eq!(check(&joint(own(0), own(1))), Ok(()));
    // Device 1's launch does not pass what it writes.
    assert_eq!(
        check(&joint(own(0), vec![ptr(1)])),
        Err((NOT_PASSED, vec![0, 3]))
    );
    // Device 0's launch passes device 1's buffers too: refused, unless it names device 1 as its
    // peer.
    let all = || vec![ptr(0), ptr(2), ptr(1), ptr(3)];
    assert_eq!(
        check(&joint(all(), vec![])),
        Err((OFF_DEVICE, vec![0, 0, 2, 1]))
    );
    let mut d = joint(all(), vec![]);
    d.contracts[0].events[0].launches[0].peer = Some(1);
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn a_joint_step_names_one_communicator_and_no_other_event_names_any() {
    let with = |comms: [Option<u64>; 2]| {
        let mut d = joint(vec![ptr(0), ptr(2)], vec![ptr(1), ptr(3)]);
        for (l, c) in d.contracts[0].events[0].launches.iter_mut().zip(comms) {
            l.comm = c;
        }
        check(&d)
    };
    assert_eq!(with([Some(3), Some(3)]), Ok(()));
    assert_eq!(with([Some(3), Some(4)]), Err((comm_split(), vec![0, 1])));
    assert_eq!(with([None, None]), Err((comm_split(), vec![0, 0])));
    // Two launches on one device are no joint step.
    let mut d = matmul(12);
    let again = || launch(vec![ptr(0), ptr(1), ptr(2)]);
    d.contracts[0].events[0].launches = vec![again(), again()];
    assert_eq!(check(&d), Ok(()));
    d.contracts[0].events[0].launches[1].comm = Some(3);
    assert_eq!(check(&d), Err((comm_stray(), vec![0, 1])));
}

#[test]
fn a_one_way_joint_step_is_refused() {
    let own = |r: u64| vec![ptr(r), ptr(r + 2)];
    let with = |change: &dyn Fn(&mut EventData)| {
        let mut d = joint(own(0), own(1));
        change(&mut d.contracts[0].events[0]);
        check(&d)
    };
    // A broadcast from device 0: the root writes nothing, or the receiver reads nothing.
    assert_eq!(
        with(&|e| drop(e.writes.remove(0))),
        Err((one_way(), vec![0, 0]))
    );
    assert_eq!(
        with(&|e| drop(e.reads.remove(1))),
        Err((one_way(), vec![0, 1]))
    );
    // A send: device 0 reads and device 1 writes.
    let send = |e: &mut EventData| {
        e.reads.remove(1);
        e.writes.remove(0);
    };
    assert_eq!(with(&send), Err((one_way(), vec![0, 0])));
    // An all-reduce in place: each device reads and writes its one buffer.
    let mut d = joint(own(0), own(1));
    let e = &mut d.contracts[0].events[0];
    e.writes = vec![rows(0, OUT), rows(1, OUT)];
    e.launches[0].args = vec![ptr(0)];
    e.launches[1].args = vec![ptr(1)];
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn an_event_without_a_launch_is_refused() {
    let mut d = matmul(12);
    d.contracts[0].events[0].launches.clear();
    assert_eq!(check(&d), Err((no_launch(), vec![0, 0])));
}

#[test]
fn a_launch_term_loads_no_memory_word() {
    let word = || aff(lin(1, &[], &[]), vec![(1, i32_word(0, lin(0, &[], &[])))]);
    let refused = Err((LOADS_WORD, vec![0, 0]));
    let with = |f: &dyn Fn(&mut LaunchData)| {
        let mut d = matmul(12);
        f(&mut d.contracts[0].events[0].launches[0]);
        check(&d)
    };
    assert_eq!(with(&|l| l.grid.push(word())), refused);
    assert_eq!(with(&|l| l.block.push(word())), refused);
    assert_eq!(
        with(&|l| l.args.push(ArgData::Scalar {
            value: word(),
            width: 4
        })),
        refused
    );
    // The same terms from the row count.
    let count = || aff(lin(1, &[], &[(1, 0)]), vec![]);
    assert_eq!(with(&|l| l.grid.push(count())), Ok(()));
    assert_eq!(
        with(&|l| l.args.push(ArgData::Scalar {
            value: count(),
            width: 4
        })),
        Ok(())
    );
}

#[test]
fn a_host_copy_is_alone_in_its_event() {
    // Device 0 is a GPU, device 1 the host, where the copy's source (buffer 0) lives.
    let copy = || {
        let mut e = event(vec![rows(0, OUT)], vec![rows(1, OUT)], vec![]);
        e.launches[0].peer = Some(1);
        let sizes = vec![lin(12 * OUT * W, &[], &[]), lin(12 * OUT * W, &[], &[])];
        let mut d = plan(vec![(1, 12)], sizes, vec![e]);
        d.plans[0].frame.allocs[0].device = 1;
        let gpu = DeviceKindData::Device {
            backend: "hip:gfx90a".into(),
        };
        d.devices = [gpu, DeviceKindData::Host]
            .map(|kind| DeviceData {
                node: 0,
                kind,
                ordinal: 0,
            })
            .into();
        d
    };
    assert_eq!(check(&copy()), Ok(()));
    let mut d = copy();
    d.contracts[0].events[0].launches.push(launch(vec![ptr(1)]));
    assert_eq!(check(&d), Err((HOST_COPY_NOT_ALONE, vec![0, 0])));
}

#[test]
fn host_work_needs_no_arguments() {
    let on = |kind: DeviceKindData| {
        let mut d = launched(vec![]);
        d.devices = vec![DeviceData {
            node: 0,
            kind,
            ordinal: 0,
        }];
        d
    };
    assert_eq!(check(&on(DeviceKindData::Host)), Ok(()));
    let gpu = DeviceKindData::Device {
        backend: "hip:gfx90a".into(),
    };
    assert_eq!(check(&on(gpu)), Err((NOT_PASSED, vec![0, 0])));
}

#[test]
fn a_pointer_stays_inside_its_buffer() {
    let size = 12 * IN * W;
    let at = |c: i64, per_row: i64| {
        let offset = aff(lin(c, &[], &[(per_row, 0)]), vec![]);
        launched(vec![
            ArgData::Ptr {
                buffer: BufferIx(0),
                offset,
            },
            ptr(1),
            ptr(2),
        ])
    };
    // The start, the end, and an offset that grows with the row count (1 to 12 rows).
    for d in [at(0, 0), at(size, 0), at(0, IN * W)] {
        assert_eq!(check(&d), Ok(()));
    }
    for d in [at(-1, 0), at(size + 1, 0), at(1, IN * W)] {
        assert_eq!(check(&d), Err((OFFSET_OUTSIDE, vec![0, 0, 0, 0])));
    }
}

#[test]
fn a_table_an_event_loads_is_passed_too() {
    let write = || kv_write(paged_write(8), vec![slot_fact(lin(0, &[], &[(1, 0)]), 8)]);
    assert_eq!(check(&write()), Ok(()));
    // The pool only: the slot table (buffer 1) is loaded, but no argument points at it.
    let mut d = write();
    d.contracts[0].events[0].launches = vec![launch(vec![ptr(0)])];
    assert_eq!(check(&d), Err((NOT_PASSED, vec![0, 1])));
}

/// Puts buffer `b` on the storage of buffer `on`.
fn place(d: &mut DeploymentData, b: usize, on: u64) {
    d.plans[0].frame.buffers[b].alloc = on;
}

#[test]
fn an_output_on_an_inputs_storage_is_refused() {
    // d (buffer 2) on x's storage (buffer 0), which is large enough: only the overlap is wrong. The
    // planted control `mut-plan-storage-shared` removes this refusal from check_storage.
    let mut d = matmul(12);
    place(&mut d, 2, 0);
    assert_eq!(check(&d), Err((SHARED_STORAGE, vec![2, 0])));
}

#[test]
fn inputs_may_share_storage_and_a_kernel_may_work_in_place() {
    // x on the weight's storage: the unit writes neither.
    let mut d = matmul(12);
    place(&mut d, 0, 1);
    assert_eq!(check(&d), Ok(()));
    // One buffer named for input and output: the contract says that it works in place.
    let sizes = vec![lin(12 * OUT * W, &[], &[])];
    let d = plan(
        vec![(1, 12)],
        sizes,
        vec![event(vec![rows(0, OUT)], vec![rows(0, OUT)], vec![])],
    );
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn a_contract_that_would_pass_for_no_run_is_refused() {
    let mut d = matmul(12);
    d.plans[0].frame.params[0] = (2, 1);
    assert_eq!(check(&d), Err((EMPTY_RANGE, vec![0, 2, 1])));
    let mut d = matmul(12);
    d.contracts[0].events.clear();
    assert_eq!(check(&d), Err((NO_EVENT, vec![])));
    let mut d = matmul(12);
    let elem = || aff(lin(0, &[(1, 2)], &[]), vec![]);
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let target = TargetData {
        node,
        group: elem(),
        index: elem(),
        element: elem(),
        pin: None,
    };
    d.contracts[0].events[0].int_pre.push(AssertData::Stores {
        view: rows(0, IN),
        target,
    });
    assert_eq!(check(&d), Err((STORES_FACT, vec![0, 0])));
}

#[test]
fn a_missing_plan_unit_or_contract_is_refused() {
    let cause = |d: &DeploymentData, p: u64, u: u64| match check_unit(d, PlanIx(p), UnitIx(u)) {
        Err(refusal) => match *refusal {
            Refusal::Failed { rule, cause, .. } => (rule, cause),
            _ => panic!("must refuse"),
        },
        _ => panic!("must refuse"),
    };
    let mut d = matmul(12);
    assert_eq!(cause(&d, 1, 0), (Rule::Contract, NO_PLAN));
    assert_eq!(cause(&d, 0, 1), (Rule::Contract, NO_UNIT));
    d.plans[0].units[0].contract = ContractIx(1);
    assert_eq!(cause(&d, 0, 0), (Rule::Contract, NO_CONTRACT));
}

#[test]
fn every_unit_of_every_plan_is_checked() {
    let mut d = matmul(12);
    assert_eq!(check_accesses_in_frame(&d, &mut 0), Ok(()));
    // A second plan with the same contract and a buffer one row too small: the refusal names that
    // plan.
    let mut small = matmul(11);
    small.plans.append(&mut d.plans);
    small.plans.reverse();
    match check_accesses_in_frame(&small, &mut 0) {
        Err(Refusal::Failed {
            rule, cause, site, ..
        }) => {
            assert_eq!(
                (rule, cause, site.plan, site.unit),
                (Rule::Contract, LEAVES_BUFFER, Some(1), Some(UnitIx(0)))
            )
        }
        _ => panic!("the second plan must be refused"),
    }
}

/// The steps the check takes on a matmul contract of `events` equal events.
fn steps_of(events: usize) -> u64 {
    let one = || event(vec![rows(0, IN), weight()], vec![rows(2, OUT)], vec![]);
    let mut d = matmul(12);
    d.contracts[0].events = (0..events).map(|_| one()).collect();
    let mut steps = 0;
    assert_eq!(check_contract(&d, PlanIx(0), UnitIx(0), &mut steps), Ok(()));
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(0)),
        contract: Some(ContractIx(0)),
        ..Site::none()
    };
    assert_eq!(
        check_args(
            &d.devices,
            &d.plans[0].frame,
            &d.contracts[0],
            site,
            &mut steps
        ),
        Ok(())
    );
    steps
}

#[test]
fn the_cost_grows_with_the_events_and_no_faster() {
    let (a, b, c) = (steps_of(100), steps_of(200), steps_of(400));
    // Equal steps for equal growth: twice the events add twice the steps.
    assert_eq!(c - b, 2 * (b - a));
}

// ---------------------------------------------------------------- The paged KV write
const PAGE: i64 = 16;
const RB: i64 = 2048;
const PB: i64 = 2_097_152;

/// `c * sm[t] + l`, the slot word of row `t` (buffer 1).
fn slot(c: i64, l: LinearData) -> AffineData {
    aff(
        l,
        vec![(
            c,
            WordData {
                buffer: BufferIx(1),
                index: lin(0, &[(1, 0)], &[]),
                kind: WordKindData::I64,
            },
        )],
    )
}

/// Rows (t, 0, element, page, row in page) where `sm[t] = 16 page + row`, over `pages` pages.
fn paged_write(pages: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: aff(lin(0, &[(PB, 3), (RB, 4), (2, 2)], &[]), vec![]),
        width: 2,
    };
    ViewData {
        rank: 5,
        bounds: vec![
            lin(0, &[], &[(1, 0)]),
            lin(1, &[], &[]),
            lin(1024, &[], &[]),
            lin(pages, &[], &[]),
            lin(PAGE, &[], &[]),
        ],
        guards: vec![
            slot(1, lin(0, &[], &[])),
            slot(1, lin(0, &[(-PAGE, 3), (-1, 4)], &[])),
            slot(-1, lin(0, &[(PAGE, 3), (1, 4)], &[])),
        ],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, &[], &[]),
    }
}

/// `sm[t] <= 16 pages - 1` for the live rows below `rows`.
fn slot_fact(rows: LinearData, pages: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![rows],
        guards: vec![slot(1, lin(0, &[], &[]))],
        conclusion: slot(-1, lin(PAGE * pages - 1, &[], &[])),
    }
}

/// A pool of 8 pages (buffer 0) and a slot table of 12 rows (buffer 1).
fn kv_write(view: ViewData, facts: Vec<AssertData>) -> DeploymentData {
    let sizes = vec![lin(8 * PB, &[], &[]), lin(12 * 8, &[], &[])];
    plan(vec![(1, 12)], sizes, vec![event(vec![], vec![view], facts)])
}

#[test]
fn the_paged_write_passes_with_the_served_fact() {
    let live = || lin(0, &[], &[(1, 0)]);
    assert_eq!(
        check(&kv_write(paged_write(8), vec![slot_fact(live(), 8)])),
        Ok(())
    );
    // One page more than the pool has.
    assert_eq!(
        check(&kv_write(paged_write(9), vec![slot_fact(live(), 9)])),
        Err((LEAVES_BUFFER, vec![0, 1, 0]))
    );
    // No fact says the slot table is written; a fact over other rows does not say it of these.
    assert_eq!(
        check(&kv_write(paged_write(8), vec![])),
        Err((UNWRITTEN_WORD, vec![0, 1, 0]))
    );
    assert_eq!(
        check(&kv_write(
            paged_write(8),
            vec![slot_fact(lin(1, &[], &[]), 8)]
        )),
        Err((UNWRITTEN_WORD, vec![0, 1, 0]))
    );
}

// ---------------------------------------------------------------- The paged KV read
/// Buffers: the pool, the block table, the query starts `T`, the lengths. Parameters: `N` rows, `S`
/// requests.
const POOL: u64 = 0;
const BT: u64 = 1;
const STARTS: u64 = 2;
const LENS: u64 = 3;
const PAGES: i64 = 8;
/// Entries of a block-table row; the longest length is `PAGE * ROW`. Small, so the tables stay
/// readable.
const ROW: i64 = 4;
const S_MAX: i64 = 3;

fn i32_word(b: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    }
}

/// Coordinates (row t, position j, element e, request s, page p, row in page r).
fn paged_read() -> ViewData {
    let t = |c: i64, more: i64| (c, i32_word(STARTS, lin(more, &[(1, 3)], &[])));
    let len = (1, i32_word(LENS, lin(0, &[(1, 3)], &[])));
    let page = (PB, i32_word(BT, lin(0, &[(ROW, 3), (1, 4)], &[])));
    ViewData {
        rank: 6,
        bounds: vec![
            lin(0, &[], &[(1, 0)]),
            lin(PAGE * ROW, &[], &[]),
            lin(1024, &[], &[]),
            lin(0, &[], &[(1, 1)]),
            lin(ROW, &[], &[]),
            lin(PAGE, &[], &[]),
        ],
        guards: vec![
            aff(lin(0, &[(1, 0)], &[]), vec![t(-1, 0)]),
            aff(lin(-1, &[(-1, 0)], &[]), vec![t(1, 1)]),
            aff(lin(0, &[(1, 0), (-1, 1)], &[]), vec![len, t(-1, 1)]),
            aff(lin(0, &[(1, 1), (-PAGE, 4), (-1, 5)], &[]), vec![]),
            aff(lin(0, &[(PAGE, 4), (1, 5), (-1, 1)], &[]), vec![]),
        ],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: aff(lin(0, &[(RB, 5), (2, 2)], &[]), vec![page]),
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, &[], &[]),
    }
}

/// `conclusion >= 0` for every `x` below `n`, no guards.
fn all(n: LinearData, l: i64, words: Vec<(i64, WordData)>) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![n],
        guards: vec![],
        conclusion: aff(lin(l, &[], &[]), words),
    }
}

/// What the read needs of its tables, each fact over the whole table: every entry of the block
/// table is a page of the pool, no length is negative, and `T[s] <= T[s + 1]` for every `s` below
/// the class's request count.
fn read_facts() -> Vec<AssertData> {
    let at = |b: u64, more: i64| i32_word(b, lin(more, &[(1, 0)], &[]));
    let n = |k: i64| lin(k, &[], &[]);
    vec![
        all(n(ROW * S_MAX), 0, vec![(1, at(BT, 0))]),
        all(n(ROW * S_MAX), PAGES - 1, vec![(-1, at(BT, 0))]),
        all(n(S_MAX), 0, vec![(1, at(LENS, 0))]),
        all(n(S_MAX), 0, vec![(1, at(STARTS, 1)), (-1, at(STARTS, 0))]),
    ]
}

fn attention(view: ViewData, facts: Vec<AssertData>) -> DeploymentData {
    let sizes = vec![
        lin(PAGES * PB, &[], &[]),
        lin(4 * ROW * S_MAX, &[], &[]),
        lin(4 * (S_MAX + 1), &[], &[]),
        lin(4 * S_MAX, &[], &[]),
    ];
    plan(
        vec![(1, 12), (1, S_MAX)],
        sizes,
        vec![event(vec![view], vec![], facts)],
    )
}

#[test]
fn the_paged_read_passes_with_the_published_facts() {
    assert_eq!(check(&attention(paged_read(), read_facts())), Ok(()));
}

#[test]
fn the_paged_read_needs_each_table_written_and_its_pages_in_range() {
    // Without the lower or the upper page bound the page may lie outside the pool; without the
    // others a guard may load an entry nothing wrote.
    let want = [LEAVES_BUFFER, LEAVES_BUFFER, UNWRITTEN_WORD, UNWRITTEN_WORD];
    for (i, cause) in want.into_iter().enumerate() {
        let mut facts = read_facts();
        facts.remove(i);
        assert_eq!(
            check(&attention(paged_read(), facts)),
            Err((cause, vec![0, 0, 0])),
            "without fact {i}"
        );
    }
    // One page more than the pool has, and one request more than the tables hold.
    let mut facts = read_facts();
    facts[1] = all(
        lin(ROW * S_MAX, &[], &[]),
        PAGES,
        vec![(-1, i32_word(BT, lin(0, &[(1, 0)], &[])))],
    );
    assert_eq!(
        check(&attention(paged_read(), facts)),
        Err((LEAVES_BUFFER, vec![0, 0, 0]))
    );
    let mut d = attention(paged_read(), read_facts());
    d.plans[0].frame.params[1].1 += 1;
    assert_eq!(check(&d), Err((LEAVES_BUFFER, vec![0, 0, 0])));
}

/// The read with its block table moved: the view loads it from word `view` of its buffer on; the
/// fact that a page is not negative speaks of it from word `low` on, and the one that it is a page
/// of the pool from word `high` on. The buffer has room for all.
fn moved_table(view: i64, low: i64, high: i64) -> DeploymentData {
    let shift = |a: &mut AffineData, by: i64| {
        for (_, w) in a.words.iter_mut().filter(|(_, w)| w.buffer.0 == BT) {
            w.index.constant += by;
        }
    };
    let mut v = paged_read();
    shift(&mut v.cells[0].offset, view);
    let mut pre = read_facts();
    for (f, by) in pre.iter_mut().zip([low, high]) {
        if let AssertData::AllHold { conclusion, .. } = f {
            shift(conclusion, by);
        }
    }
    let mut d = attention(v, pre);
    d.plans[0].frame.allocs[BT as usize].tiles[0].constant += 4 * 256;
    d
}

#[test]
fn a_table_may_start_inside_its_buffer() {
    for c in [0, 1, 192] {
        assert_eq!(check(&moved_table(c, c, c)), Ok(()), "table at word {c}");
    }
    // The view reads one entry past the facts' last, or one before their first.
    for view in [193, 191] {
        assert_eq!(
            check(&moved_table(view, 192, 192)),
            Err((LEAVES_BUFFER, vec![0, 0, 0])),
            "view at word {view}"
        );
    }
    // One of the two facts alone speaks of a table one word off.
    for (low, high) in [(193, 192), (191, 192), (192, 193), (192, 191)] {
        assert_eq!(
            check(&moved_table(192, low, high)),
            Err((LEAVES_BUFFER, vec![0, 0, 0])),
            "facts at {low}, {high}"
        );
    }
}

/// The read with the page count as parameter 2, in `lo..=hi`: the page fact and the pool's size
/// both name it.
fn counted_pages(lo: i64, hi: i64, pool: LinearData) -> DeploymentData {
    let mut facts = read_facts();
    let page = i32_word(BT, lin(0, &[(1, 0)], &[]));
    let conclusion = aff(lin(-1, &[], &[(1, 2)]), vec![(-1, page)]);
    facts[1] = AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(ROW * S_MAX, &[], &[])],
        guards: vec![],
        conclusion,
    };
    let mut d = attention(paged_read(), facts);
    d.plans[0].frame.params.push((lo, hi));
    d.plans[0].frame.allocs[POOL as usize].tiles[0] = pool;
    d
}

#[test]
fn the_page_count_may_be_a_parameter() {
    // A pool that grows with the count passes for every count; a pool of 8 pages passes for counts
    // up to 8.
    assert_eq!(
        check(&counted_pages(1, 9000, lin(0, &[], &[(PB, 2)]))),
        Ok(())
    );
    assert_eq!(check(&counted_pages(1, 8, lin(8 * PB, &[], &[]))), Ok(()));
    let short = Err((LEAVES_BUFFER, vec![0, 0, 0]));
    assert_eq!(check(&counted_pages(1, 9, lin(8 * PB, &[], &[]))), short);
    // The last byte any access touches is the last row's, in the last page: exactly that much is
    // enough, one byte less is not, and neither is a pool one page short.
    let used = PAGE * RB - PB;
    assert_eq!(
        check(&counted_pages(1, 9000, lin(used, &[], &[(PB, 2)]))),
        Ok(())
    );
    assert_eq!(
        check(&counted_pages(1, 9000, lin(used - 1, &[], &[(PB, 2)]))),
        short
    );
    assert_eq!(
        check(&counted_pages(1, 9000, lin(-PB, &[], &[(PB, 2)]))),
        short
    );
}
