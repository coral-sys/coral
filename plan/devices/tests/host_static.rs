//! The static facts about host memory on a small plan (an upload, a kernel, a readback and the
//! host's read): what passes, and each refusal with its cause.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_devices::host_static::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// The device rows: the host, two GPUs.
const HOST: u64 = 0;
const GPU: u64 = 1;
const GPU2: u64 = 2;
/// The buffers: a host slot, and a table and a value on the GPU.
const SLOT: u64 = 0;
const TABLE: u64 = 1;
const VALUE: u64 = 2;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(constant: i64) -> AffineData {
    AffineData {
        linear: lin(constant),
        words: vec![],
    }
}

/// A term that is word 0 of `buffer`.
fn word(buffer: u64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(buffer),
        index: lin(0),
        kind: WordKindData::U32,
    };
    AffineData {
        linear: lin(0),
        words: vec![(1, w)],
    }
}

/// Eight bytes at the start of `buffer`.
fn view(buffer: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: aff(0),
        width: 8,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(1), lin(1), lin(1)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    }
}

/// `conclusion >= 0` wherever `guards` hold.
fn fact(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1)],
        guards,
        conclusion,
    }
}

fn event(device: u64, peer: Option<u64>, reads: &[u64], writes: &[u64]) -> EventData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    };
    EventData {
        launches: vec![launch],
        preds: vec![],
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

fn contract(e: EventData) -> ContractData {
    ContractData {
        events: vec![e],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(contract: u64) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: aff(0),
        item_index: aff(0),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// An upload from the slot into the table, with a fact about the table after it; a kernel that
/// reads its value's place in the table, with that fact before it; a readback into the slot; the
/// host's read of it.
fn deployment() -> DeploymentData {
    let device = |kind, ordinal| DeviceData {
        node: 0,
        kind,
        ordinal,
    };
    let gpu = || DeviceKindData::Device {
        backend: "hip:gfx90a".into(),
    };
    let mut upload = event(GPU, Some(HOST), &[SLOT], &[TABLE]);
    upload.int_post.push(fact(vec![], word(TABLE)));
    let mut kernel = event(GPU, None, &[TABLE], &[VALUE]);
    kernel.int_pre.push(fact(vec![], word(TABLE)));
    kernel.writes[0].write_units[0].offset = word(TABLE);
    let plan = PlanData {
        units: (0..4).map(unit).collect(),
        streams: 1,
        entry: vec![
            AssertData::Stores {
                view: view(VALUE),
                target: target(),
            },
            fact(vec![word(TABLE)], aff(1)),
        ],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![
                AllocData {
                    device: HOST,
                    tiles: vec![lin(64)],
                },
                AllocData {
                    device: GPU,
                    tiles: vec![lin(64), lin(64)],
                },
            ],
            buffers: vec![
                BufferData {
                    alloc: 0,
                    first: 0,
                    count: 1,
                },
                BufferData {
                    alloc: 1,
                    first: 0,
                    count: 1,
                },
                BufferData {
                    alloc: 1,
                    first: 1,
                    count: 1,
                },
            ],
        },
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host, 0),
            device(gpu(), 0),
            device(gpu(), 1),
        ],
        reference_graph: GraphData {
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
        },
        cert: vec![],
        contracts: vec![
            contract(upload),
            contract(kernel),
            contract(event(GPU, Some(HOST), &[VALUE], &[SLOT])),
            contract(event(HOST, None, &[SLOT], &[])),
        ],
        plans: vec![plan],
    }
}

fn target() -> TargetData {
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    TargetData {
        node,
        group: aff(0),
        index: aff(0),
        element: aff(0),
        pin: None,
    }
}

/// The host check after `edit` of unit `u`'s event.
fn with(u: usize, edit: impl FnOnce(&mut EventData)) -> Result<(), Refusal> {
    let mut d = deployment();
    edit(&mut d.contracts[u].events[0]);
    check_host_static(&d, &mut 0)
}

/// A refusal of `cause` at unit `u`, for the event's thing number `i`.
fn failed(cause: &'static str, u: u64, i: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(u)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause,
        site,
        values: vec![0, i],
    })
}

#[test]
fn copies_kernels_and_host_reads_pass() {
    assert_eq!(with(0, |_| {}), Ok(()));
    // A guard on a view of host memory may load a word that stays in its table, on the GPU or the
    // host.
    assert_eq!(with(3, |e| e.reads[0].guards.push(word(TABLE))), Ok(()));
    assert_eq!(with(3, |e| e.reads[0].guards.push(word(SLOT))), Ok(()));
}

#[test]
fn a_copy_between_two_gpus_is_refused() {
    assert_eq!(
        with(1, |e| e.launches[0].peer = Some(GPU2)),
        failed(PEER_NOT_HOST, 1, 0)
    );
    assert_eq!(
        with(0, |e| e.launches[0].peer = Some(9)),
        failed(PEER_NOT_HOST, 0, 0)
    );
}

#[test]
fn a_host_view_that_loads_a_word_or_leaves_its_buffer_is_refused() {
    // The read's cell, then the write's: a word for the offset, and a place past the slot's 64
    // bytes.
    assert_eq!(
        with(3, |e| e.reads[0].cells[0].offset = word(TABLE)),
        failed(HOST_VIEW, 3, 0)
    );
    assert_eq!(
        with(3, |e| e.reads[0].cells[0].offset = aff(57)),
        failed(HOST_VIEW, 3, 0)
    );
    assert_eq!(
        with(2, |e| e.writes[0].write_units[0].offset = word(TABLE)),
        failed(HOST_VIEW, 2, 1)
    );
    assert_eq!(
        with(2, |e| e.writes[0].write_units[0].offset = aff(57)),
        failed(HOST_VIEW, 2, 1)
    );
    // A view of the GPU that finds its place by a host word; an unlisted buffer.
    assert_eq!(
        with(1, |e| e.reads[0].cells[0].offset = word(SLOT)),
        failed(HOST_VIEW, 1, 0)
    );
    assert_eq!(
        with(1, |e| e.reads[0].cells[0].buffer = BufferIx(7)),
        failed(HOST_VIEW, 1, 0)
    );
}

#[test]
fn an_integer_fact_about_host_words_is_refused() {
    let host = |guard| {
        if guard {
            fact(vec![word(SLOT)], aff(0))
        } else {
            fact(vec![], word(SLOT))
        }
    };
    assert_eq!(
        with(1, |e| e.int_pre.push(host(false))),
        failed(HOST_FACT, 1, 1)
    );
    assert_eq!(
        with(1, |e| e.int_pre.push(host(true))),
        failed(HOST_FACT, 1, 1)
    );
    // After an event a fact may name host words, inside their buffer: a copy says that each word it
    // moved is the word it read.
    assert_eq!(with(0, |e| e.int_post.push(host(false))), Ok(()));
    assert_eq!(with(0, |e| e.int_post.push(host(true))), Ok(()));
    let mut past = word(SLOT);
    past.words[0].1.index = lin(16);
    assert_eq!(
        with(0, |e| e.int_post.push(fact(vec![], past))),
        failed(FACT_AFTER, 0, 1)
    );
    let unboxed = AssertData::AllHold {
        rank: 2,
        bounds: vec![lin(1)],
        guards: vec![],
        conclusion: word(SLOT),
    };
    assert_eq!(
        with(0, |e| e.int_post.push(unboxed)),
        failed(FACT_AFTER, 0, 1)
    );
    let stored = AssertData::Stores {
        view: view(VALUE),
        target: target(),
    };
    assert_eq!(
        with(0, |e| e.int_post.push(stored)),
        failed(FACT_AFTER, 0, 1)
    );
    // The other kinds of fact, an unlisted buffer, and stored values.
    let distinct = AssertData::Distinct {
        rank: 1,
        bounds: vec![lin(1)],
        guards: vec![],
        value: word(SLOT),
    };
    assert_eq!(
        with(1, |e| e.int_pre = vec![distinct]),
        failed(HOST_FACT, 1, 0)
    );
    let family = |b| FamilyData {
        rank: 1,
        bounds: vec![lin(1)],
        guards: vec![],
        value: word(b),
    };
    let apart = |l, r| AssertData::Apart {
        left: family(l),
        right: family(r),
    };
    assert_eq!(with(1, |e| e.int_pre = vec![apart(TABLE, TABLE)]), Ok(()));
    assert_eq!(
        with(1, |e| e.int_pre = vec![apart(SLOT, TABLE)]),
        failed(HOST_FACT, 1, 0)
    );
    assert_eq!(
        with(1, |e| e.int_pre = vec![apart(TABLE, SLOT)]),
        failed(HOST_FACT, 1, 0)
    );
    assert_eq!(
        with(1, |e| e.int_pre = vec![fact(vec![], word(7))]),
        failed(HOST_FACT, 1, 0)
    );
    let stores = AssertData::Stores {
        view: view(VALUE),
        target: target(),
    };
    assert_eq!(
        with(1, |e| e.int_pre = vec![stores]),
        failed(HOST_FACT, 1, 0)
    );
}

#[test]
fn an_entry_fact_that_names_what_does_not_exist_is_refused() {
    let refused = |a: AssertData| {
        let mut d = deployment();
        d.plans[0].entry.push(a);
        let site = Site {
            plan: Some(0),
            ..Site::none()
        };
        let e = Refusal::Failed {
            rule: Rule::Devices,
            cause: OPEN_FACT,
            site,
            values: vec![2],
        };
        assert_eq!(check_host_static(&d, &mut 0), Err(e));
    };
    let term = |v| AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![(1, v)],
            stride_terms: vec![],
        },
        words: vec![],
    };
    // A parameter the frame does not have, a coordinate past the box, in the conclusion and in a
    // guard.
    refused(fact(vec![], term(VarData::Param(ParamIx(0)))));
    refused(fact(vec![], term(VarData::Dim(1))));
    refused(fact(vec![term(VarData::Dim(1))], aff(0)));
    // A word of an unlisted buffer, and one at an index that names no coordinate.
    refused(fact(vec![], word(7)));
    let mut far = word(TABLE);
    far.words[0].1.index.terms.push((1, VarData::Dim(3)));
    refused(fact(vec![far], aff(0)));
    // The second family of a fact about two.
    let family = |value| FamilyData {
        rank: 1,
        bounds: vec![lin(1)],
        guards: vec![],
        value,
    };
    refused(AssertData::Apart {
        left: family(word(TABLE)),
        right: family(term(VarData::Dim(1))),
    });
}

#[test]
fn an_entry_fact_without_a_word_is_refused() {
    let mut d = deployment();
    d.plans[0].entry.push(fact(vec![aff(0)], aff(1)));
    let site = Site {
        plan: Some(0),
        ..Site::none()
    };
    let e = Refusal::Failed {
        rule: Rule::Devices,
        cause: WORDLESS_FACT,
        site,
        values: vec![2],
    };
    assert_eq!(check_host_static(&d, &mut 0), Err(e));
}

#[test]
fn an_entry_fact_about_a_host_word_is_refused() {
    let checked = |a: AssertData| {
        let mut d = deployment();
        d.plans[0].entry.push(a);
        check_host_static(&d, &mut 0)
    };
    let site = Site {
        plan: Some(0),
        ..Site::none()
    };
    let refused = Err(Refusal::Failed {
        rule: Rule::Devices,
        cause: ENTRY_HOST_FACT,
        site,
        values: vec![2],
    });
    // In the conclusion, in a guard beside a device word, and in the second family of a fact about
    // two.
    assert_eq!(checked(fact(vec![], word(SLOT))), refused);
    assert_eq!(checked(fact(vec![word(SLOT)], word(TABLE))), refused);
    let family = |b| FamilyData {
        rank: 1,
        bounds: vec![lin(1)],
        guards: vec![],
        value: word(b),
    };
    assert_eq!(
        checked(AssertData::Apart {
            left: family(TABLE),
            right: family(SLOT)
        }),
        refused
    );
    assert_eq!(
        checked(AssertData::Apart {
            left: family(TABLE),
            right: family(TABLE)
        }),
        Ok(())
    );
}

#[test]
fn the_cost_is_linear_in_the_units() {
    let steps = |n: u64| {
        let mut d = deployment();
        d.plans[0].units = (0..n).map(|u| unit(u % 4)).collect();
        let mut steps = 0;
        assert_eq!(check_host_static(&d, &mut steps), Ok(()));
        steps
    };
    // The entry facts cost the same however many units there are, so compare what 4,000 more units
    // add.
    assert_eq!(steps(12000) - steps(8000), steps(8000) - steps(4000));
}
