//! Controls of `find_only_upload` (core `only_upload_writes`, or `never_written` for a table no
//! event writes): one plan whose unit 0 uploads the staged table (buffer 0) and whose units 1 and 2
//! write buffers 1 and 2. Each refusal is a one-place change of it, refused with its cause; each
//! twin moves the change off the table and passes.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_ir::each_part::{CheckExecutor, Sequential};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_verifier::only_upload::{self, find_only_upload, list_plan_events, name_tables};
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// `check_staged_tables` with the lists of `d`'s events made for it, as a start makes them.
fn check_staged_tables<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> Result<(), Refusal> {
    let lists = list_events(d, hands, steps)?;
    only_upload::check_staged_tables(d, &lists, hands, steps)
}

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn dim(k: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(k))],
        stride_terms: vec![],
    }
}

fn aff(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// A plain write of 16 bytes of buffer `b`.
fn writes(b: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(dim(0)),
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(16)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    }
}

/// A contract of one event per entry of `bs`, each writing its buffers (a kernel: no launch names a
/// peer).
fn contract(bs: Vec<Vec<u64>>) -> ContractData {
    ContractData {
        events: bs
            .into_iter()
            .map(|w| EventData {
                launches: vec![],
                preds: vec![],
                reads: vec![],
                writes: w.into_iter().map(writes).collect(),
                int_pre: vec![],
                int_post: vec![],
            })
            .collect(),
        items: aff(lin(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(k: u64) -> UnitData {
    UnitData {
        contract: ContractIx(k),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(lin(0)),
            item_index: aff(lin(0)),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// One plan, unit `u` running contract `u`, over one allocation of five 64-byte tiles: buffer `t`
/// is tile `t` for `t < 4`, and buffer 4 is tile 0 again (it shares the table's bytes).
fn dep(contracts: Vec<ContractData>) -> DeploymentData {
    let units = (0..contracts.len() as u64).map(unit).collect();
    let mut buffers: Vec<BufferData> = (0..4)
        .map(|t| BufferData {
            alloc: 0,
            first: t,
            count: 1,
        })
        .collect();
    buffers.push(BufferData {
        alloc: 0,
        first: 0,
        count: 1,
    });
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "hip:gfx90a".into(),
                },
                ordinal: 0,
            },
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
        contracts,
        plans: vec![PlanData {
            units,
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![AllocData {
                    device: 1,
                    tiles: (0..5).map(|_| lin(64)).collect(),
                }],
                buffers,
            },
            captured: None,
            hints: vec![],
        }],
    }
}

/// One launch on device `device` whose peer is `peer` (a copy).
fn copy_launch(device: u64, peer: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![0; 32],
        grid: vec![aff(lin(1))],
        block: vec![aff(lin(1))],
        peer: Some(peer),
        args: vec![],
        comm: None,
    }
}

/// An upload of buffer `b`: one event, one launch on the device (1) from the host (0).
fn upload(b: u64) -> ContractData {
    let mut k = contract(vec![vec![b]]);
    k.events[0].launches.push(copy_launch(1, 0));
    k
}

/// The base plan: unit 0 uploads the table (buffer 0), units 1 and 2 write buffers 1 and 2.
fn base() -> Vec<ContractData> {
    vec![upload(0), contract(vec![vec![1]]), contract(vec![vec![2]])]
}

fn check(ks: Vec<ContractData>, b: usize) -> Result<Option<(usize, usize)>, Refusal> {
    let d = dep(ks);
    let listed = list_plan_events(&d, 0, b, &mut 0)?;
    find_only_upload(&d, 0, b, &listed, &mut 0)
}

fn refused<T>(
    cause: &'static str,
    unit: Option<u64>,
    b: u64,
    values: Vec<i64>,
) -> Result<T, Refusal> {
    let site = Site {
        plan: Some(0),
        unit: unit.map(UnitIx),
        contract: None,
        buffer: Some(BufferIx(b)),
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

#[test]
fn the_upload_is_the_one_writer() {
    assert_eq!(check(base(), 0), Ok(Some((0, 0))));
}

#[test]
fn a_second_writer_of_the_table_is_refused_and_its_twin_passes() {
    let mut ks = base();
    ks[2] = contract(vec![vec![2, 0]]);
    assert_eq!(
        check(ks, 0),
        refused(
            "two events write a staged table's buffer",
            Some(2),
            0,
            vec![0, 0, 2, 0]
        )
    );
    // The twin writes another buffer of the same allocation instead.
    let mut ks = base();
    ks[2] = contract(vec![vec![2, 3]]);
    assert_eq!(check(ks, 0), Ok(Some((0, 0))));
}

#[test]
fn a_writer_through_another_buffer_on_the_same_tile_is_refused() {
    // Buffer 4 is another name for tile 0: a write through it writes the table's bytes.
    let mut ks = base();
    ks[1] = contract(vec![vec![4]]);
    assert_eq!(
        check(ks, 0),
        refused(
            "two events write a staged table's buffer",
            Some(1),
            0,
            vec![0, 0, 1, 0]
        )
    );
}

#[test]
fn a_second_event_of_the_upload_unit_is_a_second_writer() {
    let mut ks = base();
    ks[0] = contract(vec![vec![0], vec![0]]);
    assert_eq!(
        check(ks, 0),
        refused(
            "two events write a staged table's buffer",
            Some(0),
            0,
            vec![0, 0, 0, 1]
        )
    );
    // The one writer must be event 0 of an upload. Here it is event 1 of a unit that is no upload.
    let mut ks = base();
    ks[0] = contract(vec![vec![3], vec![0]]);
    assert_eq!(
        check(ks, 0),
        refused(
            "a staged table's one writer is no upload",
            Some(0),
            0,
            vec![1]
        )
    );
}

/// An inbox the host stages before the record: no event writes it, so its words are the entry's
/// throughout.
#[test]
fn a_table_no_event_writes_is_accepted() {
    assert_eq!(check(base(), 3), Ok(None));
}

#[test]
fn a_table_outside_the_frame_is_refused() {
    assert_eq!(
        check(base(), 9),
        refused(
            "a staged table names a buffer outside the frame",
            None,
            9,
            vec![]
        )
    );
}

#[test]
fn an_event_outside_the_frame_is_refused() {
    let mut ks = base();
    ks[1] = contract(vec![vec![9]]);
    assert_eq!(
        check(ks, 0),
        refused("an event's tiles cannot be listed", Some(1), 0, vec![0])
    );
}

// ---------------------------------------------------------------- check_staged_tables
/// The base plan, where unit 2's item key reads word `p` of buffer `t` (a pick table) and its
/// port's pin a word of `pin`.
fn naming(t: u64, pin: u64) -> DeploymentData {
    let mut d = dep(base());
    let w = |b: u64| AffineData {
        linear: lin(0),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(b),
                index: dim(0),
                kind: WordKindData::I32,
            },
        )],
    };
    d.plans[0].units[2].binding.item_index = w(t);
    d.plans[0].units[2].binding.inputs.push(TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(lin(-2)),
        index: w(t),
        element: aff(dim(2)),
        pin: Some(PinData {
            guards: vec![w(pin)],
            count: lin(1),
        }),
    });
    d
}

fn staged(d: &DeploymentData) -> Result<(), Refusal> {
    check_staged_tables(d, &Sequential, &mut 0)
}

#[test]
fn the_tables_names_load_are_listed_once() {
    assert_eq!(
        {
            let d = naming(0, 1);
            name_tables(&d, 0)
        },
        vec![0, 1]
    );
    assert_eq!(
        {
            let d = naming(0, 0);
            name_tables(&d, 0)
        },
        vec![0]
    );
}

#[test]
fn a_table_written_by_its_upload_only_passes() {
    // The item key and the pin read the upload's table (buffer 0), or an inbox no event writes
    // (buffer 3).
    assert_eq!(staged(&naming(0, 0)), Ok(()));
    assert_eq!(staged(&naming(0, 3)), Ok(()));
}

#[test]
fn a_name_over_a_buffer_a_kernel_writes_is_refused() {
    // Buffer 1 is written by unit 1, a kernel: a pin that reads it is refused.
    assert_eq!(
        staged(&naming(0, 1)),
        refused(
            "a staged table's one writer is no upload",
            Some(1),
            1,
            vec![0]
        )
    );
}

#[test]
fn a_named_table_with_a_second_writer_is_refused() {
    let mut d = naming(0, 0);
    d.contracts[2] = contract(vec![vec![2, 0]]);
    assert_eq!(
        staged(&d),
        refused(
            "two events write a staged table's buffer",
            Some(2),
            0,
            vec![0, 0, 2, 0]
        )
    );
}

/// A name over an inbox (no event writes buffer 3) is accepted.
#[test]
fn a_named_table_no_event_writes_is_accepted() {
    assert_eq!(staged(&naming(3, 0)), Ok(()));
}

#[test]
fn a_name_loading_outside_the_frame_is_refused() {
    assert_eq!(
        staged(&naming(0, 9)),
        refused(
            "a name loads a word from a buffer outside the frame",
            None,
            9,
            vec![]
        )
    );
}

/// The base plan, where unit 2's contract has two body nodes, and the last operand of the last one
/// takes values of other items by a term over a word of buffer `t`: `of` makes it of that term.
fn by_term(t: u64, of: fn(AffineData) -> OperandData) -> DeploymentData {
    let mut d = dep(base());
    let term = AffineData {
        linear: lin(-1),
        words: vec![(
            -1,
            WordData {
                buffer: BufferIx(t),
                index: dim(3),
                kind: WordKindData::I32,
            },
        )],
    };
    let node = |args| BodyNodeData {
        op: 0,
        args,
        len: aff(lin(1)),
    };
    d.contracts[2].body = vec![
        node(vec![OperandData::Input(0)]),
        node(vec![OperandData::Body(0), of(term)]),
    ];
    d
}

/// The last operand goes on from the item before it.
fn going_on(t: u64) -> DeploymentData {
    by_term(t, |cont| OperandData::Carry {
        init: 0,
        body: 0,
        cont,
    })
}

/// The last operand reads the items up to its own after its port.
fn extended(t: u64) -> DeploymentData {
    by_term(t, |count| OperandData::Extended {
        init: 0,
        body: 0,
        count,
        own: OwnItemsData::up_to_reader(),
    })
}

/// The same, and the word tells which item the last of them is.
fn ends_by(t: u64) -> DeploymentData {
    by_term(t, |last| OperandData::Extended {
        init: 0,
        body: 0,
        count: aff(lin(1)),
        own: OwnItemsData { last, every: 1 },
    })
}

/// The tables that a carry operand's term, or the count or the last item of an extended operand,
/// reads are named like those of a member count: an upload's or an inbox passes, one that a kernel
/// writes is refused, and so is one with a second writer.
#[test]
fn an_operands_term_over_a_buffer_a_kernel_writes_is_refused() {
    for form in [going_on, extended, ends_by] {
        operands_term_is_an_uploads(form);
    }
}

fn operands_term_is_an_uploads(form: fn(u64) -> DeploymentData) {
    let d = form(3);
    assert_eq!(name_tables(&d, 0), vec![3]);
    assert_eq!((staged(&d), staged(&form(0))), (Ok(()), Ok(())));
    assert_eq!(
        staged(&form(1)),
        refused(
            "a staged table's one writer is no upload",
            Some(1),
            1,
            vec![0]
        )
    );
    let mut d = form(0);
    d.contracts[1] = contract(vec![vec![1, 0]]);
    assert_eq!(
        staged(&d),
        refused(
            "two events write a staged table's buffer",
            Some(1),
            0,
            vec![0, 0, 1, 0]
        )
    );
    assert_eq!(
        staged(&form(9)),
        refused(
            "a name loads a word from a buffer outside the frame",
            None,
            9,
            vec![]
        )
    );
}

// ---------------------------------------------------------------- A count of closed blocks
/// Entry `at` of the i32 table `t`, with the terms `terms` of its index.
fn entry(t: u64, at: i64, terms: Vec<(i64, VarData)>) -> WordData {
    WordData {
        buffer: BufferIx(t),
        index: LinearData {
            constant: at,
            terms,
            stride_terms: vec![],
        },
        kind: WordKindData::I32,
    }
}

fn sum(constant: i64, dims: &[(i64, u64)], words: Vec<(i64, WordData)>) -> AffineData {
    let terms = dims.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect();
    AffineData {
        linear: LinearData {
            constant,
            terms,
            stride_terms: vec![],
        },
        words,
    }
}

fn param(p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    }
}

/// The base plan, where unit 2 reads packed rows: at most 12 token rows of 4 requests, 3 pages a
/// request with 2 rows each. Row `t` reads the blocks of `block` positions that are closed at its
/// own one, `closed[t]` of them; that table is buffer `t`, the starts are the upload's (buffer 0)
/// and the lengths an inbox (buffer 3). The facts of its first event fix the count.
fn counting(t: u64, block: i64) -> DeploymentData {
    let mut d = dep(base());
    let at = |t, more, dim| entry(t, more, vec![(1, VarData::Dim(dim))]);
    let own = |s| {
        vec![
            sum(0, &[(1, 0)], vec![(-1, at(0, 0, s))]),
            sum(-1, &[(-1, 0)], vec![(1, at(0, 1, s))]),
        ]
    };
    let pin = || {
        Some(PinData {
            guards: own(3),
            count: param(1),
        })
    };
    let mut guards = own(3);
    guards.push(sum(-1, &[(-1, 1)], vec![(1, at(t, 0, 0))]));
    guards.extend([
        sum(0, &[(1, 1), (-2, 4), (-1, 5)], vec![]),
        sum(0, &[(-1, 1), (2, 4), (1, 5)], vec![]),
    ]);
    let bounds = vec![param(0), lin(6), lin(2), param(1), lin(3), lin(2)];
    let view = ViewData {
        rank: 6,
        bounds,
        guards,
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    };
    let all = |bounds: Vec<LinearData>, guards, conclusion| AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    };
    let rows = |conclusion| all(vec![param(0), param(1)], own(1), conclusion);
    d.plans[0].frame.params = vec![(1, 12), (1, 4)];
    let k = &mut d.contracts[2];
    k.items = aff(param(0));
    k.inputs = vec![PortData {
        view,
        members: sum(0, &[], vec![(1, at(t, 0, 0))]),
        zero: vec![],
        mirror: None,
        pin: pin(),
    }];
    k.events[0].int_pre = vec![
        all(
            vec![lin(4)],
            vec![],
            sum(0, &[], vec![(1, at(0, 1, 0)), (-1, at(0, 0, 0))]),
        ),
        all(vec![], vec![], sum(0, &[], vec![(-1, entry(0, 0, vec![]))])),
        all(
            vec![],
            vec![],
            AffineData {
                linear: LinearData {
                    terms: vec![(-1, VarData::Param(ParamIx(0)))],
                    ..lin(0)
                },
                words: vec![(1, entry(0, 0, vec![(1, VarData::Param(ParamIx(1)))]))],
            },
        ),
        all(
            vec![param(1)],
            vec![],
            sum(
                0,
                &[],
                vec![(1, at(3, 0, 0)), (-1, at(0, 1, 0)), (1, at(0, 0, 0))],
            ),
        ),
        all(
            vec![lin(4)],
            vec![],
            sum(6 * block, &[], vec![(-1, at(3, 0, 0))]),
        ),
        all(vec![param(0)], vec![], sum(0, &[], vec![(1, at(t, 0, 0))])),
        rows(sum(
            1,
            &[(1, 0)],
            vec![(1, at(3, 0, 1)), (-1, at(0, 1, 1)), (-block, at(t, 0, 0))],
        )),
        rows(sum(
            block - 2,
            &[(-1, 0)],
            vec![(-1, at(3, 0, 1)), (1, at(0, 1, 1)), (block, at(t, 0, 0))],
        )),
    ];
    d.plans[0].units[2].binding.inputs = vec![TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(dim(3)),
        index: sum(block - 1, &[(block, 1)], vec![]),
        element: aff(dim(2)),
        pin: pin(),
    }];
    d
}

const NO_UPLOAD: &str = "a staged table's one writer is no upload";

/// The count of closed blocks may be a kernel's word, since the unit's own facts fix it. With a
/// fact gone, under the name of other blocks or of each position, or where a block is one position,
/// it may not. The name alone gives nothing: an ordinary count over lengths that a kernel wrote is
/// refused under the ends of blocks too, and so is a port of another form.
#[test]
fn a_count_of_closed_blocks_may_be_a_kernels_word() {
    type Edit = fn(&mut DeploymentData, i64);
    let edits: [(&str, Edit); 6] = [
        ("a fact gone", |d, _| {
            drop(d.contracts[2].events[0].int_pre.pop())
        }),
        ("the end of a longer block", |d, k| {
            d.plans[0].units[2].binding.inputs[0].index = sum(2 * k - 1, &[(2 * k, 1)], vec![])
        }),
        ("each position", |d, _| {
            d.plans[0].units[2].binding.inputs[0].index = aff(dim(1))
        }),
        ("one place before the end", |d, _| {
            d.plans[0].units[2].binding.inputs[0].index.linear.constant -= 1
        }),
        ("an ordinary count", |d, _| {
            let words = || {
                vec![
                    (1, entry(1, 0, vec![(1, VarData::Dim(3))])),
                    (-1, entry(0, 1, vec![(1, VarData::Dim(3))])),
                ]
            };
            let port = &mut d.contracts[2].inputs[0];
            port.members = sum(1, &[(1, 0)], words());
            port.view.guards[2] = sum(0, &[(1, 0), (-1, 1)], words());
        }),
        ("no read of pages", |d, _| {
            d.contracts[2].inputs[0].view.rank = 3
        }),
    ];
    for block in [2, 4, 128] {
        let d = counting(1, block);
        assert_eq!(name_tables(&d, 0), vec![0, 3]);
        assert_eq!(staged(&d), Ok(()));
        for (what, edit) in edits {
            let mut d = counting(1, block);
            edit(&mut d, block);
            assert_eq!(
                staged(&d),
                refused(NO_UPLOAD, Some(1), 1, vec![0]),
                "{what}, blocks of {block}"
            );
        }
    }
    assert_eq!(
        staged(&counting(1, 1)),
        refused(NO_UPLOAD, Some(1), 1, vec![0])
    );
    assert_eq!(staged(&counting(0, 1)), Ok(()));
}

/// The count is as good as the lengths that its facts name: lengths that a kernel writes are
/// refused, and so are starts, though no name loads the lengths.
#[test]
fn the_lengths_behind_a_count_of_closed_blocks_are_an_uploads() {
    let mut d = counting(1, 4);
    d.contracts[1].events[0].writes.push(writes(3));
    assert_eq!(staged(&d), refused(NO_UPLOAD, Some(1), 3, vec![0]));
    let mut d = counting(1, 4);
    d.contracts[1].events[0].writes.push(writes(0));
    // The starts have their upload, by event 0 of unit 0, so event 0 of unit 1 is a second writer.
    assert_eq!(
        staged(&d),
        refused(
            "two events write a staged table's buffer",
            Some(1),
            0,
            vec![0, 0, 1, 0]
        )
    );
}

/// [`counting`] on one GPU of several: the step has its rows by parameter 0, and unit 2 has row
/// `first` onwards of them, as many as parameter 2 says. It names its row `t` as `t + first`; its
/// table of closed blocks (buffer 1, a kernel's) has one place for each row of its own. Unit 1
/// leaves each fact that unit 2 starts with, and the step's own five beside them.
fn counting_on_a_card(block: i64, first: i64) -> DeploymentData {
    let mut d = counting(1, block);
    let moved = |a: &mut AffineData| {
        let by: i64 = a
            .linear
            .terms
            .iter()
            .filter(|t| matches!(t.1, VarData::Dim(0)))
            .map(|t| t.0)
            .sum();
        a.linear.constant += by * first;
    };
    d.plans[0].frame.params.push((0, 12));
    let (own, mut left) = (param(2), vec![]);
    let k = &mut d.contracts[2];
    k.items = aff(own.clone());
    let port = &mut k.inputs[0];
    port.view.bounds[0] = own.clone();
    // The count's guard, the third, reads the card's own table at its own row.
    for g in [0, 1] {
        moved(&mut port.view.guards[g]);
    }
    for a in port.pin.iter_mut().flat_map(|p| &mut p.guards) {
        moved(a);
    }
    for f in &mut k.events[0].int_pre {
        if let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = f
        {
            let rows = |b: &LinearData| matches!(b.terms[..], [(1, VarData::Param(ParamIx(0)))]);
            if bounds.first().is_some_and(rows) {
                bounds[0] = own.clone();
                guards.iter_mut().for_each(moved);
                moved(conclusion);
            }
        }
        left.push(f.clone());
    }
    let rows_are_the_steps = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(LinearData {
            constant: -first,
            terms: vec![
                (1, VarData::Param(ParamIx(0))),
                (-1, VarData::Param(ParamIx(2))),
            ],
            stride_terms: vec![],
        }),
    };
    k.events[0].int_pre.push(rows_are_the_steps.clone());
    left.push(rows_are_the_steps);
    let n = left.len() as u64;
    d.contracts[1].events[0].int_post = left;
    let x = &mut d.plans[0].units[2];
    // Group -2: its items are batch tokens.
    x.binding.item_group = aff(lin(-2));
    x.binding.item_index = aff(LinearData {
        constant: first,
        ..dim(0)
    });
    for a in x.binding.inputs[0]
        .pin
        .iter_mut()
        .flat_map(|p| &mut p.guards)
    {
        moved(a);
    }
    x.int_srcs = vec![EventFactSourcesData {
        srcs: (0..n)
            .map(|index| SrcData::Post {
                unit: 1,
                event: 0,
                index,
            })
            .collect(),
    }];
    d
}

/// Of a GPU's unit the count of closed blocks is asked as the step's: its own table is a kernel's
/// word, and the lengths that the facts name are asked for in its place. With nobody who says that
/// its rows are the step's, without a fact that ties its count to the step's tables, or with one
/// row of the count's fact beside its own, the count is a kernel's word that nothing fixes.
#[test]
fn a_cards_count_of_closed_blocks_may_be_a_kernels_word() {
    type Edit = fn(&mut DeploymentData);
    fn without(d: &mut DeploymentData, at: usize) {
        d.contracts[2].events[0].int_pre.remove(at);
        d.contracts[1].events[0].int_post.remove(at);
        d.plans[0].units[2].int_srcs[0].srcs.pop();
    }
    fn of_row(d: &mut DeploymentData, at: usize, by: i64) {
        let shift = |f: &mut AssertData| {
            if let AssertData::AllHold { guards, .. } = f {
                guards[0].linear.constant += by;
                guards[1].linear.constant -= by;
            }
        };
        shift(&mut d.contracts[2].events[0].int_pre[at]);
        shift(&mut d.contracts[1].events[0].int_post[at]);
    }
    let liars: [(&str, Edit); 8] = [
        ("its items are no batch tokens", |d| {
            d.plans[0].units[2].binding.item_group = aff(lin(0))
        }),
        ("nobody says that its rows are the step's", |d| {
            without(d, 8)
        }),
        ("the count has no lower end", |d| without(d, 7)),
        ("the count has no upper end", |d| without(d, 6)),
        ("the count's fact is of the next row", |d| of_row(d, 6, 1)),
        ("its name begins at another row", |d| {
            d.plans[0].units[2].binding.item_index.linear.constant += 1
        }),
        ("its read begins at another row", |d| {
            d.contracts[2].inputs[0].view.guards[0].linear.constant += 1
        }),
        ("the count is of the next row", |d| {
            let port = &mut d.contracts[2].inputs[0];
            port.members.words[0].1.index.constant += 1;
        }),
    ];
    for (block, first) in [(2, 0), (4, 3), (128, 8)] {
        let d = counting_on_a_card(block, first);
        assert_eq!(name_tables(&d, 0), vec![0, 3], "from row {first}");
        assert_eq!(staged(&d), Ok(()), "from row {first}");
        for (what, edit) in liars {
            let mut d = counting_on_a_card(block, first);
            edit(&mut d);
            assert_eq!(
                staged(&d),
                refused(NO_UPLOAD, Some(1), 1, vec![0]),
                "{what}, from row {first}"
            );
        }
        // The lengths behind the count are asked for: a kernel that writes them is refused.
        let mut d = counting_on_a_card(block, first);
        d.contracts[1].events[0].writes.push(writes(3));
        assert_eq!(staged(&d), refused(NO_UPLOAD, Some(1), 3, vec![0]));
    }
}

/// One use is left out, and never its buffer: the buffer that holds the count is refused where a
/// key, a name, a pin, a carry's term, an ordinary count or another unit loads it too, whether it
/// stands before the count's use or after it.
#[test]
fn a_second_use_of_the_counts_buffer_is_refused() {
    type Edit = fn(&mut DeploymentData);
    fn word() -> AffineData {
        sum(0, &[], vec![(1, entry(1, 0, vec![(1, VarData::Dim(0))]))])
    }
    /// A port that counts through the same word, under the name of each position.
    fn plain_count(d: &mut DeploymentData, unit: usize, at: usize) {
        let mut from = counting(1, 1);
        d.contracts[unit]
            .inputs
            .insert(at, from.contracts[2].inputs.remove(0));
        d.plans[0].units[unit]
            .binding
            .inputs
            .insert(at, from.plans[0].units[2].binding.inputs.remove(0));
    }
    let edits: [(&str, Edit); 8] = [
        ("the items' key", |d| {
            d.plans[0].units[2].binding.item_index = word()
        }),
        ("the group of the port's own name", |d| {
            d.plans[0].units[2].binding.inputs[0].group = word()
        }),
        ("the pin of the port's own name", |d| {
            d.plans[0].units[2].binding.inputs[0].pin = Some(PinData {
                guards: vec![word()],
                count: lin(1),
            });
        }),
        ("a carry's term", |d| {
            d.contracts[2].body = going_on(1).contracts[2].body.clone()
        }),
        ("an ordinary count behind it", |d| plain_count(d, 2, 1)),
        ("an ordinary count before it", |d| plain_count(d, 2, 0)),
        ("an ordinary count of an earlier unit", |d| {
            plain_count(d, 1, 0)
        }),
        ("a count without a name", |d| {
            let port = d.contracts[2].inputs[0].clone();
            d.contracts[2].inputs.push(port);
        }),
    ];
    for (what, edit) in edits {
        let mut d = counting(1, 4);
        edit(&mut d);
        assert_eq!(
            staged(&d),
            refused(NO_UPLOAD, Some(1), 1, vec![0]),
            "{what}"
        );
    }
}

// ---------------------------------------------------------------- The one writer is an upload
#[test]
fn a_kernel_as_the_one_writer_is_refused() {
    let mut ks = base();
    ks[0] = contract(vec![vec![0]]);
    assert_eq!(
        check(ks, 0),
        refused(
            "a staged table's one writer is no upload",
            Some(0),
            0,
            vec![0]
        )
    );
}

#[test]
fn a_copy_from_another_device_as_the_one_writer_is_refused() {
    // A device-to-device copy (peer 1, not a host) writes the table.
    let mut ks = base();
    ks[0].events[0].launches[0] = copy_launch(1, 1);
    assert_eq!(
        check(ks, 0),
        refused(
            "a staged table's one writer is no upload",
            Some(0),
            0,
            vec![0]
        )
    );
}
