//! Stored values across plans (`check_kept_stated`): a plan that writes where another plan's entry
//! says a value is kept must state that value at its exit. Plan 0 serves: it reads the rows of
//! earlier records and adds its own. Plan 1 writes something else.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::each_part::Sequential;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::kept_stated::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// Buffers: the cached positions, a second part of their allocation, and an allocation of its own.
const KEPT: u64 = 0;
const BESIDE: u64 = 1;
const OTHER: u64 = 2;
/// A buffer in host memory.
const HOST: u64 = 3;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// `rows` rows of buffer `b`.
fn view(b: u64, rows: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: plain(lin(0, vec![(2, VarData::Dim(0))])),
        width: 2,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(rows, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// `rows` rows of buffer `b` hold node `node`, row `i` named `(0, i)`.
fn stored(b: u64, rows: i64, node: u64) -> AssertData {
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        group: plain(lin(0, vec![])),
        index: plain(lin(0, vec![(1, VarData::Dim(0))])),
        element: plain(lin(0, vec![])),
        pin: None,
    };
    AssertData::Stores {
        view: view(b, rows),
        target,
    }
}

/// A plan of one unit that runs contract `k`.
fn plan(k: u64, entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    let none = || plain(lin(0, vec![]));
    let binding = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    let tiles = || vec![lin(64, vec![]), lin(64, vec![])];
    let buffer = |alloc, first| BufferData {
        alloc,
        first,
        count: 1,
    };
    PlanData {
        units: vec![UnitData {
            contract: ContractIx(k),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }],
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: [1, 1, 0]
                .iter()
                .map(|device| AllocData {
                    device: *device,
                    tiles: tiles(),
                })
                .collect(),
            buffers: vec![buffer(0, 0), buffer(0, 1), buffer(1, 0), buffer(2, 0)],
        },
        captured: None,
        hints: vec![],
    }
}

/// A contract that writes into buffer `b`.
fn writes(b: u64) -> ContractData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![view(b, 4)],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: plain(lin(1, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// Plan 0 writes the cached positions, enters with four of them and leaves with `left`; plan 1
/// writes buffer `b`.
fn check(left: Vec<AssertData>, b: u64) -> Result<(), Refusal> {
    check_from(stored(KEPT, 4, 7), left, b)
}

/// The same with another entry fact.
fn check_from(entry: AssertData, left: Vec<AssertData>, b: u64) -> Result<(), Refusal> {
    check_kept_stated(&deployment(entry, left, b), &Sequential, &mut 0)
}

fn deployment(entry: AssertData, left: Vec<AssertData>, b: u64) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        // Row 0 is the host.
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "cpu".into(),
                },
                ordinal: 0,
            },
        ],
        reference_graph: GraphData {
            nodes: vec![
                NodeData {
                    op: 0,
                    inputs: vec![],
                },
                NodeData {
                    op: 1,
                    inputs: vec![],
                },
            ],
            kinds: vec![OpKindData::ClientInput, OpKindData::Weight],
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
        contracts: vec![writes(KEPT), writes(b)],
        plans: vec![plan(0, vec![entry], left), plan(1, vec![], vec![])],
    }
}

/// Refused at plan 0's entry fact 0, by plan `p`.
fn not_stated(p: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NOT_STATED,
        site,
        values: vec![0, p],
    })
}

/// The exit speaks of more rows than the entry: the box is not compared.
#[test]
fn the_writer_states_what_it_leaves() {
    assert_eq!(
        check(vec![stored(OTHER, 4, 7), stored(KEPT, 8, 7)], OTHER),
        Ok(())
    );
}

#[test]
fn a_writer_without_an_exit_fact_is_refused() {
    assert_eq!(check(vec![], OTHER), not_stated(0));
}

#[test]
fn an_exit_fact_of_another_value_is_refused() {
    assert_eq!(check(vec![stored(KEPT, 8, 6)], OTHER), not_stated(0));
}

#[test]
fn an_exit_fact_in_other_cells_is_refused() {
    assert_eq!(check(vec![stored(BESIDE, 8, 7)], OTHER), not_stated(0));
}

/// The step's name may be written another way: the plan leaves its own row `(-2, i)`, and the next
/// record reads the row before, `(0, i)`.
#[test]
fn another_name_for_the_step_passes() {
    let mut left = stored(KEPT, 8, 7);
    if let AssertData::Stores { target, .. } = &mut left {
        target.group = plain(lin(-2, vec![]));
    }
    assert_eq!(check(vec![left], OTHER), Ok(()));
}

/// Plan 1 writes another buffer, in the allocation of the cached positions.
#[test]
fn a_write_beside_the_kept_rows_is_refused() {
    assert_eq!(check(vec![stored(KEPT, 8, 7)], BESIDE), not_stated(1));
}

/// Refused at plan 0's entry fact 0 for `cause`, by plan `p`.
fn refused(cause: &'static str, p: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![0, p],
    })
}

/// Node 0 is a client's input: in host memory it arrives with each record (client ingress), whoever
/// writes there between.
#[test]
fn a_requests_words_in_host_memory_are_not_kept() {
    assert_eq!(check_from(stored(HOST, 4, 0), vec![], HOST), Ok(()));
}

/// On a device the same leaf is kept like any value, and so is another node in host memory.
#[test]
fn an_input_on_a_device_and_another_value_on_the_host_are_kept() {
    assert_eq!(check_from(stored(KEPT, 4, 0), vec![], OTHER), not_stated(0));
    assert_eq!(check_from(stored(HOST, 4, 7), vec![], HOST), not_stated(1));
}

/// Node 1 is a weight: its file in host memory is read by the plan that loads it. That plan must
/// not write there; no other plan need have the buffer.
#[test]
fn a_weights_file_is_left_alone_by_its_reader() {
    assert_eq!(check_from(stored(HOST, 4, 1), vec![], OTHER), Ok(()));
    let mut d = deployment(stored(HOST, 4, 1), vec![], OTHER);
    d.plans[1].frame.buffers.truncate(3);
    assert_eq!(check_kept_stated(&d, &Sequential, &mut 0), Ok(()));
    d.contracts[0] = writes(HOST);
    assert_eq!(
        check_kept_stated(&d, &Sequential, &mut 0),
        refused(CAUSE_FILE_WRITTEN, 0)
    );
}

/// Plan 1 numbers the buffers another way: it writes the cached positions under number 2, and its
/// buffer 0 is one that it leaves alone.
#[test]
fn a_plan_that_renumbers_the_kept_buffer_is_refused() {
    let mut d = deployment(stored(KEPT, 4, 7), vec![stored(KEPT, 8, 7)], OTHER);
    d.plans[1].frame.buffers.swap(0, 2);
    assert_eq!(
        check_kept_stated(&d, &Sequential, &mut 0),
        refused(CAUSE_NOT_ALIKE, 1)
    );
}

/// So is a plan without the buffer, one that takes another part of the allocation, and one whose
/// allocation has other tiles.
#[test]
fn a_plan_without_the_same_buffer_is_refused() {
    let honest = || deployment(stored(OTHER, 4, 7), vec![], KEPT);
    assert_eq!(check_kept_stated(&honest(), &Sequential, &mut 0), Ok(()));
    let changes: [fn(&mut FrameData); 4] = [
        |f| f.buffers.truncate(2),
        |f| f.buffers[2].first = 1,
        |f| f.allocs[1].tiles[0].constant = 32,
        |f| f.allocs[1].device = 0,
    ];
    for change in changes {
        let mut d = honest();
        change(&mut d.plans[1].frame);
        assert_eq!(
            check_kept_stated(&d, &Sequential, &mut 0),
            refused(CAUSE_NOT_ALIKE, 1)
        );
    }
}

/// A write into a buffer that the frame does not have: what the plan writes is not known.
#[test]
fn a_write_into_a_missing_buffer_is_refused() {
    let site = Site {
        plan: Some(1),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    let missing = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_KEPT_INDEX,
        site,
        values: vec![],
    };
    assert_eq!(check(vec![stored(KEPT, 8, 7)], 9), Err(missing));
}

/// An integer entry fact that reads a word of buffer `b` (a page table): the row at index 0 is
/// below 64.
fn word_fact(b: u64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0, vec![]),
        kind: WordKindData::U32,
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(64, vec![]),
            words: vec![(-1, word)],
        },
    }
}

/// Every plan must have the buffer whose words an integer entry fact reads, so that every record
/// gives it one address: a plan without it, or with another buffer under its number, is refused.
#[test]
fn a_plan_without_the_buffer_an_integer_entry_fact_reads_is_refused() {
    let honest = || deployment(word_fact(OTHER), vec![], KEPT);
    assert_eq!(check_kept_stated(&honest(), &Sequential, &mut 0), Ok(()));
    let changes: [fn(&mut FrameData); 2] = [
        |f| f.buffers.truncate(2),
        |f| f.allocs[1].tiles[0].constant = 32,
    ];
    for change in changes {
        let mut d = honest();
        change(&mut d.plans[1].frame);
        assert_eq!(
            check_kept_stated(&d, &Sequential, &mut 0),
            refused(CAUSE_NOT_ALIKE, 1)
        );
    }
}

/// A value that a copy finds in buffer `b`: it names its row by a parameter, and its place by none.
fn host_fact(b: u64) -> AssertData {
    let mut a = stored(b, 4, 7);
    if let AssertData::Stores { target, .. } = &mut a {
        target.group = plain(lin(0, vec![(1, VarData::Param(ParamIx(0)))]));
    }
    a
}

/// **A slot of the host's memory is another plan's to number as it likes**: a value that a copy
/// finds there asks nothing of the others. On the card it does.
#[test]
fn a_host_cache_value_asks_nothing_of_another_plan() {
    let changes: [fn(&mut FrameData); 2] = [
        |f| f.buffers.truncate(2),
        |f| f.allocs[2].tiles[0].constant = 32,
    ];
    for change in changes {
        let mut d = deployment(host_fact(HOST), vec![], KEPT);
        change(&mut d.plans[1].frame);
        assert_eq!(check_kept_stated(&d, &Sequential, &mut 0), Ok(()));
    }
    let mut d = deployment(host_fact(OTHER), vec![], KEPT);
    d.plans[1].frame.buffers.truncate(2);
    assert_eq!(
        check_kept_stated(&d, &Sequential, &mut 0),
        refused(CAUSE_NOT_ALIKE, 1)
    );
    // A value in the host's memory that names its row by no parameter is no copy's.
    let mut d = deployment(stored(HOST, 4, 7), vec![], KEPT);
    d.plans[1].frame.buffers.truncate(2);
    assert_eq!(
        check_kept_stated(&d, &Sequential, &mut 0),
        refused(CAUSE_NOT_ALIKE, 1)
    );
}

/// **Values that stand in another order at another plan's end are found without a walk over all of
/// them.** Two plans of four GPUs keep the same values, GPU by GPU: the one from the first GPU on,
/// the other from the third. Each GPU's values are in one order.
#[test]
fn values_of_another_order_cost_no_walk_each() {
    const EACH: u64 = 100;
    let from = |gpu: u64| -> Vec<AssertData> {
        (0..4 * EACH)
            .map(|i| stored(KEPT, 4, 1000 + (i + gpu * EACH) % (4 * EACH)))
            .collect()
    };
    let mut d = deployment(stored(KEPT, 4, 1000), vec![], KEPT);
    let [first, second] = &mut d.plans[..] else {
        panic!("two plans")
    };
    (first.entry, first.exit) = (from(0), from(0));
    (second.entry, second.exit) = (from(2), from(2));
    let mut steps = 0;
    assert_eq!(check_kept_stated(&d, &Sequential, &mut steps), Ok(()));
    // 1,600 questions, and at most two walks of a pair of plans to the place where the order
    // breaks.
    println!("{steps} steps");
    assert!(steps < 20 * 4 * EACH, "{steps} steps");
    // One value less at the end of the second plan is still found out, wherever it stood: by the
    // first plan's fact about it, whose number is the value's own.
    for gone in [0, 199, 200, 399] {
        let mut lacks = d.clone();
        lacks.plans[1].exit.remove(gone);
        let Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: CAUSE_NOT_STATED,
            site,
            values,
        }) = check_kept_stated(&lacks, &Sequential, &mut 0)
        else {
            panic!("value {gone} is not missed")
        };
        assert_eq!(
            (site.plan, values),
            (Some(0), vec![((gone + 200) % 400) as i64, 1])
        );
    }
}

/// `plans` plans that keep the same 50 values, all of them written by each and stated at each one's
/// end.
fn many_plans(plans: usize) -> DeploymentData {
    let kept: Vec<AssertData> = (0..50).map(|i| stored(KEPT, 4, 1000 + i)).collect();
    let mut d = deployment(stored(KEPT, 4, 1000), vec![], KEPT);
    d.plans = vec![plan(0, kept.clone(), kept); plans];
    d
}

/// A value that many plans keep is asked once of each plan: twice the plans are twice the
/// questions, not four times.
#[test]
fn a_value_that_many_plans_keep_is_asked_once_of_each() {
    let steps = |plans| {
        let mut steps = 0;
        let r = check_kept_stated(&many_plans(plans), &Sequential, &mut steps);
        assert_eq!(r, Ok(()));
        steps
    };
    let (some, twice) = (steps(20), steps(40));
    println!("{some} and {twice} steps");
    assert!(2 * twice < 5 * some, "{some} and {twice} steps");
}

/// What the last plan alone has is asked of all others: a value that nobody else keeps, and the
/// kept buffer in another allocation.
#[test]
fn a_fact_of_the_last_plan_alone_is_asked() {
    let mut own = many_plans(20);
    own.plans[19].entry.push(stored(KEPT, 4, 5000));
    let site = Site {
        plan: Some(19),
        ..Site::none()
    };
    assert_eq!(
        check_kept_stated(&own, &Sequential, &mut 0),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: CAUSE_NOT_STATED,
            site,
            values: vec![50, 0],
        })
    );
    let mut moved = many_plans(20);
    moved.plans[19].frame.buffers.swap(0, 2);
    let Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NOT_ALIKE,
        ..
    }) = check_kept_stated(&moved, &Sequential, &mut 0)
    else {
        panic!("a plan with the kept buffer elsewhere passes")
    };
}
