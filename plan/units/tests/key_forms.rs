//! Rule `KeyForms` (`check_key_forms`) on one small plan: a weight, a value computed from it and a
//! value computed from that one. Each refusal is asserted whole. The real plans are in the plan
//! tests of `coral-test-plans`.
#![allow(
    clippy::panic,
    clippy::result_large_err,
    reason = "a test's own helpers fail by panicking and return the refusal"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::derive_expansions;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_units::key_forms::*;
use coral_plan_units::key_plans::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

const TOKENS: u64 = 1;
const PICKS: u64 = 2;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn number(c: i64) -> AffineData {
    AffineData {
        linear: linear(c, vec![]),
        words: vec![],
    }
}

fn variable(v: VarData) -> AffineData {
    AffineData {
        linear: linear(0, vec![(1, v)]),
        words: vec![],
    }
}

fn count(p: u64) -> AffineData {
    variable(VarData::Param(ParamIx(p)))
}

fn item() -> AffineData {
    variable(VarData::Dim(0))
}

/// The token that word `W[item]` names.
fn picked() -> AffineData {
    let word = WordData {
        buffer: BufferIx(0),
        index: linear(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: linear(0, vec![]),
        words: vec![(1, word)],
    }
}

fn node(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

fn port(members: AffineData) -> PortData {
    let view = ViewData {
        rank: 3,
        bounds: vec![],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    };
    PortData {
        view,
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

/// One operation on one port, for `items` items.
fn operation(items: AffineData) -> ContractData {
    ContractData {
        events: vec![],
        items,
        inputs: vec![port(number(1))],
        body: vec![BodyNodeData {
            op: 1,
            args: vec![OperandData::Input(0)],
            len: number(1),
        }],
        outputs: vec![],
    }
}

fn target(n: u64, group: AffineData, index: AffineData) -> TargetData {
    TargetData {
        node: node(n),
        group,
        index,
        element: variable(VarData::Dim(2)),
        pin: None,
    }
}

fn unit(contract: u64, computes: u64, index: AffineData, reads: TargetData) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![node(computes)],
        item_group: number(-2),
        item_index: index,
        inputs: vec![reads],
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

fn input(source: u64, edge: u64, lo: u64, hi: Option<u64>) -> InputData {
    InputData {
        source: node(source),
        edge,
        lo,
        hi,
        pick: PickData::Each,
    }
}

/// Node 0 is a weight; 1 reads it over the load edge; 2 and 3 read 1 in the same step, 3 for the
/// picked tokens. Stage 0 has all of them, stage 1 not the picked one, stage 2 the weight.
fn deployment() -> DeploymentData {
    let nodes = vec![
        NodeData {
            op: 0,
            inputs: vec![],
        },
        NodeData {
            op: 1,
            inputs: vec![input(0, 1, 1, Some(2))],
        },
        NodeData {
            op: 1,
            inputs: vec![input(1, 0, 0, Some(1))],
        },
        NodeData {
            op: 1,
            inputs: vec![input(1, 0, 0, Some(1))],
        },
    ];
    let units = vec![
        unit(0, 1, item(), target(0, number(-1), number(0))),
        unit(1, 2, item(), target(1, number(-2), item())),
        unit(2, 3, picked(), target(1, number(-2), picked())),
    ];
    let plan = PlanData {
        units,
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![],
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
        devices: vec![],
        reference_graph: GraphData {
            nodes,
            kinds: vec![OpKindData::Weight, OpKindData::Continuous],
            laws: vec![],
            parts: vec![],
            stages: vec![
                StageData {
                    nodes: vec![1, 2, 3],
                    outputs: vec![3],
                },
                StageData {
                    nodes: vec![1, 2],
                    outputs: vec![],
                },
                StageData {
                    nodes: vec![0],
                    outputs: vec![],
                },
            ],
            lens: vec![1; 4],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![
            operation(count(TOKENS)),
            operation(count(TOKENS)),
            operation(count(PICKS)),
        ],
        plans: vec![plan],
    }
}

fn check(d: &DeploymentData) -> Result<KeyForms, Refusal> {
    let (ns, t) = match derive_expansions(&d.reference_graph, &d.cert, &mut 0) {
        Ok(x) => x,
        Err(e) => panic!("the graph derives, got {e:?}"),
    };
    check_key_forms(d, &ns, &t, &mut 0)
}

/// The deployment after `change` is refused for `cause` at that unit and port.
fn refused(
    cause: &'static str,
    unit: u64,
    port: Option<u64>,
    change: impl Fn(&mut DeploymentData),
) {
    let mut d = deployment();
    change(&mut d);
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(unit)),
        contract: None,
        buffer: None,
        port,
        node: None,
    };
    assert_eq!(
        check(&d),
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause,
            site,
            values: vec![]
        })
    );
}

#[test]
fn the_plan_says_what_its_keys_count_with_and_stand_for() {
    let none = StageUses {
        batch_token: false,
        pick: false,
        load: false,
        kept: true,
        older: true,
        back: true,
        past: true,
        feed: true,
        value: true,
    };
    let stages = vec![
        StageUses {
            batch_token: true,
            pick: true,
            ..none
        },
        // The picked node is not of this stage; its port reads a node that is.
        StageUses {
            batch_token: true,
            ..none
        },
        StageUses { load: true, ..none },
    ];
    let parts = KeyParts {
        token_count_param: TOKENS,
        picks: PICKS,
        load: 1,
        chain: 0,
        back: EdgeCount {
            edge: 0,
            count: UNUSED,
        },
        past: EdgeCount {
            edge: 0,
            count: UNUSED,
        },
        feed: 0,
        prev: UNUSED,
        value: 0,
        per_gpu_counts: (UNUSED, 0),
    };
    assert_eq!(
        check(&deployment()),
        Ok(KeyForms {
            parts,
            plans: vec![PlanStages { stages }]
        })
    );
}

#[test]
fn an_item_key_that_its_count_does_not_count_is_refused() {
    // Picked tokens counted by a number; two count parameters for the batch tokens; a group without
    // a meaning.
    refused(ITEM_KEY, 2, None, |d| d.contracts[2].items = number(1));
    refused(ITEM_KEY, 0, None, |d| {
        d.contracts[0].items = count(PICKS + 1)
    });
    refused(ITEM_KEY, 1, None, |d| {
        d.plans[0].units[1].binding.item_group = number(-4)
    });
}

/// Picks whose index reads no word: the token after each, so that no pick is the token that the
/// record lists at its place. The units after it say which parameters count tokens and picks, so
/// nothing else is wrong with it.
#[test]
fn a_pick_that_reads_no_word_is_refused() {
    refused(ITEM_KEY, 2, None, |d| {
        let again = [d.plans[0].units[2].clone(), d.plans[0].units[0].clone()];
        d.plans[0].units.extend(again);
        d.plans[0].units[2].binding.item_index = AffineData {
            linear: linear(1, vec![(1, VarData::Dim(0))]),
            words: vec![],
        };
    });
}

/// A node of the load step, such as a slice of a weight, is computed under the load key: once, from
/// ports under that key.
#[test]
fn a_node_of_the_load_step_is_computed_once() {
    let slice = |items: i64| {
        let mut d = deployment();
        d.reference_graph.nodes.push(NodeData {
            op: 1,
            inputs: vec![input(0, 0, 0, Some(1))],
        });
        d.reference_graph.stages[2].nodes.push(4);
        d.reference_graph.lens.push(1);
        d.contracts.push(operation(number(items)));
        let mut unit = unit(3, 4, number(0), target(0, number(-1), number(0)));
        unit.binding.item_group = number(-1);
        d.plans[0].units.push(unit);
        d
    };
    let uses = |s: usize| check(&slice(1)).map(|f| f.plans[0].stages[s].load);
    assert_eq!((uses(2), uses(0)), (Ok(true), Ok(false)));
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(3)),
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    assert_eq!(
        check(&slice(2)),
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: ITEM_KEY,
            site,
            values: vec![]
        })
    );
}

/// Picks that every unit counts by the batch tokens' parameter are taken as they are: the result
/// says so, and an engine whose two parameters differ refuses the plan.
#[test]
fn the_count_parameters_are_the_plans_own() {
    let mut d = deployment();
    d.contracts[2].items = count(TOKENS);
    assert!(matches!(
        check(&d),
        Ok(KeyForms {
            parts: KeyParts {
                token_count_param: TOKENS,
                picks: TOKENS,
                ..
            },
            ..
        })
    ));
}

/// The first of the GPUs' own counts of rows: behind the record's rows and its picks.
const OWN: u64 = 3;

/// The row a number of rows behind coordinate `by`.
fn row_from(first: i64, by: u64) -> AffineData {
    AffineData {
        linear: linear(first, vec![(1, VarData::Dim(by))]),
        words: vec![],
    }
}

/// Two GPUs work on their own rows, 4 at most, one at node 2 and one at node 3; and a copy brings
/// the rows of both together.
fn by_rows() -> DeploymentData {
    let mut d = deployment();
    let mut gather = operation(number(1));
    gather.body = vec![];
    gather.inputs = vec![port(count(OWN)), port(count(OWN + 1))];
    d.contracts
        .extend([operation(count(OWN)), operation(count(OWN + 1)), gather]);
    let mut copy = unit(5, 2, item(), target(2, number(-2), row_from(0, 1)));
    copy.binding.body_nodes = vec![];
    copy.binding
        .inputs
        .push(target(2, number(-2), row_from(4, 1)));
    d.plans[0].units[1] = unit(3, 2, item(), target(1, number(-2), item()));
    d.plans[0].units[2] = unit(4, 3, row_from(4, 0), target(1, number(-2), row_from(4, 0)));
    d.plans[0].units.push(copy);
    // Parameters: one that no key counts, the record's rows, its picks, and each GPU's own rows.
    d.plans[0].frame.params = vec![(0, 0), (1, 8), (0, 8), (0, 4), (0, 4)];
    d
}

#[test]
fn a_unit_may_have_the_rows_of_one_gpu_and_a_copy_those_of_all() {
    let f = check(&by_rows()).expect("rows from a number on");
    assert_eq!(
        (f.parts.token_count_param, f.parts.per_gpu_counts),
        (TOKENS, (OWN, 2))
    );
    // A fixed number of rows, from a fixed one on.
    let mut d = by_rows();
    d.contracts[4].items = number(4);
    d.plans[0].frame.params[TOKENS as usize] = (8, 8);
    assert_eq!(check(&d).expect("four rows").parts.per_gpu_counts, (OWN, 2));
}

/// The plan of `by_rows`, in which both GPUs compute node 2, and each its own rows of it.
fn one_node_by_rows() -> DeploymentData {
    let mut d = by_rows();
    d.plans[0].units[2].binding.body_nodes = vec![node(2)];
    d
}

/// Why the plan of `one_node_by_rows` is refused at its second GPU's unit, after `change`.
fn made_twice(change: impl FnOnce(&mut DeploymentData)) {
    let mut d = one_node_by_rows();
    change(&mut d);
    match check(&d) {
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause,
            site,
            ..
        }) => {
            assert_eq!((cause, site.unit), (TWICE, Some(UnitIx(2))))
        }
        other => panic!("{other:?}"),
    }
}

/// The second GPU's rows begin exactly behind the most that the first can have: also where the
/// second has no row, for its count may be 0.
#[test]
fn two_gpus_may_make_one_node_for_rows_that_lie_apart() {
    assert!(check(&one_node_by_rows()).is_ok());
}

/// Why the plan of `by_rows` is refused at unit `u`, after `change`.
fn not_live(u: u64, change: impl FnOnce(&mut DeploymentData)) {
    let mut d = by_rows();
    change(&mut d);
    match check(&d) {
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause,
            site,
            ..
        }) => {
            assert_eq!((cause, site.unit), (ROWS_LIVE, Some(UnitIx(u))))
        }
        other => panic!("{other:?}"),
    }
}

/// Each GPU's rows begin where the ones before it end, at the most that each can have; and a fixed
/// number fits into the least record.
#[test]
fn rows_that_a_record_need_not_have_are_refused() {
    // The second GPU begins one row late, or the one before it may have a row more, or one less.
    not_live(2, |d| {
        d.plans[0].units[2].binding.item_index = row_from(5, 0);
        d.plans[0].units[2].binding.inputs[0].index = row_from(5, 0);
    });
    not_live(2, |d| d.plans[0].frame.params[OWN as usize] = (0, 5));
    not_live(2, |d| d.plans[0].frame.params[OWN as usize + 1] = (0, 5));
    // Four rows from row 4 on, in a plan whose least record has seven.
    not_live(2, |d| {
        d.contracts[4].items = number(4);
        d.plans[0].frame.params[TOKENS as usize] = (7, 8);
    });
    // A record without a row sets no count.
    not_live(1, |d| d.plans[0].frame.params[TOKENS as usize] = (0, 8));
    // No GPU has more rows than a record can, or its count could be taken for the record's.
    not_live(1, |d| d.plans[0].frame.params[TOKENS as usize] = (1, 3));
    // The members of the copy: the second GPU's from row 3 on.
    not_live(3, |d| {
        d.plans[0].units[3].binding.inputs[1].index = row_from(3, 1)
    });
    // No range for a count.
    not_live(1, |d| d.plans[0].frame.params.truncate(OWN as usize));
}

/// The signer's liar is the first: at the upper end of its range the first GPU's count takes in the
/// second's first row.
#[test]
fn two_gpus_that_may_make_one_row_twice_are_refused() {
    let fixed = |d: &mut DeploymentData, k: usize, rows: i64| {
        d.contracts[k].items = number(rows);
        d.plans[0].frame.params[TOKENS as usize] = (8, 8);
    };
    made_twice(|d| {
        d.plans[0].frame.params[OWN as usize] = (0, 5);
        d.plans[0].frame.params[OWN as usize + 1] = (0, 5);
        d.plans[0].units[3].binding.inputs[1].index = row_from(5, 1);
        fixed(d, 4, 4);
    });
    // The first has a fixed number of rows, one too many.
    made_twice(|d| fixed(d, 3, 5));
    // Both have a fixed number, and the second begins one row early.
    made_twice(|d| {
        fixed(d, 3, 4);
        fixed(d, 4, 4);
        d.plans[0].units[2].binding.item_index = row_from(3, 0);
        d.plans[0].units[2].binding.inputs[0].index = row_from(3, 0);
    });
    // The first has all rows of the record.
    made_twice(|d| d.contracts[3].items = count(TOKENS));
    // The same unit names the node twice.
    made_twice(|d| {
        d.plans[0].units[2].binding.body_nodes.push(node(2));
        let again = d.contracts[4].body[0].clone();
        d.contracts[4].body.push(again);
    });
}

#[test]
fn a_row_key_that_counts_with_no_own_count_is_refused() {
    let first = |d: &mut DeploymentData, k: usize, c: AffineData| d.contracts[k].items = c;
    let refused = |cause: &str, u: u64, p: Option<u64>, change: &dyn Fn(&mut DeploymentData)| {
        let mut d = by_rows();
        change(&mut d);
        match check(&d) {
            Err(Refusal::Failed {
                rule: Rule::KeyForms,
                cause: c,
                site,
                ..
            }) => {
                assert_eq!((c, site.unit, site.port), (cause, Some(UnitIx(u)), p))
            }
            other => panic!("{other:?}"),
        }
    };
    // Twice the count, a row before the first, a row by two coordinates, and a load step's group.
    refused(ITEM_KEY, 2, None, &|d| {
        first(
            d,
            4,
            AffineData {
                linear: linear(0, vec![(2, VarData::Param(ParamIx(OWN + 1)))]),
                words: vec![],
            },
        )
    });
    refused(ITEM_KEY, 2, None, &|d| {
        d.plans[0].units[2].binding.item_index = row_from(-1, 0)
    });
    refused(ITEM_KEY, 2, None, &|d| {
        d.plans[0].units[2]
            .binding
            .item_index
            .linear
            .terms
            .push((1, VarData::Dim(1)))
    });
    refused(ITEM_KEY, 2, None, &|d| {
        d.plans[0].units[2].binding.item_group = number(-1)
    });
    // No row at all, by a fixed number.
    refused(ITEM_KEY, 2, None, &|d| first(d, 4, number(0)));
    // The neighbour's row at the item's own step, and rows by members in a unit that computes.
    refused(PORT_KEY, 2, Some(0), &|d| {
        d.plans[0].units[2].binding.inputs[0].index = row_from(3, 0)
    });
    refused(PORT_KEY, 2, Some(0), &|d| {
        d.plans[0].units[2].binding.inputs[0].index = row_from(4, 1)
    });
    // A copy's members that no own count counts.
    refused(PORT_KEY, 3, Some(1), &|d| {
        d.contracts[5].inputs[1].members = AffineData {
            linear: linear(1, vec![(1, VarData::Param(ParamIx(OWN + 1)))]),
            words: vec![],
        }
    });
}

#[test]
fn a_port_key_that_does_not_fit_its_window_is_refused() {
    refused(PORT_KEY, 0, Some(0), |d| {
        d.plans[0].units[0].binding.inputs[0] = target(0, number(-2), item())
    });
    refused(PORT_KEY, 1, Some(0), |d| {
        d.plans[0].units[1].binding.inputs[0] = target(1, number(-1), number(0))
    });
    // The graph reads the whole chain, the key names the token alone.
    refused(PORT_KEY, 1, Some(0), |d| {
        d.reference_graph.nodes[2].inputs = vec![input(1, 0, 0, None)]
    });
    refused(PORT_KEY, 1, Some(0), |d| {
        d.contracts[1].inputs[0].zero = vec![number(0)]
    });
}

/// The keys of the item's own step and of the load step name one step: where the graph reads a
/// group, or the steps that end a block, a port with such a key is refused, whatever the range is.
#[test]
fn a_port_whose_node_is_read_by_a_pick_is_refused() {
    for pick in [PickData::Group, PickData::Ends(4), PickData::Ends(1)] {
        refused(PORT_KEY, 1, Some(0), |d| {
            d.reference_graph.nodes[2].inputs[0].pick = pick
        });
        refused(PORT_KEY, 0, Some(0), |d| {
            d.reference_graph.nodes[1].inputs[0].pick = pick
        });
    }
}

/// The edge over which a token may read the output before on the GPU.
const FEED: u64 = 5;

/// The block that holds a record's tables.
const BLOCK: u64 = 1;

/// Entry `t` of the table that starts at word `at` of the block, at token `t`.
fn word(at: i64) -> AffineData {
    let index = linear(at, vec![(1, VarData::Dim(0))]);
    let word = WordData {
        buffer: BufferIx(BLOCK),
        index,
        kind: WordKindData::I32,
    };
    AffineData {
        linear: linear(0, vec![]),
        words: vec![(1, word)],
    }
}

/// [`deployment`] with node 4 in unit 3: it joins the token's own value 1, which every token has,
/// and value 3 of the step before, of which a token has as many as its entry of the table at word
/// 40 says (none where the host gave the token its word). The table at word 72 says which kept
/// output that is.
fn fed() -> DeploymentData {
    let mut d = deployment();
    d.reference_graph.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(1, 0, 0, Some(1)), input(3, FEED, 1, Some(2))],
    });
    d.reference_graph.lens.push(1);
    d.reference_graph.stages[0].nodes.push(4);
    let mut join = operation(count(TOKENS));
    join.inputs.push(port(word(40)));
    join.body[0].args.push(OperandData::Input(1));
    d.contracts.push(join);
    let mut u = unit(3, 4, item(), target(1, number(-2), item()));
    u.binding.inputs.push(target(3, number(-4), word(72)));
    d.plans[0].units.push(u);
    d
}

#[test]
fn a_token_may_read_the_output_before_on_the_gpu() {
    let f = check(&fed()).expect("each key is of a known form");
    // The weight's port reads one step back too, over its own edge.
    assert_eq!((f.parts.feed, f.parts.load), (FEED, 1));
    // Only a stage with the output's node can be that of the step before.
    assert_eq!(
        f.plans[0].stages.iter().map(|s| s.feed).collect::<Vec<_>>(),
        [true, false, false]
    );
}

#[test]
fn a_kept_output_under_another_key_or_window_is_refused() {
    let refused = |unit: u64, port: u64, change: &dyn Fn(&mut DeploymentData)| {
        let mut d = fed();
        change(&mut d);
        let site = Site {
            plan: Some(0),
            unit: Some(UnitIx(unit)),
            contract: None,
            buffer: None,
            port: Some(port),
            node: None,
        };
        assert_eq!(
            check(&d),
            Err(Refusal::Failed {
                rule: Rule::KeyForms,
                cause: PORT_KEY,
                site,
                values: vec![]
            })
        );
    };
    // The step itself, two steps back, and all steps back.
    for (lo, hi) in [(0, Some(1)), (2, Some(3)), (1, None)] {
        refused(3, 1, &|d| {
            d.reference_graph.nodes[4].inputs[1] = input(3, FEED, lo, hi)
        });
    }
    // The entry is the token's own number, a word that is one for all tokens, the word plus one, or
    // that of every second token; the count is a word of another width, or always one.
    let entry = |change: &dyn Fn(&mut AffineData)| {
        let mut a = word(72);
        change(&mut a);
        a
    };
    for a in [
        item(),
        entry(&|a| a.words[0].1.index.terms.clear()),
        entry(&|a| a.linear.constant = 1),
        entry(&|a| a.words[0].1.index.terms[0].0 = 2),
        entry(&|a| a.words[0].1.index.terms[0].1 = VarData::Dim(1)),
    ] {
        refused(3, 1, &|d| {
            d.plans[0].units[3].binding.inputs[1].index = a.clone()
        });
    }
    refused(3, 1, &|d| {
        d.contracts[3].inputs[1].members.words[0].1.kind = WordKindData::I64
    });
    refused(3, 1, &|d| d.contracts[3].inputs[1].members = number(1));
    // The step before is no token of this record. By its key the port is no feed port, so its edge
    // is taken for the weights', and the weight's own port is the first that does not fit. A token
    // of this record is not the step before.
    refused(0, 0, &|d| {
        d.plans[0].units[3].binding.inputs[1].group = number(-2)
    });
    refused(3, 0, &|d| {
        d.plans[0].units[3].binding.inputs[0] = target(1, number(-4), word(72))
    });
}

/// `d` after `change` is refused at port 0 of unit 3, for its key.
fn refused_at_last(d: DeploymentData, change: impl Fn(&mut DeploymentData)) {
    let mut d = d;
    change(&mut d);
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(3)),
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    assert_eq!(
        check(&d),
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: PORT_KEY,
            site,
            values: vec![]
        })
    );
}

/// [`deployment`] with node 4 in unit 3, which reads value 1 as `read` says, through a port with
/// that member count and that name.
fn reading(read: InputData, members: AffineData, name: TargetData) -> DeploymentData {
    let mut d = deployment();
    d.reference_graph.nodes.push(NodeData {
        op: 1,
        inputs: vec![read],
    });
    d.reference_graph.lens.push(1);
    d.reference_graph.stages[0].nodes.push(4);
    let mut k = operation(count(TOKENS));
    k.inputs[0].members = members;
    d.contracts.push(k);
    d.plans[0].units.push(unit(3, 4, item(), name));
    d
}

/// The edge over which one of a request's steps follows another.
const CHAIN: u64 = 7;
/// How many steps the window holds.
const WINDOW: u64 = 4;

/// The position of member `j` of token `t`: the token's first position, entry `t` of the table at
/// word 40, plus `j`.
fn behind_word() -> AffineData {
    let mut a = word(40);
    a.linear.terms = vec![(1, VarData::Dim(1))];
    a
}

/// A count of members by the token's entry of each of the tables that start there. The keys' check
/// asks only how many tables there are.
fn by_words(at: &[i64]) -> AffineData {
    AffineData {
        linear: linear(0, vec![]),
        words: at.iter().map(|x| word(*x).words.remove(0)).collect(),
    }
}

/// A port that reads the last [`WINDOW`] steps of the token's request, at the request that its pin
/// finds.
fn windowed() -> DeploymentData {
    let name = target(1, variable(VarData::Dim(3)), behind_word());
    let mut d = reading(
        input(1, CHAIN, 0, Some(WINDOW)),
        by_words(&[96, 100, 104]),
        name,
    );
    let pin = || {
        Some(PinData {
            guards: vec![],
            count: linear(0, vec![(1, VarData::Param(ParamIx(PICKS)))]),
        })
    };
    let port = &mut d.contracts[3].inputs[0];
    port.pin = pin();
    port.view.bounds = vec![
        count(TOKENS).linear,
        linear(WINDOW as i64, vec![]),
        linear(1, vec![]),
    ];
    d.plans[0].units[3].binding.inputs[0].pin = pin();
    d
}

#[test]
fn a_port_may_read_the_last_steps_of_a_chain() {
    let f = check(&windowed()).expect("each key is of a known form");
    assert_eq!(f.parts.chain, CHAIN);
    // Its members are positions of the request, as those of a port that reads the whole chain.
    assert_eq!(
        f.plans[0].stages.iter().map(|s| s.kept).collect::<Vec<_>>(),
        [true, true, false]
    );
}

#[test]
fn a_window_of_another_length_or_key_is_refused() {
    // The graph's window is one step longer or shorter than the port's, has no end, or leaves the
    // token's own step out.
    for (lo, hi) in [
        (0, Some(WINDOW + 1)),
        (0, Some(WINDOW - 1)),
        (0, None),
        (1, Some(WINDOW)),
        (1, Some(WINDOW + 1)),
    ] {
        refused_at_last(windowed(), |d| {
            d.reference_graph.nodes[4].inputs[0] = input(1, CHAIN, lo, hi)
        });
    }
    // The port's own bound is one member short, is no number, or is missing.
    let bound = |b: LinearData| {
        refused_at_last(windowed(), |d| {
            d.contracts[3].inputs[0].view.bounds[1] = b.clone()
        })
    };
    bound(linear(WINDOW as i64 - 1, vec![]));
    bound(linear(
        WINDOW as i64,
        vec![(1, VarData::Param(ParamIx(TOKENS)))],
    ));
    bound(linear(-1, vec![]));
    refused_at_last(windowed(), |d| {
        d.contracts[3].inputs[0].view.bounds.truncate(1)
    });
    // The key is the member's number alone; the word of another token, of the member, or of no
    // token; the word plus one, or twice; and a word of another width.
    refused_at_last(windowed(), |d| {
        d.plans[0].units[3].binding.inputs[0].index = variable(VarData::Dim(1))
    });
    let changes: [&dyn Fn(&mut AffineData); 6] = [
        &|a| a.words[0].1.index.terms[0].0 = 2,
        &|a| a.words[0].1.index.terms[0].1 = VarData::Dim(1),
        &|a| a.words[0].1.index.terms.clear(),
        &|a| a.linear.constant = 1,
        &|a| a.words[0].0 = 2,
        &|a| a.words[0].1.kind = WordKindData::I64,
    ];
    for change in changes {
        refused_at_last(windowed(), |d| {
            change(&mut d.plans[0].units[3].binding.inputs[0].index)
        });
    }
    // It counts to the end of a group, or by one word.
    refused_at_last(windowed(), |d| {
        d.contracts[3].inputs[0].members = by_words(&[96, 100])
    });
    refused_at_last(windowed(), |d| d.contracts[3].inputs[0].members = word(96));
    // The request is none that a pin finds.
    refused_at_last(windowed(), |d| {
        d.plans[0].units[3].binding.inputs[0].group = number(0)
    });
    refused_at_last(windowed(), |d| {
        d.plans[0].units[3].binding.inputs[0].pin = None
    });
}

/// The position that ends block `j` of `block`, for member `j`.
fn ends(block: i64) -> AffineData {
    AffineData {
        linear: linear(block - 1, vec![(block, VarData::Dim(1))]),
        words: vec![],
    }
}

/// A port that reads value 1 at the steps of the token's chain that `pick` takes, as many as the
/// token's word says, and names member `j` by the end of block `j` of `block`.
fn packed(pick: PickData, block: i64) -> DeploymentData {
    let mut d = reading(
        InputData {
            pick,
            ..input(1, CHAIN, 0, None)
        },
        word(56),
        target(1, variable(VarData::Dim(3)), ends(block)),
    );
    let pin = || {
        Some(PinData {
            guards: vec![],
            count: linear(0, vec![(1, VarData::Param(ParamIx(PICKS)))]),
        })
    };
    d.contracts[3].inputs[0].pin = pin();
    d.plans[0].units[3].binding.inputs[0].pin = pin();
    d
}

#[test]
fn a_port_may_read_the_steps_that_end_a_block() {
    // Two lengths of a block, and blocks of one step, which the graph may write as every step.
    for (pick, block) in [
        (PickData::Ends(4), 4),
        (PickData::Ends(128), 128),
        (PickData::Ends(1), 1),
        (PickData::Each, 1),
    ] {
        let f = check(&packed(pick, block)).expect("each key is of a known form");
        assert_eq!(f.parts.chain, CHAIN);
        assert_eq!(
            f.plans[0].stages.iter().map(|s| s.kept).collect::<Vec<_>>(),
            [true, true, false]
        );
    }
}

#[test]
fn a_block_of_another_length_or_place_is_refused() {
    let four = || packed(PickData::Ends(4), 4);
    // The length of another layer's block, on either side, and a key that names every step.
    refused_at_last(packed(PickData::Ends(128), 4), |_| {});
    refused_at_last(packed(PickData::Ends(4), 128), |_| {});
    refused_at_last(packed(PickData::Ends(4), 1), |_| {});
    refused_at_last(packed(PickData::Each, 4), |_| {});
    refused_at_last(packed(PickData::Group, 4), |_| {});
    // Another first place: the block's first one, the one before its last, the next block's first,
    // and the same place of the block before.
    for first in [0, 2, 4, 7, -1] {
        refused_at_last(four(), |d| {
            d.plans[0].units[3].binding.inputs[0].index.linear.constant = first
        });
    }
    // The place counts from a word, by the token, or by the member twice.
    refused_at_last(four(), |d| {
        d.plans[0].units[3].binding.inputs[0].index.words = word(40).words
    });
    refused_at_last(four(), |d| {
        d.plans[0].units[3].binding.inputs[0].index.linear.terms[0].1 = VarData::Dim(0)
    });
    refused_at_last(four(), |d| {
        d.plans[0].units[3].binding.inputs[0]
            .index
            .linear
            .terms
            .push((4, VarData::Dim(1)))
    });
    // The graph leaves the token's own step out, or stops at some step of the chain.
    for (lo, hi) in [(1, None), (0, Some(4)), (0, Some(1))] {
        refused_at_last(four(), |d| {
            (
                d.reference_graph.nodes[4].inputs[0].lo,
                d.reference_graph.nodes[4].inputs[0].hi,
            ) = (lo, hi)
        });
    }
    // The request is none that a pin finds.
    refused_at_last(four(), |d| {
        d.plans[0].units[3].binding.inputs[0].group = number(0)
    });
    refused_at_last(four(), |d| d.plans[0].units[3].binding.inputs[0].pin = None);
}

/// A port that reads value 1 at every earlier step of the token's chain and not at its own: member
/// `j` is position `j` of the request, and two words count them, with `more` beside the token's
/// number.
fn earlier(lo: u64, hi: Option<u64>, more: i64) -> DeploymentData {
    let mut d = packed(PickData::Each, 1);
    d.reference_graph.nodes[4].inputs[0] = input(1, CHAIN, lo, hi);
    let mut count = by_words(&[96, 100]);
    count.linear.constant = more;
    d.contracts[3].inputs[0].members = count;
    d
}

#[test]
fn a_port_may_read_every_step_before_the_tokens_own() {
    let f = check(&earlier(1, None, 0)).expect("each key is of a known form");
    assert_eq!(f.parts.chain, CHAIN);
    // Stage 2 does not hold what is read: a step before the token's own may not be of it, and the
    // token's own may.
    let uses = |f: &KeyForms, of: fn(&StageUses) -> bool| {
        f.plans[0].stages.iter().map(of).collect::<Vec<_>>()
    };
    assert_eq!(uses(&f, |s| s.older), [true, true, false]);
    assert_eq!(uses(&f, |s| s.kept), [true, true, true]);
    // The same name with the own step, by a count of one more: then no position of the request may
    // be of that stage.
    let f = check(&earlier(0, None, 1)).expect("each key is of a known form");
    assert_eq!(uses(&f, |s| s.kept), [true, true, false]);
}

#[test]
fn a_read_of_earlier_steps_that_counts_or_reaches_otherwise_is_refused() {
    let d = || earlier(1, None, 0);
    // The token's own place counted as one of the earlier ones, and the last of them left out.
    refused_at_last(earlier(1, None, 1), |_| {});
    refused_at_last(earlier(1, None, -1), |_| {});
    // The graph reads the own step too, and the count leaves it out.
    refused_at_last(earlier(0, None, 0), |_| {});
    // From two steps back on, and the last three or four but the own.
    for (lo, hi) in [(2, None), (1, Some(3)), (1, Some(4))] {
        refused_at_last(earlier(lo, hi, 0), |_| {});
    }
    // One step back alone: so a weight is read, and the edge is then taken for the load's. The
    // first unit that reads a weight by the right edge is refused.
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(0)),
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    assert_eq!(
        check(&earlier(1, Some(2), 0)),
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: PORT_KEY,
            site,
            values: vec![]
        })
    );
    // One word for the count, as a read of blocks has; and blocks of four.
    refused_at_last(d(), |d| d.contracts[3].inputs[0].members = word(56));
    refused_at_last(d(), |d| {
        d.plans[0].units[3].binding.inputs[0].index = ends(4)
    });
    refused_at_last(d(), |d| {
        d.reference_graph.nodes[4].inputs[0].pick = PickData::Ends(4)
    });
    // Another request: the first of the record, for every token.
    refused_at_last(d(), |d| {
        d.plans[0].units[3].binding.inputs[0].group = number(0)
    });
    refused_at_last(d(), |d| d.plans[0].units[3].binding.inputs[0].pin = None);
}

/// Node 4 reads value 1 of the token itself, at port 0, and of the token's whole group and the
/// steps before it that `hi` reaches, at port 1. Port 1 counts its members from the token's first
/// position (the table at word 40), as many as another word says. Port 0 is named by the token's
/// request and position, the tables at words 104 and 112.
fn grouped(hi: Option<u64>) -> DeploymentData {
    let mut d = windowed();
    d.reference_graph.nodes[4].inputs = vec![
        input(1, 0, 0, Some(1)),
        InputData {
            pick: PickData::Group,
            ..input(1, CHAIN, 0, hi)
        },
    ];
    d.contracts[3].inputs[0].members = by_words(&[96, 100]);
    d.contracts[3].inputs.insert(0, port(number(1)));
    d.contracts[3].body[0].args.push(OperandData::Input(1));
    d.plans[0].units[3]
        .binding
        .inputs
        .insert(0, target(1, word(104), word(112)));
    d
}

/// `d` after `change` is refused at port `p` of unit 3, for its key.
fn refused_at_port(d: DeploymentData, p: u64, change: impl Fn(&mut DeploymentData)) {
    let mut d = d;
    change(&mut d);
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(3)),
        contract: None,
        buffer: None,
        port: Some(p),
        node: None,
    };
    assert_eq!(
        check(&d),
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: PORT_KEY,
            site,
            values: vec![]
        })
    );
}

#[test]
fn a_port_may_read_the_group_of_its_token() {
    // A window and the whole chain, each beside the group.
    for hi in [Some(WINDOW), None] {
        let f = check(&grouped(hi)).expect("each key is of a known form");
        assert_eq!(f.parts.chain, CHAIN);
        // The members are positions of the request; the token's own step is a batch token's under
        // its second name too, so the stage without value 1 serves neither.
        assert_eq!(
            f.plans[0]
                .stages
                .iter()
                .map(|s| (s.kept, s.batch_token))
                .collect::<Vec<_>>(),
            [(true, true), (true, false), (false, false)]
        );
        // The token's own step may also have the item's key. Then no port ties the token to its
        // place, which this rule does not ask: it is for the rule of values.
        let mut own = grouped(hi);
        own.plans[0].units[3].binding.inputs[0] = target(1, number(-2), item());
        assert!(check(&own).is_ok());
    }
}

/// The binding of unit 3 is for tokens that are each alone in their group.
fn alone(d: &DeploymentData) -> bool {
    check_steps_alone(&d.plans[0].units[3].binding)
}

/// A plan for tokens that are each alone in their group keeps the keys it would have if the graph
/// read no group: the last steps, or the whole chain.
#[test]
fn a_port_may_read_a_group_by_the_keys_of_a_token_alone() {
    let mut last = windowed();
    last.reference_graph.nodes[4].inputs[0].pick = PickData::Group;
    let whole = packed(PickData::Group, 1);
    for d in [&last, &whole] {
        let f = check(d).expect("each key is of a known form");
        assert_eq!(
            f.plans[0].stages.iter().map(|s| s.kept).collect::<Vec<_>>(),
            [true, true, false]
        );
        assert!(alone(d));
    }
    // Counted to the end of a group it is a group's port, whatever names the token. A bound that is
    // not the graph's window is refused.
    last.contracts[3].inputs[0].members = by_words(&[96, 100]);
    assert!(check(&last).is_ok());
    refused_at_last(windowed(), |d| {
        (
            d.reference_graph.nodes[4].inputs[0].pick,
            d.reference_graph.nodes[4].inputs[0].hi,
        ) = (PickData::Group, Some(WINDOW - 1))
    });
    // The graph stops at some step before: the key of the whole chain names more.
    refused_at_last(whole, |d| {
        d.reference_graph.nodes[4].inputs[0].hi = Some(WINDOW)
    });
}

/// Which records a unit is for shows in its binding alone: one that names a token by its place is
/// for groups of several, and one without positions of a request is for any.
#[test]
fn a_unit_is_for_tokens_alone_or_for_whole_groups() {
    assert!(!alone(&grouped(None)) && !alone(&grouped(Some(WINDOW))));
    assert!(alone(&windowed()));
    assert!(!alone(&fed()));
    // With the token named by its place, the key of the whole chain is none of a token alone.
    refused_at_port(grouped(None), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].index = ends(1)
    });
}

#[test]
fn a_group_under_another_key_or_window_is_refused() {
    let some = || grouped(Some(WINDOW));
    // The graph leaves the token out.
    refused_at_port(some(), 1, |d| d.reference_graph.nodes[4].inputs[1].lo = 1);
    // The key is the member's number alone, or the end of a block; its request is none that a pin
    // finds.
    refused_at_port(some(), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].index = variable(VarData::Dim(1))
    });
    refused_at_port(some(), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].index = ends(4)
    });
    refused_at_port(some(), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].group = number(0)
    });
    refused_at_port(some(), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].pin = None
    });
    // It counts to the end of the token's own window.
    refused_at_port(some(), 1, |d| {
        d.contracts[3].inputs[1].members = by_words(&[96, 100, 104])
    });
    // Two reads of one port, of which one reaches further back.
    refused_at_port(some(), 1, |d| {
        let wider = InputData {
            hi: Some(WINDOW + 1),
            ..d.reference_graph.nodes[4].inputs[1].clone()
        };
        d.reference_graph.nodes[4].inputs.push(wider);
        d.contracts[3].body[0].args.push(OperandData::Input(1));
    });
}

/// The token's second name is two words of the token, for its own step, and only a unit that reads
/// a group has it.
#[test]
fn a_token_named_by_its_place_elsewhere_or_otherwise_is_refused() {
    let some = || grouped(Some(WINDOW));
    // The graph reads the two steps before, or the group: neither is the token itself. (One step
    // before would say the load edge, and refuse that edge's readers first.)
    refused_at_port(some(), 0, |d| {
        d.reference_graph.nodes[4].inputs[0] = input(1, CHAIN, 1, Some(3))
    });
    refused_at_port(some(), 0, |d| {
        d.reference_graph.nodes[4].inputs[0].pick = PickData::Group
    });
    // The request, or the position, is no word of the token.
    refused_at_port(some(), 0, |d| {
        d.plans[0].units[3].binding.inputs[0].group = number(0)
    });
    refused_at_port(some(), 0, |d| {
        d.plans[0].units[3].binding.inputs[0].index = item()
    });
    refused_at_port(some(), 0, |d| {
        d.plans[0].units[3].binding.inputs[0].index.words[0]
            .1
            .index
            .terms
            .clear()
    });
    // No input of the unit reads a group.
    refused_at_port(some(), 0, |d| {
        d.reference_graph.nodes[4].inputs[1].pick = PickData::Each
    });
}

/// The edge on which a token reads the auxiliary input of kind 0 of its request; kind 1 has the
/// next one.
const VALUE: u64 = 8;

/// [`fed`], but that node 4 reads at port 1 the auxiliary input of kind `kind` of the token's
/// request: the table at word 72 says in which unit it lies, and the one at word 40 whether the
/// token has one.
fn valued(kind: u64) -> DeploymentData {
    let mut d = fed();
    d.reference_graph.nodes[4].inputs[1] = input(3, VALUE + kind, 1, Some(2));
    d.plans[0].units[3].binding.inputs[1].group = number(-5 - kind as i64);
    d
}

#[test]
fn a_token_may_read_an_aux_input_of_its_request() {
    for kind in [0, 1, 3] {
        let f = check(&valued(kind)).expect("each key is of a known form");
        assert_eq!((f.parts.value, f.parts.load), (VALUE, 1));
        // Only a stage with the value's node can be that of the step that holds it.
        assert_eq!(
            f.plans[0]
                .stages
                .iter()
                .map(|s| s.value)
                .collect::<Vec<_>>(),
            [true, false, false]
        );
    }
    // A plan for tokens of which none has a value: no member, and no table.
    let mut none = valued(0);
    none.contracts[3].inputs[1].members = number(0);
    none.plans[0].units[3].binding.inputs[1].index = number(0);
    assert!(check(&none).is_ok());
}

#[test]
fn a_value_under_another_key_or_window_is_refused() {
    // The step itself, two steps back, and all steps back.
    for (lo, hi) in [(0, Some(1)), (2, Some(3)), (1, None)] {
        refused_at_port(valued(0), 1, |d| {
            d.reference_graph.nodes[4].inputs[1] = input(3, VALUE, lo, hi)
        });
    }
    // The unit is the token's number, or one word for all tokens; the token's flag is a word of
    // another width, or always one.
    refused_at_port(valued(0), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].index = item()
    });
    refused_at_port(valued(0), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].index.words[0]
            .1
            .index
            .terms
            .clear()
    });
    refused_at_port(valued(0), 1, |d| {
        d.contracts[3].inputs[1].members.words[0].1.kind = WordKindData::I64
    });
    refused_at_port(valued(0), 1, |d| {
        d.contracts[3].inputs[1].members = number(1)
    });
    // No member under a unit that a word names, or a member that may be there under none.
    refused_at_port(valued(0), 1, |d| {
        d.contracts[3].inputs[1].members = number(0)
    });
    refused_at_port(valued(0), 1, |d| {
        d.plans[0].units[3].binding.inputs[1].index = number(0)
    });
}

/// The edge to the step before, whose state a step carries on.
const BACK: u64 = 6;

/// A port that reads the token's step one back, as many times as the token's flag says: the table
/// at word 40.
fn flagged(kind: WordKindData) -> DeploymentData {
    let mut flag = word(40);
    flag.words[0].1.kind = kind;
    reading(
        input(1, BACK, 1, Some(2)),
        flag,
        target(1, number(-3), item()),
    )
}

#[test]
fn a_token_may_read_its_step_one_back_where_its_flag_says_so() {
    for kind in [WordKindData::U8, WordKindData::I32] {
        let f = check(&flagged(kind)).expect("each key is of a known form");
        // The weight's port reads one step back too, over its own edge, and the flag is no
        // parameter.
        assert_eq!(
            (f.parts.back, f.parts.load),
            (
                EdgeCount {
                    edge: BACK,
                    count: UNUSED
                },
                1
            )
        );
        assert_eq!(
            f.plans[0].stages.iter().map(|s| s.back).collect::<Vec<_>>(),
            [true, true, false]
        );
    }
}

#[test]
fn a_step_one_back_under_another_flag_or_window_is_refused() {
    let d = || flagged(WordKindData::U8);
    for (lo, hi) in [(0, Some(1)), (0, Some(2)), (2, Some(3)), (1, None)] {
        refused_at_last(d(), |d| {
            d.reference_graph.nodes[4].inputs[0] = input(1, BACK, lo, hi)
        });
    }
    // One flag for all tokens, the flag of the member, the flag plus one, and a word that is no
    // flag.
    let changes: [&dyn Fn(&mut AffineData); 4] = [
        &|a| a.words[0].1.index.terms.clear(),
        &|a| a.words[0].1.index.terms[0].1 = VarData::Dim(1),
        &|a| a.linear.constant = 1,
        &|a| a.words[0].1.kind = WordKindData::U32,
    ];
    for change in changes {
        refused_at_last(d(), |d| change(&mut d.contracts[3].inputs[0].members));
    }
    // The step before another token.
    refused_at_last(d(), |d| {
        d.plans[0].units[3].binding.inputs[0].index = number(0)
    });
}

/// Entry `r` of the table that starts at word `at` of the block, at the pinned request `r`.
fn pinned(at: i64, kind: WordKindData) -> AffineData {
    let mut a = word(at);
    a.words[0].1.index.terms[0].1 = VarData::Dim(3);
    a.words[0].1.kind = kind;
    a
}

/// [`reading`] of the token's own value 1, and a second port that no operand reads: value 1 of the
/// step before the request's piece, which the table at word 72 gives the first token of, as many
/// times as the request's flag at word 40 says.
fn before_piece(flag: WordKindData) -> DeploymentData {
    let mut d = reading(
        input(1, 0, 0, Some(1)),
        number(1),
        target(1, number(-2), item()),
    );
    let pin = || {
        Some(PinData {
            guards: vec![],
            count: linear(0, vec![(1, VarData::Param(ParamIx(PICKS)))]),
        })
    };
    d.contracts[3].inputs.push(PortData {
        pin: pin(),
        ..port(pinned(40, flag))
    });
    let before = target(1, number(-3), pinned(72, WordKindData::I32));
    d.plans[0].units[3].binding.inputs.push(TargetData {
        pin: pin(),
        ..before
    });
    d
}

#[test]
fn a_port_may_have_the_step_before_its_requests_piece() {
    for flag in [WordKindData::I32, WordKindData::I64] {
        let f = check(&before_piece(flag)).expect("each key is of a known form");
        // Only a stage with the state's node can be that of the step before.
        assert_eq!(
            f.plans[0].stages.iter().map(|s| s.back).collect::<Vec<_>>(),
            [true, true, false]
        );
    }
}

#[test]
fn a_step_before_a_piece_under_another_key_or_reader_is_refused() {
    let refused = |change: &dyn Fn(&mut DeploymentData)| {
        let mut d = before_piece(WordKindData::I32);
        change(&mut d);
        let site = Site {
            plan: Some(0),
            unit: Some(UnitIx(3)),
            contract: None,
            buffer: None,
            port: Some(1),
            node: None,
        };
        assert_eq!(
            check(&d),
            Err(Refusal::Failed {
                rule: Rule::KeyForms,
                cause: PORT_KEY,
                site,
                values: vec![]
            })
        );
    };
    // The piece's own first token, and a kept output.
    for group in [-2, -4] {
        refused(&|d| d.plans[0].units[3].binding.inputs[1].group = number(group));
    }
    // No request is pinned, so there is none whose piece it is.
    refused(&|d| d.plans[0].units[3].binding.inputs[1].pin = None);
    // One member at every request, also at one without a step before; and a flag of the token, as a
    // port with one member a token has.
    refused(&|d| d.contracts[3].inputs[1].members = number(1));
    refused(&|d| d.contracts[3].inputs[1].members = word(40));
    // The index is the item, a word of the token, or the word plus one, twice, or of another width.
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = item());
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = word(72));
    let changes: [&dyn Fn(&mut AffineData); 3] =
        [&|a| a.linear.constant = 1, &|a| a.words[0].0 = 2, &|a| {
            a.words[0].1.kind = WordKindData::I64
        }];
    for change in changes {
        refused(&|d| change(&mut d.plans[0].units[3].binding.inputs[1].index));
    }
    // An operand that reads the port alone: for the piece's second token the step one back is the
    // first token, and not the step before the piece.
    refused(&|d| {
        d.reference_graph.nodes[4]
            .inputs
            .push(input(1, BACK, 1, Some(2)));
        d.contracts[3].body[0].args.push(OperandData::Input(1));
    });
}

/// All feed ports read over one edge, which verified startup compares with the rule's: of two
/// edges, one port is refused.
#[test]
fn a_kept_output_on_a_second_edge_is_refused() {
    let mut d = fed();
    d.reference_graph.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(1, 0, 0, Some(1)), input(3, FEED + 1, 1, Some(2))],
    });
    d.reference_graph.lens.push(1);
    d.reference_graph.stages[0].nodes.push(5);
    let mut other = d.plans[0].units[3].clone();
    other.binding.body_nodes = vec![node(5)];
    d.plans[0].units.push(other);
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(3)),
        contract: None,
        buffer: None,
        port: Some(1),
        node: None,
    };
    assert_eq!(
        check(&d),
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: PORT_KEY,
            site,
            values: vec![]
        })
    );
}

#[test]
fn a_binding_without_its_port_is_refused() {
    refused(PORTS_LISTED, 1, None, |d| {
        d.plans[0].units[1].binding.inputs = vec![]
    });
}

#[test]
fn a_unit_without_a_contract_is_refused() {
    refused(NO_CONTRACT, 1, None, |d| {
        d.plans[0].units[1].contract = ContractIx(9)
    });
}

#[test]
fn a_node_computed_twice_or_unknown_is_refused() {
    refused(TWICE, 1, None, |d| {
        d.plans[0].units[1] = unit(0, 1, item(), target(0, number(-1), number(0)));
    });
    // A unit that reads nothing through the graph and computes a node that is not there.
    refused(UNKNOWN_NODE, 1, None, |d| {
        d.contracts[1].inputs.clear();
        d.contracts[1].body[0].args.clear();
        d.plans[0].units[1].binding.inputs.clear();
        d.plans[0].units[1].binding.body_nodes = vec![node(7)];
    });
}

/// Node 4 is a state: its value at a token is computed from its own value at the step before. The
/// operand goes on from the token ahead, and at the first token of a request's piece it starts from
/// port 0, the state before the piece.
fn going_on() -> DeploymentData {
    let mut before = target(4, number(-3), pinned(72, WordKindData::I32));
    let pin = || {
        Some(PinData {
            guards: vec![],
            count: linear(0, vec![(1, VarData::Param(ParamIx(PICKS)))]),
        })
    };
    before.pin = pin();
    let mut d = reading(
        input(4, BACK, 1, Some(2)),
        pinned(40, WordKindData::I32),
        before,
    );
    let mut cont = pinned(72, WordKindData::I32);
    cont.linear = linear(-1, vec![(1, VarData::Dim(0))]);
    cont.words[0].0 = -1;
    let k = &mut d.contracts[3];
    k.inputs[0].pin = pin();
    k.body[0].args[0] = OperandData::Carry {
        init: 0,
        body: 0,
        cont,
    };
    d
}

#[test]
fn a_token_may_go_on_from_the_token_ahead() {
    let f = check(&going_on()).expect("each key is of a known form");
    // The edge is learned from the operand that goes on: no other reads the port.
    assert_eq!(
        (f.parts.back, f.parts.load),
        (
            EdgeCount {
                edge: BACK,
                count: UNUSED
            },
            1
        )
    );
    assert_eq!(
        f.plans[0].stages.iter().map(|s| s.back).collect::<Vec<_>>(),
        [true, false, false]
    );
}

/// The words of a request's length, of the end of its tokens in the record and of their first, at
/// the pinned request.
const LENGTH: i64 = 96;
const END: i64 = 73;
const FIRST: i64 = 72;

/// `number` and once the token where `token` says so, and the pinned request's entry of each table,
/// as many times as it says.
fn sum(number: i64, token: bool, of: &[(i64, i64)]) -> AffineData {
    let terms = if token {
        vec![(1, VarData::Dim(0))]
    } else {
        vec![]
    };
    let words = of
        .iter()
        .map(|(k, at)| (*k, pinned(*at, WordKindData::I32).words.remove(0).1))
        .collect();
    AffineData {
        linear: linear(number, terms),
        words,
    }
}

/// Node 5 attends to value 4 at every step of the request's chain up to the token's own, in the
/// unit that computes node 4. Port 1 has the positions from before the record, and the operand goes
/// on with what the unit computed for the request's tokens.
fn whole_step() -> DeploymentData {
    let mut d = reading(
        input(1, 0, 0, Some(1)),
        number(1),
        target(1, number(-2), item()),
    );
    d.reference_graph.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(4, CHAIN, 0, None)],
    });
    d.reference_graph.lens.push(1);
    d.reference_graph.stages[0].nodes.push(5);
    let pin = || {
        Some(PinData {
            guards: vec![
                sum(0, true, &[(-1, FIRST)]),
                AffineData {
                    linear: linear(-1, vec![(-1, VarData::Dim(0))]),
                    ..sum(0, false, &[(1, END)])
                },
            ],
            count: linear(0, vec![(1, VarData::Param(ParamIx(PICKS)))]),
        })
    };
    let k = &mut d.contracts[3];
    let mut before = PortData {
        pin: pin(),
        ..port(sum(0, false, &[(1, LENGTH), (-1, END), (1, FIRST)]))
    };
    before.view.guards = pin().map_or_else(Vec::new, |p| p.guards);
    before.view.guards.push(AffineData {
        linear: linear(-1, vec![(-1, VarData::Dim(1))]),
        ..before.members.clone()
    });
    k.inputs.push(before);
    k.body.push(BodyNodeData {
        op: 1,
        args: vec![OperandData::Extended {
            init: 1,
            body: 0,
            count: sum(1, true, &[(1, LENGTH), (-1, END)]),
            own: OwnItemsData::up_to_reader(),
        }],
        len: number(1),
    });
    let b = &mut d.plans[0].units[3].binding;
    b.body_nodes.push(node(5));
    b.inputs.push(TargetData {
        pin: pin(),
        ..target(4, variable(VarData::Dim(3)), ends(1))
    });
    d
}

/// The sum of port 1 changes, in the guard that ends it and in its count.
fn change_sum(d: &mut DeploymentData, change: &dyn Fn(&mut Words)) {
    let port = &mut d.contracts[3].inputs[1];
    change(&mut port.view.guards[2].words);
    change(&mut port.members.words);
}

/// The count of the operand that goes on with the unit's own values.
fn count_of_all(d: &mut DeploymentData) -> &mut AffineData {
    match &mut d.contracts[3].body[1].args[0] {
        OperandData::Extended { count, .. } => count,
        _ => panic!("the second node reads by an extended operand"),
    }
}

/// The rows of the step that this operand takes.
fn own_rows(d: &mut DeploymentData) -> &mut OwnItemsData {
    match &mut d.contracts[3].body[1].args[0] {
        OperandData::Extended { own, .. } => own,
        _ => panic!("the second node reads by an extended operand"),
    }
}

#[test]
fn a_whole_step_may_read_the_positions_before_it_and_go_on_with_its_own() {
    let f = check(&whole_step()).expect("each key is of a known form");
    // The edge is learned from the extended operand: no other reads the chain.
    assert_eq!(f.parts.chain, CHAIN);
    assert_eq!(
        f.plans[0].stages.iter().map(|s| s.kept).collect::<Vec<_>>(),
        [true, false, false]
    );
}

#[test]
fn a_whole_step_that_counts_otherwise_is_refused() {
    let refused = |change: &dyn Fn(&mut DeploymentData)| refused_at_port(whole_step(), 1, change);
    // The operand leaves the token's own position out, or takes one more; or it counts by the first
    // token and not by the end, or by the port's own count.
    refused(&|d| count_of_all(d).linear.constant = 0);
    refused(&|d| count_of_all(d).linear.constant = 2);
    refused(&|d| *count_of_all(d) = sum(1, true, &[(1, LENGTH), (-1, FIRST)]));
    refused(&|d| *count_of_all(d) = sum(0, false, &[(1, LENGTH), (-1, END), (1, FIRST)]));
    // The port has one member more or fewer, counts as a read up to the token does, or by another
    // table than the pin's.
    for more in [1, -1] {
        refused(&|d| d.contracts[3].inputs[1].members.linear.constant = more);
    }
    refused(&|d| d.contracts[3].inputs[1].members = sum(1, true, &[(1, LENGTH), (-1, END)]));
    refused(&|d| change_sum(d, &|w| w[2].1.index.constant = FIRST + 8));
    // The guard that ends the port's members is no sum of its count: of another table, of one
    // member more or fewer, or without the member; or there is none.
    refused(&|d| d.contracts[3].inputs[1].members.words[2].1.index.constant = FIRST + 8);
    refused(&|d| {
        d.contracts[3].inputs[1].view.guards[2].words[2]
            .1
            .index
            .constant = FIRST + 8
    });
    for end in [0, -2] {
        refused(&|d| {
            d.contracts[3].inputs[1].view.guards[2].linear.constant = end;
        });
    }
    refused(&|d| {
        d.contracts[3].inputs[1].view.guards[2].linear.terms.clear();
    });
    refused(&|d| d.contracts[3].inputs[1].view.guards.truncate(2));
    // The own rows end one before the reader, or stand two apart.
    refused(&|d| own_rows(d).last.linear.constant = -1);
    refused(&|d| own_rows(d).every = 2);
    // The pin has no guard, or its first is of the token after.
    refused(&|d| {
        d.contracts[3].inputs[1].pin.as_mut().expect("a pin").guards = vec![];
    });
    refused(&|d| {
        d.contracts[3].inputs[1].pin.as_mut().expect("a pin").guards[0]
            .linear
            .constant = 1
    });
}

#[test]
fn positions_before_a_whole_step_under_another_key_or_reader_are_refused() {
    let refused = |change: &dyn Fn(&mut DeploymentData)| refused_at_port(whole_step(), 1, change);
    // An operand that reads the port alone, beside the extended one and in its place: the graph
    // asks for the record's own positions too.
    refused(&|d| {
        d.reference_graph.nodes[5]
            .inputs
            .push(input(4, CHAIN, 0, None));
        d.contracts[3].body[1].args.push(OperandData::Input(1));
    });
    refused(&|d| d.contracts[3].body[1].args[0] = OperandData::Input(1));
    refused(&|d| {
        d.contracts[3].body[1].args[0] = OperandData::Input(1);
        d.reference_graph.nodes[5].inputs[0].pick = PickData::Group;
    });
    // Two reads, of which one is over another edge than the chain.
    refused(&|d| {
        let again = d.contracts[3].body[1].args[0].clone();
        d.contracts[3].body[1].args.push(again);
        d.reference_graph.nodes[5]
            .inputs
            .push(input(4, BACK, 0, None));
    });
    // The graph leaves the token out, or stops at some step of the chain; it reads the ends of
    // blocks. (Of a group: `a_whole_step_of_tokens_alone_in_their_group_goes_on`.)
    for (lo, hi) in [(1, None), (0, Some(WINDOW)), (0, Some(1))] {
        refused(&|d| d.reference_graph.nodes[5].inputs[0] = input(4, CHAIN, lo, hi));
    }
    refused(&|d| d.reference_graph.nodes[5].inputs[0].pick = PickData::Ends(4));
    // The port names the ends of blocks of four, or positions from a word of the token on; another
    // request; or no pinned one.
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = ends(4));
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = behind_word());
    refused(&|d| d.plans[0].units[3].binding.inputs[1].group = number(0));
    refused(&|d| d.plans[0].units[3].binding.inputs[1].pin = None);
}

/// [`whole_step`] behind a window of [`WINDOW`] steps: the port has the positions from the first
/// one that the token reads on, word 40 of the token's, and both counts are less by it.
fn whole_step_in_window() -> DeploymentData {
    let mut d = whole_step();
    d.reference_graph.nodes[5].inputs[0] = input(4, CHAIN, 0, Some(WINDOW));
    let low = || (-1, word(40).words.remove(0).1);
    count_of_all(&mut d).words.push(low());
    let port = &mut d.contracts[3].inputs[1];
    port.members.words.push(low());
    port.view.guards[2].words.push(low());
    port.view.bounds = vec![count(TOKENS).linear, linear(WINDOW as i64, vec![])];
    d.plans[0].units[3].binding.inputs[1].index = behind_word();
    d
}

#[test]
fn a_whole_step_may_read_the_last_positions_before_it_through_a_window() {
    let f = check(&whole_step_in_window()).expect("each key is of a known form");
    assert_eq!(f.parts.chain, CHAIN);
    assert_eq!(
        f.plans[0].stages.iter().map(|s| s.kept).collect::<Vec<_>>(),
        [true, false, false]
    );
}

/// The words of a term, each with its factor.
type Words = Vec<(i64, WordData)>;

/// Each differs from [`whole_step_in_window`] in one thing.
#[test]
fn a_whole_step_that_counts_its_window_otherwise_is_refused() {
    let refused =
        |change: &dyn Fn(&mut DeploymentData)| refused_at_port(whole_step_in_window(), 1, change);
    let members = change_sum;
    // The port keeps what is before the window: the count without the first position read.
    refused(&|d| {
        members(d, &|w| {
            w.pop();
        })
    });
    // The first token of the request is counted twice, by its factor and by a word more, or taken
    // away.
    refused(&|d| members(d, &|w| w[2].0 = 2));
    refused(&|d| members(d, &|w| w[2].0 = -1));
    refused(&|d| {
        members(d, &|w| {
            let first = w[2].clone();
            w.insert(3, first)
        })
    });
    // The first position read is that of the token before: in the port's count, in the operand's,
    // in both, and in the name alone.
    let before = |w: &mut (i64, WordData)| w.1.index.constant -= 1;
    refused(&|d| members(d, &|w| before(&mut w[3])));
    refused(&|d| before(&mut count_of_all(d).words[2]));
    refused(&|d| {
        members(d, &|w| before(&mut w[3]));
        before(&mut count_of_all(d).words[2]);
    });
    refused(&|d| before(&mut d.plans[0].units[3].binding.inputs[1].index.words[0]));
    // It is added, or stands before the pin's word.
    refused(&|d| members(d, &|w| w[3].0 = 1));
    refused(&|d| members(d, &|w| w.swap(2, 3)));
    // The operand's count leaves it out, or has the pin's word too.
    refused(&|d| {
        count_of_all(d).words.pop();
    });
    refused(&|d| {
        let first = d.contracts[3].inputs[1].members.words[2].clone();
        count_of_all(d).words.insert(2, first);
    });
    // The name is the member's number alone, as without a window.
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = ends(1));
    // The graph's window is longer or shorter than the port's bound, has no end, or leaves the
    // token out; and the port's bound is another, or missing.
    for (lo, hi) in [
        (0, Some(WINDOW + 1)),
        (0, Some(WINDOW - 1)),
        (0, None),
        (1, Some(WINDOW)),
    ] {
        refused(&|d| d.reference_graph.nodes[5].inputs[0] = input(4, CHAIN, lo, hi));
    }
    refused(&|d| d.contracts[3].inputs[1].view.bounds[1].constant = WINDOW as i64 - 1);
    refused(&|d| d.contracts[3].inputs[1].view.bounds.truncate(1));
}

/// **A whole step without a picture in a graph that reads groups.** Its unit names no token by its
/// place, so it is for tokens that are each alone in their group, and the operand goes on as if the
/// graph read none.
#[test]
fn a_whole_step_of_tokens_alone_in_their_group_goes_on() {
    let by_group = |mut d: DeploymentData| {
        d.reference_graph.nodes[5].inputs[0].pick = PickData::Group;
        d
    };
    for whole in [whole_step, whole_step_in_window] {
        let d = by_group(whole());
        assert!(check(&d).is_ok() && alone(&d));
        // One change each. The unit names its token by its place, as one with a picture does.
        refused_at_port(by_group(whole()), 1, |d| {
            d.plans[0].units[3].binding.inputs[0] = target(1, word(40), word(56));
            assert!(!alone(d));
        });
        // The graph leaves the token's own step out, or the operand is the port alone.
        refused_at_port(by_group(whole()), 1, |d| {
            d.reference_graph.nodes[5].inputs[0].lo = 1
        });
        refused_at_port(by_group(whole()), 1, |d| {
            d.contracts[3].body[1].args[0] = OperandData::Input(1)
        });
    }
    // The group is read over another window than the port's.
    for hi in [None, Some(WINDOW - 1), Some(WINDOW + 1)] {
        refused_at_port(by_group(whole_step_in_window()), 1, |d| {
            d.reference_graph.nodes[5].inputs[0].hi = hi
        });
    }
    refused_at_port(by_group(whole_step()), 1, |d| {
        d.reference_graph.nodes[5].inputs[0].hi = Some(WINDOW)
    });
}

/// Behind a window too the port lacks the step's own tokens: an operand that reads it alone, in the
/// place of the one that goes on or beside it, would miss them. Its last members are shown all the
/// same (`last_members` speaks of what goes on from it), so this rule alone refuses it.
#[test]
fn the_last_positions_before_a_whole_step_read_alone_are_refused() {
    let refused =
        |change: &dyn Fn(&mut DeploymentData)| refused_at_port(whole_step_in_window(), 1, change);
    refused(&|d| d.contracts[3].body[1].args[0] = OperandData::Input(1));
    refused(&|d| {
        d.reference_graph.nodes[5]
            .inputs
            .push(input(4, CHAIN, 0, Some(WINDOW)));
        d.contracts[3].body[1].args.push(OperandData::Input(1));
    });
}

/// A token that goes on starts from the state before its request's piece, and from no other port.
#[test]
fn a_token_that_starts_from_another_port_is_refused() {
    let refused = |unit: u64, change: &dyn Fn(&mut TargetData, &mut PortData)| {
        let mut d = going_on();
        change(
            &mut d.plans[0].units[3].binding.inputs[0],
            &mut d.contracts[3].inputs[0],
        );
        let site = Site {
            plan: Some(0),
            unit: Some(UnitIx(unit)),
            contract: None,
            buffer: None,
            port: Some(0),
            node: None,
        };
        assert_eq!(
            check(&d),
            Err(Refusal::Failed {
                rule: Rule::KeyForms,
                cause: PORT_KEY,
                site,
                values: vec![]
            })
        );
    };
    // The step before the token, as many times as the token's flag says; the state after the next
    // request's first token.
    refused(3, &|t, p| {
        (*t, *p) = (target(4, number(-3), item()), port(word(40)))
    });
    refused(3, &|t, _| t.index.linear.constant = 1);
    // The port names the piece's first token by another table than the one that the token goes on
    // by.
    refused(3, &|t, _| t.index.words[0].1.buffer = BufferIx(0));
    // The token's own value, and a position of request 0. By its key the port is none of the step
    // before, so its edge is taken for the weights', and the weight's own port is the first that
    // does not fit.
    refused(0, &|t, p| {
        (*t, *p) = (target(4, number(-2), item()), port(number(1)))
    });
    refused(0, &|t, _| t.group = number(0));
    // It goes on by another word than the one that the port's name has: another table's, or the
    // next request's start.
    for change in [
        &|w: &mut WordData| w.index.constant = 73,
        &|w: &mut WordData| w.buffer = BufferIx(0),
    ] as [&dyn Fn(&mut WordData); 2]
    {
        refused_at_last(going_on(), |d| {
            if let OperandData::Carry { cont, .. } = &mut d.contracts[3].body[0].args[0] {
                change(&mut cont.words[0].1);
            }
        });
    }
    // The graph reads the state of the step itself, of two steps back, or of every step before.
    for (lo, hi) in [(0, Some(1)), (0, Some(2)), (2, Some(3)), (1, None)] {
        refused_at_last(going_on(), |d| {
            d.reference_graph.nodes[4].inputs[0] = input(4, BACK, lo, hi)
        });
    }
    // A second operand takes the port alone: from the piece's second token on that is not the step
    // before.
    refused_at_last(going_on(), |d| {
        d.reference_graph.nodes[4]
            .inputs
            .push(input(4, BACK, 1, Some(2)));
        d.contracts[3].body[0].args.push(OperandData::Input(0));
    });
}

/// The tables of the host's words, a word a row: of how many rows from before the step it reads
/// behind the window, and behind another one, and how many blocks are closed at it. And a word a
/// request: how many blocks were closed before the step.
const HAD: i64 = 120;
const OTHER_HAD: i64 = 130;
const CLOSED: i64 = 140;
const BEFORE: i64 = 150;
/// Positions a block.
const FOUR: i64 = 4;

/// Entry `d + more` of the table at word `at`, `k` times.
fn of_table(k: i64, at: i64, more: i64, d: u64) -> (i64, WordData) {
    let mut w = word(at + more).words.remove(0).1;
    w.index.terms[0].1 = VarData::Dim(d);
    (k, w)
}

/// `len[r] - T[r + 1] + T[r]`, `k` times, for the request at coordinate `d`.
fn old_length(k: i64, d: u64) -> Words {
    vec![
        of_table(k, LENGTH, 0, d),
        of_table(-k, FIRST, 1, d),
        of_table(k, FIRST, 0, d),
    ]
}

/// `c >= 0` for each row of each request, and only where `more` holds.
fn for_rows(more: Vec<AffineData>, constant: i64, words: Words) -> AssertData {
    let mut guards = vec![
        AffineData {
            linear: linear(0, vec![(1, VarData::Dim(0))]),
            words: vec![of_table(-1, FIRST, 0, 1)],
        },
        AffineData {
            linear: linear(-1, vec![(-1, VarData::Dim(0))]),
            words: vec![of_table(1, FIRST, 1, 1)],
        },
    ];
    guards.extend(more);
    AssertData::AllHold {
        rank: 2,
        bounds: vec![count(TOKENS).linear, count(PICKS).linear],
        guards,
        conclusion: AffineData {
            linear: linear(constant, vec![]),
            words,
        },
    }
}

/// `c >= 0` for each request.
fn for_requests(constant: i64, words: Words) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![count(PICKS).linear],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(constant, vec![]),
            words,
        },
    }
}

/// Both halves of what table `had` is behind the window that begins at the words of table `low`.
fn said_of_had(had: i64, low: i64) -> [AssertData; 2] {
    let word = |k| of_table(k, had, 0, 0);
    let mut below = vec![word(1)];
    below.extend(old_length(-1, 1));
    below.push(of_table(1, low, 0, 0));
    let mut above = old_length(1, 1);
    above.extend([of_table(-1, low, 0, 0), word(-1)]);
    let some = AffineData {
        linear: linear(-1, vec![]),
        words: vec![word(1)],
    };
    [for_rows(vec![], 0, below), for_rows(vec![some], 0, above)]
}

/// Both halves of what table `BEFORE` is for blocks of `block`.
fn said_of_before(block: i64) -> [AssertData; 2] {
    let mut below = vec![of_table(block, BEFORE, 0, 0)];
    below.extend(old_length(-1, 0));
    let mut above = old_length(1, 0);
    above.push(of_table(-block, BEFORE, 0, 0));
    [for_requests(block - 1, below), for_requests(0, above)]
}

/// Both halves of what table `CLOSED` is for blocks of `block`.
fn said_of_closed(block: i64) -> [AssertData; 2] {
    let half = |k: i64, constant| {
        let words = vec![
            of_table(k, LENGTH, 0, 1),
            of_table(-k, FIRST, 1, 1),
            of_table(-k * block, CLOSED, 0, 0),
        ];
        let AssertData::AllHold {
            rank,
            bounds,
            guards,
            mut conclusion,
        } = for_rows(vec![], constant, words)
        else {
            panic!("a fact over rows");
        };
        conclusion.linear.terms = vec![(k, VarData::Dim(0))];
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        }
    };
    [half(1, 1), half(-1, block - 2)]
}

/// The facts of the first launch of the unit that computes a whole step.
fn first_facts(d: &mut DeploymentData) -> &mut Vec<AssertData> {
    let events = &mut d.contracts[3].events;
    if events.is_empty() {
        events.push(EventData {
            launches: vec![],
            preds: vec![],
            int_pre: vec![],
            reads: vec![],
            writes: vec![],
            int_post: vec![],
        });
    }
    &mut events[0].int_pre
}

/// The count of the port with the positions from before the step.
fn port_count(d: &mut DeploymentData) -> &mut AffineData {
    &mut d.contracts[3].inputs[1].members
}

/// [`whole_step_in_window`] for steps longer than the window: the host says how many rows each row
/// reads from before the step. The guard that ends them stays the sum.
fn whole_step_past_window() -> DeploymentData {
    let mut d = whole_step_in_window();
    *port_count(&mut d) = word(HAD);
    first_facts(&mut d).extend(said_of_had(HAD, 40));
    d
}

/// [`whole_step`] over entries that stand for blocks of [`FOUR`] positions: the port has the blocks
/// that were closed before the step, and the operand goes on with the rows that each close one.
fn whole_step_by_blocks() -> DeploymentData {
    let mut d = whole_step();
    d.reference_graph.nodes[5].inputs[0].pick = PickData::Ends(FOUR as u64);
    let port = &mut d.contracts[3].inputs[1];
    port.members = pinned(BEFORE, WordKindData::I32);
    port.view.guards[2].linear = linear(-FOUR, vec![(-FOUR, VarData::Dim(1))]);
    *count_of_all(&mut d) = word(CLOSED);
    *own_rows(&mut d) = OwnItemsData {
        last: AffineData {
            linear: linear(-1, vec![]),
            words: vec![
                of_table(1, FIRST, 1, 3),
                of_table(-1, LENGTH, 0, 3),
                of_table(FOUR, CLOSED, 0, 0),
            ],
        },
        every: FOUR as u64,
    };
    d.plans[0].units[3].binding.inputs[1].index = ends(FOUR);
    first_facts(&mut d).extend(said_of_before(FOUR));
    first_facts(&mut d).extend(said_of_closed(FOUR));
    d
}

#[test]
fn a_whole_step_may_count_the_rows_before_it_by_a_word_of_the_host() {
    for whole in [whole_step_past_window(), whole_step_by_blocks()] {
        let f = check(&whole).expect("each key is of a known form");
        assert_eq!(f.parts.chain, CHAIN);
    }
}

/// **A word in the count's place is held against this port's own tables.** In each case the first
/// launch says of the word what it truly is, and it is not the number of this port's rows.
#[test]
fn a_word_that_is_not_this_ports_count_is_refused() {
    let refused =
        |change: &dyn Fn(&mut DeploymentData)| refused_at_port(whole_step_past_window(), 1, change);
    // The word of another window, whose first positions are another table; in short requests the
    // two agree.
    refused(&|d| {
        *port_count(d) = word(OTHER_HAD);
        first_facts(d).extend(said_of_had(OTHER_HAD, 56));
    });
    // The word of the row before.
    refused(&|d| *port_count(d) = word(HAD - 1));
    // The word of another store: of the rows of other lengths, or by other first rows.
    for (from, to) in [(LENGTH, LENGTH + 8), (FIRST, FIRST + 8)] {
        refused(&|d| {
            for f in first_facts(d) {
                let AssertData::AllHold { conclusion, .. } = f else {
                    panic!("a fact over rows");
                };
                for (_, w) in &mut conclusion.words {
                    if w.index.constant == from {
                        w.index.constant = to;
                    }
                }
            }
        });
    }
    // How many blocks are closed at the row, itself among them; how many were before the step.
    refused(&|d| {
        *port_count(d) = word(CLOSED);
        first_facts(d).extend(said_of_closed(FOUR));
        first_facts(d).extend(said_of_closed(1));
    });
    refused(&|d| {
        *port_count(d) = pinned(BEFORE, WordKindData::I32);
        first_facts(d).extend(said_of_before(FOUR));
        first_facts(d).extend(said_of_before(1));
    });
    // Both halves, with first positions that are not those of the guard.
    refused(&|d| *first_facts(d) = said_of_had(HAD, 56).to_vec());
    // One half alone, in one launch or with the other in a later one; or nothing.
    for half in [0, 1] {
        refused(&|d| {
            first_facts(d).remove(half);
        });
        refused(&|d| {
            let one = first_facts(d).remove(half);
            let mut later = d.contracts[3].events[0].clone();
            later.int_pre = vec![one];
            d.contracts[3].events.push(later);
        });
    }
    refused(&|d| first_facts(d).clear());
    // The word is counted twice, or one more is added.
    refused(&|d| port_count(d).words[0].0 = 2);
    refused(&|d| port_count(d).linear.constant = 1);
    // The pin finds the row's request otherwise than the facts.
    refused(&|d| {
        d.contracts[3].inputs[1].pin.as_mut().expect("a pin").guards[1]
            .linear
            .constant = 0;
    });
}

/// Each differs from [`whole_step_by_blocks`] in one thing.
#[test]
fn a_whole_step_that_counts_its_blocks_otherwise_is_refused() {
    let refused =
        |change: &dyn Fn(&mut DeploymentData)| refused_at_port(whole_step_by_blocks(), 1, change);
    // A word a row in the place of the word a request.
    refused(&|d| {
        *port_count(d) = word(HAD);
        first_facts(d).extend(said_of_had(HAD, 40));
    });
    refused(&|d| *port_count(d) = pinned(BEFORE + 1, WordKindData::I32));
    // One of the four facts is missing, or all four speak of blocks of another length.
    for i in 0..4 {
        refused(&|d| {
            first_facts(d).remove(i);
        });
    }
    refused(&|d| {
        *first_facts(d) = [said_of_before(2), said_of_closed(2)].concat();
    });
    // The guard ends the port at open blocks, or counts positions.
    refused(&|d| d.contracts[3].inputs[1].view.guards[2].linear.constant = -1);
    refused(&|d| {
        d.contracts[3].inputs[1].view.guards[2].linear = linear(-1, vec![(-1, VarData::Dim(1))]);
    });
    // The operand has a member more or fewer, or counts by the port's word.
    refused(&|d| count_of_all(d).linear.constant = 1);
    refused(&|d| *count_of_all(d) = pinned(BEFORE, WordKindData::I32));
    refused(&|d| *count_of_all(d) = word(CLOSED - 1));
    // Its last row is the one behind, that of an open block, or of the request behind; or its rows
    // stand one apart.
    refused(&|d| own_rows(d).last.linear.constant = 0);
    refused(&|d| *own_rows(d) = OwnItemsData::up_to_reader());
    refused(&|d| own_rows(d).last.words[0] = of_table(1, FIRST, 2, 3));
    refused(&|d| own_rows(d).last.words[2].0 = 1);
    refused(&|d| own_rows(d).every = 1);
    // The name is that of positions, or of longer blocks; or the graph reads others.
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = ends(1));
    refused(&|d| d.plans[0].units[3].binding.inputs[1].index = ends(8));
    for pick in [PickData::Each, PickData::Group, PickData::Ends(8)] {
        refused(&|d| d.reference_graph.nodes[5].inputs[0].pick = pick);
    }
    refused(&|d| d.reference_graph.nodes[5].inputs[0].hi = Some(WINDOW));
}
