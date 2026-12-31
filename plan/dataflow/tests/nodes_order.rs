//! Rule::ReachingDefs, producers first by node (`check_nodes_ordered`): a plan whose every read
//! node is computed by an earlier unit passes; a unit at or after the reader that computes the read
//! node, a unit past the contracts and a binding shorter than its contract are each refused with
//! their own cause, site and values; a port that never has a member (its count at most 0 at every
//! argument in the ranges) needs no earlier unit; a port that picks an entry of an entry fact by a
//! word its guards keep inside the fact's box needs none either.
use std::sync::Arc;
use coral_plan_ir::each_part::Sequential;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::nodes_order::*;
use coral_plan_ir::refusal::*;
use coral_graph_rewrites::derived::NodesData;
use coral_spec::model::value::WordKindData;

/// The derived graph, which only a read with a name link asks.
const NO_NODES: NodesData = NodesData { expansions: vec![] };

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c),
        words: vec![],
    }
}

fn node(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

fn port() -> PortData {
    PortData {
        view: ViewData {
            rank: 1,
            bounds: vec![lin(1)],
            guards: vec![],
            cells: vec![],
            write_units: vec![],
            codec: 0,
            lane: lin(0),
        },
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

fn target(base: u64) -> TargetData {
    TargetData {
        node: node(base),
        group: aff(0),
        index: aff(0),
        element: aff(0),
        pin: None,
    }
}

/// A contract with `inputs` input ports and `body` body nodes.
fn contract(inputs: usize, body: usize) -> ContractData {
    ContractData {
        events: vec![],
        items: aff(1),
        inputs: (0..inputs).map(|_| port()).collect(),
        body: (0..body)
            .map(|_| BodyNodeData {
                op: 0,
                args: vec![],
                len: aff(1),
            })
            .collect(),
        outputs: vec![],
    }
}

/// A unit of `contract` computing `body` and reading `reads`.
fn unit(contract: u64, body: &[u64], reads: &[u64]) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: body.iter().map(|&b| node(b)).collect(),
            item_group: aff(0),
            item_index: aff(0),
            inputs: reads.iter().map(|&r| target(r)).collect(),
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// Contract 0 computes one node from nothing; contract 1 computes one node from one port.
fn deployment(units: Vec<UnitData>) -> DeploymentData {
    with_entry(units, vec![])
}

/// `deployment` with entry facts.
fn with_entry(units: Vec<UnitData>, entry: Vec<AssertData>) -> DeploymentData {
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
        contracts: vec![contract(0, 1), contract(1, 1)],
        plans: vec![PlanData {
            units,
            streams: 1,
            entry,
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![],
                buffers: vec![],
            },
            captured: None,
            hints: Vec::new(),
        }],
    }
}

/// Node 7 is computed by unit 0 and read by units 1 and 2; node 8 by unit 1 and read by unit 2;
/// node 3 is a leaf.
fn chain() -> Vec<UnitData> {
    vec![unit(0, &[7], &[]), unit(1, &[8], &[7]), unit(1, &[9], &[8])]
}

fn site(unit: u64, contract: u64, port: Option<u64>) -> Site {
    Site {
        plan: Some(0),
        unit: Some(UnitIx(unit)),
        contract: Some(ContractIx(contract)),
        buffer: None,
        port,
        node: None,
    }
}

fn refusal(units: Vec<UnitData>) -> Option<Refusal> {
    let mut steps = 0;
    check_nodes_ordered(
        &deployment(units),
        &Arc::new(NO_NODES),
        &Sequential,
        &mut steps,
    )
    .err()
}

fn refusal_with(units: Vec<UnitData>, entry: Vec<AssertData>) -> Option<Refusal> {
    let mut steps = 0;
    check_nodes_ordered(
        &with_entry(units, entry),
        &Arc::new(NO_NODES),
        &Sequential,
        &mut steps,
    )
    .err()
}

/// What the step before left of node `n`, stored as the port reads it.
fn entry_fact(n: u64) -> AssertData {
    AssertData::Stores {
        view: port().view,
        target: target(n),
    }
}

/// Unit 0 reads node 5 as the step before left it; unit 1 computes node 5 anew.
fn carried() -> Vec<UnitData> {
    vec![unit(1, &[6], &[5]), unit(0, &[5], &[])]
}

fn failed(cause: &'static str, site: Site, values: Vec<i64>) -> Option<Refusal> {
    Some(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

#[test]
fn a_plan_whose_reads_are_computed_earlier_passes() {
    assert_eq!(refusal(chain()), None);
    let mut units = chain();
    units[1] = unit(1, &[8], &[3]);
    assert_eq!(refusal(units), None, "a leaf no unit computes passes");
}

#[test]
fn a_unit_that_reads_the_node_it_computes_is_refused() {
    // Negative control: the fused write-and-read kernel the rule refuses.
    let mut units = chain();
    units[1] = unit(1, &[7], &[7]);
    units[0] = unit(0, &[6], &[]);
    assert_eq!(
        refusal(units),
        failed(CAUSE_NODE_LATER, site(1, 1, Some(0)), vec![1, 0])
    );
}

#[test]
fn a_later_unit_that_computes_the_read_node_is_refused() {
    let mut units = chain();
    units[2] = unit(1, &[7], &[8]);
    assert_eq!(
        refusal(units),
        failed(CAUSE_NODE_LATER, site(1, 1, Some(0)), vec![2, 0])
    );
}

#[test]
fn a_unit_past_the_contracts_is_refused() {
    let mut units = chain();
    units[2] = unit(5, &[9], &[8]);
    assert_eq!(
        refusal(units),
        failed(CAUSE_NO_CONTRACT, site(2, 5, None), vec![5, 2])
    );
}

#[test]
fn a_binding_with_fewer_body_nodes_than_its_contract_is_refused() {
    let mut units = chain();
    units[1] = unit(1, &[], &[7]);
    assert_eq!(
        refusal(units),
        failed(CAUSE_SHORT_BODY, site(1, 1, None), vec![0, 1])
    );
}

#[test]
fn a_binding_with_fewer_inputs_than_its_contract_is_refused() {
    let mut units = chain();
    units[2] = unit(1, &[9], &[]);
    assert_eq!(
        refusal(units),
        failed(CAUSE_SHORT_INPUTS, site(2, 1, None), vec![0, 1])
    );
}

#[test]
fn a_carried_state_read_from_an_entry_fact_before_its_writer_passes() {
    assert_eq!(refusal_with(carried(), vec![entry_fact(5)]), None);
}

#[test]
fn a_carried_state_with_no_entry_fact_of_its_read_is_refused() {
    // Control: without the entry fact, unit 1 computes the node the port reads.
    assert_eq!(
        refusal_with(carried(), vec![]),
        failed(CAUSE_NODE_LATER, site(0, 1, Some(0)), vec![1, 0])
    );
    // An entry fact of another node is no source of this read.
    assert_eq!(
        refusal_with(carried(), vec![entry_fact(4)]),
        failed(CAUSE_NODE_LATER, site(0, 1, Some(0)), vec![1, 0])
    );
}

#[test]
fn a_carried_state_whose_key_loads_a_word_is_refused() {
    // The read's key reads an index word, so the member it names may differ between the step's
    // entry and the reader.
    let keyed = || {
        let word = WordData {
            buffer: BufferIx(0),
            index: lin(0),
            kind: WordKindData::I32,
        };
        TargetData {
            group: AffineData {
                linear: lin(0),
                words: vec![(1, word)],
            },
            ..target(5)
        }
    };
    let mut units = carried();
    units[0].binding.inputs[0] = keyed();
    let fact = AssertData::Stores {
        view: port().view,
        target: keyed(),
    };
    assert_eq!(
        refusal_with(units, vec![fact]),
        failed(CAUSE_NODE_LATER, site(0, 1, Some(0)), vec![1, 0])
    );
}

/// `carried()`, its reading port counting its members by parameter 0, whose range is `range`; with
/// no entry fact, so only an empty port can pass.
fn counted_by(range: (i64, i64)) -> Option<Refusal> {
    let mut d = deployment(carried());
    d.contracts[1].inputs[0].members = AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(0)))],
            stride_terms: vec![],
        },
        words: vec![],
    };
    d.plans[0].frame.params = vec![range];
    let mut steps = 0;
    check_nodes_ordered(&d, &Arc::new(NO_NODES), &Sequential, &mut steps).err()
}

#[test]
fn a_port_that_never_has_a_member_needs_no_earlier_unit() {
    // The count is 0 at every argument (the round before, in a request's first round): no member,
    // nothing to source.
    assert_eq!(counted_by((0, 0)), None);
    // Its twin: the count can be 1, so the later unit computing the read node is refused.
    assert_eq!(
        counted_by((0, 1)),
        failed(CAUSE_NODE_LATER, site(0, 1, Some(0)), vec![1, 0])
    );
    // A constant count of 0 passes as well.
    let mut d = deployment(carried());
    d.contracts[1].inputs[0].members = aff(0);
    assert_eq!(
        check_nodes_ordered(&d, &Arc::new(NO_NODES), &Sequential, &mut 0).err(),
        None
    );
}

// ---------------------------------------------------------------- A port that picks an entry of an
// entry fact
/// The parameter with the number of entries the fact states.
const PREV: u64 = 0;

fn by_param(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![(1, VarData::Param(ParamIx(PREV)))],
        stride_terms: vec![],
    }
}

fn dim(k: u64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![(1, VarData::Dim(k))],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// `src[at + t]`, the word of row `t` in buffer 3.
fn src(at: i64) -> WordData {
    let index = LinearData {
        constant: at,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: vec![],
    };
    WordData {
        buffer: BufferIx(3),
        index,
        kind: WordKindData::I32,
    }
}

fn plus(linear: LinearData, k: i64, w: WordData) -> AffineData {
    AffineData {
        linear,
        words: vec![(k, w)],
    }
}

/// The cell of buffer 1 at eight times `offset`.
fn cell(offset: AffineData) -> CellData {
    let AffineData {
        mut linear,
        mut words,
    } = offset;
    linear.terms.iter_mut().for_each(|t| t.0 *= 8);
    words.iter_mut().for_each(|w| w.0 *= 8);
    CellData {
        buffer: BufferIx(1),
        offset: AffineData { linear, words },
        width: 8,
    }
}

/// Unit 0 reads, for each of 4 rows `t`, entry `src[t]` of the table that the step before left;
/// unit 1 computes the node anew. The entry fact names entry `i` below `prev` by `(-4, i)`.
struct Pick {
    /// The reading port's view and target.
    port: (ViewData, TargetData),
    /// The entry fact's.
    fact: (ViewData, TargetData),
}

fn pick() -> Pick {
    let view = |rows: LinearData, guards: Vec<AffineData>, offset: AffineData| ViewData {
        rank: 3,
        bounds: vec![rows, lin(1), lin(1)],
        guards,
        cells: vec![cell(offset)],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    };
    let named = |index: AffineData| TargetData {
        group: aff(-4),
        index,
        element: dim(2),
        ..target(5)
    };
    let guards = vec![plus(lin(0), 1, src(8)), plus(by_param(-1), -1, src(8))];
    Pick {
        port: (
            view(lin(4), guards, plus(lin(0), 1, src(8))),
            named(plus(lin(0), 1, src(8))),
        ),
        fact: (view(by_param(0), vec![], dim(0)), named(dim(0))),
    }
}

fn picked(change: impl Fn(&mut Pick)) -> Option<Refusal> {
    let mut p = pick();
    change(&mut p);
    let mut units = carried();
    units[0].binding.inputs[0] = p.port.1;
    let mut d = with_entry(
        units,
        vec![
            entry_fact(4),
            AssertData::Stores {
                view: p.fact.0,
                target: p.fact.1,
            },
        ],
    );
    d.contracts[1].inputs[0].view = p.port.0;
    d.plans[0].frame.params = vec![(0, 32)];
    check_nodes_ordered(&d, &Arc::new(NO_NODES), &Sequential, &mut 0).err()
}

fn later() -> Option<Refusal> {
    failed(CAUSE_NODE_LATER, site(0, 1, Some(0)), vec![1, 0])
}

#[test]
fn a_picked_entry_of_an_entry_fact_passes_before_its_writer() {
    assert_eq!(picked(|_| ()), None);
    // More guards, and their order, change nothing.
    assert_eq!(
        picked(|p| {
            p.port.0.guards.push(plus(lin(-1), 1, src(0)));
            p.port.0.guards.reverse();
        }),
        None
    );
    // A constant number of entries.
    assert_eq!(
        picked(|p| {
            p.fact.0.bounds[0] = lin(32);
            p.port.0.guards[1] = plus(lin(31), -1, src(8));
        }),
        None
    );
}

#[test]
fn a_picking_word_that_may_leave_the_box_is_refused() {
    assert_eq!(
        picked(|p| drop(p.port.0.guards.remove(0))),
        later(),
        "no guard says the word is at least 0"
    );
    assert_eq!(
        picked(|p| drop(p.port.0.guards.remove(1))),
        later(),
        "no guard says the word is below the box's bound"
    );
    assert_eq!(
        picked(|p| p.port.0.guards[0].linear = lin(1)),
        later(),
        "the word may be -1"
    );
    assert_eq!(
        picked(|p| p.port.0.guards[1].linear = by_param(0)),
        later(),
        "the word may be the bound itself"
    );
    assert_eq!(
        picked(|p| p.port.0.guards[1].linear = lin(31)),
        later(),
        "the bound is the table's size, not the entries written"
    );
    assert_eq!(
        picked(|p| p.port.0.guards[1].words[0].0 = 1),
        later(),
        "the upper guard has the wrong sign"
    );
}

#[test]
fn a_name_by_another_word_than_the_guards_is_refused() {
    let other_row = |p: &mut Pick| p.port.1.index = plus(lin(0), 1, src(9));
    assert_eq!(
        picked(other_row),
        later(),
        "the name takes the word of another row"
    );
    let other_table = |p: &mut Pick| p.port.1.index.words[0].1.buffer = BufferIx(2);
    assert_eq!(
        picked(other_table),
        later(),
        "the name takes a word of another table"
    );
    let other_kind = |p: &mut Pick| p.port.1.index.words[0].1.kind = WordKindData::U32;
    assert_eq!(
        picked(other_kind),
        later(),
        "the name reads the same bytes as another integer"
    );
    assert_eq!(
        picked(|p| p.port.1.index.linear = lin(1)),
        later(),
        "the name is the entry after the picked one"
    );
    assert_eq!(
        picked(|p| p.port.1.index.words[0].0 = 2),
        later(),
        "the name is twice the word"
    );
}

#[test]
fn a_fact_that_does_not_name_the_picked_entry_is_refused() {
    assert_eq!(picked(|p| p.fact.1.node = node(4)), later(), "another node");
    assert_eq!(
        picked(|p| p.fact.1.group = aff(-3)),
        later(),
        "another group"
    );
    assert_eq!(
        picked(|p| (p.fact.1.group, p.port.1.group) = (dim(0), dim(0))),
        later(),
        "a group that varies with the row"
    );
    assert_eq!(
        picked(|p| p.fact.1.index = aff(0)),
        later(),
        "every entry under one name"
    );
    assert_eq!(
        picked(|p| p.fact.1.index.linear.constant = 1),
        later(),
        "entry i under the name of i + 1"
    );
    assert_eq!(
        picked(|p| p.fact.0.guards.push(plus(lin(0), 1, src(0)))),
        later(),
        "a fact of some entries only"
    );
    assert_eq!(
        picked(|p| p.fact.0.bounds[1] = lin(0)),
        later(),
        "a fact with no point"
    );
    assert_eq!(
        picked(|p| p.fact.0.bounds[2] = by_param(0)),
        later(),
        "a fact that may have no point"
    );
}

#[test]
fn a_paged_read_does_not_pass_as_a_pick() {
    // A page table's word is in the cell; the name is the position, which no word gives.
    let paged = |p: &mut Pick| (p.port.1.index, p.fact.1.index) = (dim(1), dim(1));
    assert_eq!(picked(paged), later());
    // Nor does a name that adds a word to the position, as the pool names a position from the
    // request's length.
    assert_eq!(picked(|p| p.port.1.index.linear = dim(1).linear), later());
}
