//! **What the deployment is to the core**: `one_d()`, written out. `data::deployment` returns plan
//! data, and proves that the data denotes this value (`data`), so the deployment that the real
//! checks accept and the one that the proofs speak of cannot differ.
//!
//! Two plans, eight contracts:
//!
//! | Plan | Unit | Contract | Event |
//! |---|---|---|---|
//! | 0 | 0 | 0 | the host fills the slot (1) with the table from its source (2) |
//! | 0 | 1 | 1 | the GPU copies the slot to the table (0) |
//! | 1 | 0 | 2 | the host fills the slot (1) with a row's client values from the inbox (2) |
//! | 1 | 1 | 3 | the GPU copies the slot to its block (3) |
//! | 1 | 2 | 4 | the lookup: the token's row of the table, to the logits (6) |
//! | 1 | 3 | 5 | the sampler over the logits, to the token (4) |
//! | 1 | 4 | 6 | the GPU copies the sampled token to the outbox (5) |
//! | 1 | 5 | 7 | the reading host reads the outbox |
#[cfg(verus_keep_ghost)]
pub(crate) use crate::deploy::{
    alloc_of, back_names, block_cell, client_names, code, copy_of_block, copy_slots, dim,
    load_name, load_no, logits_place, look_code, node_id, num, one_by_one, one_devices, pick_code,
    pick_names, pick_slots, picked_place, plain, position_place, read_names, reads_node, row_count,
    row_name, row_names, settings_place, start_of, table_names, table_place, term, terms,
    token_place, unit_of_contract,
};
use super::data::ValuePlace;
#[cfg(verus_keep_ghost)]
use super::feed::*;
#[cfg(verus_keep_ghost)]
use super::data::{I64, U32};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
pub use super::views::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The cell of the value at `p`: coordinate 0 is the item, 2 the number. A row of one number is
/// placed by the row alone, the form in which the session's startup reads the promise of a token
/// that a later step takes on the GPU.
pub open spec fn value_cell(p: ValuePlace) -> Cell {
    if p.stride != 0 && p.count == 1 {
        Cell {
            buffer: BufferId(p.buffer as nat),
            offset: plain(term(p.first as int, p.stride as int, dim(0))),
            dtype: DType { width: p.width as nat },
        }
    } else {
        crate::deploy::value_cell(p)
    }
}

// ---------------------------------------------------------------- Contracts
/// What the lookup's call gets: the table, the block, the logits and the kept output, each by its
/// first byte. No number: the row count is a number of the record, and a launch that reads one is
/// not kept in a captured graph.
pub open spec fn look_slots() -> Seq<ArgSlot> {
    seq![start_of(0), start_of(3), start_of(6), start_of(4)]
}

/// The lookup's event: table, block and, where the block says so, the kept output to the logits.
pub open spec fn look_event() -> AtomicEvent {
    AtomicEvent {
        int_pre: seq![rows_bounded(1, -1), rows_bounded(-1, 1)] + look_facts(),
        ..kernel_event(
            2,
            look_code(),
            look_slots(),
            seq![block_view(0, 4, 4, 0, false), block_view(3, 12, 4, 0, false), kept_entry_view()],
            block_view(6, 2, 4, 0, true),
        )
    }
}

/// The sampler's event: logits and block to the token.
pub open spec fn pick_event() -> AtomicEvent {
    stating(
        kernel_event(
            4,
            pick_code(),
            pick_slots(),
            seq![block_view(6, 2, 4, 0, false), block_view(3, 12, 4, 0, false)],
            block_view(4, 1, 8, 1, true),
        ),
        token_facts(),
    )
}

/// The first kernel: the word that the step computes on, from the leaf or from the step before, and
/// that token's row of the table. Its ports: token, table, the output of the step before.
pub open spec fn look_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![look_event()],
        items: plain(n),
        inputs: seq![port_at(token_place(3), n), port_at(table_place(0), n), kept_port()],
        body: seq![
            BodyNode {
                op: OpId(6),
                args: seq![Operand::Input(0), Operand::Input(2)],
                len: plain(num(1)),
            },
            BodyNode {
                op: OpId(4),
                args: seq![Operand::Body(0), Operand::Input(1)],
                len: plain(num(2)),
            },
        ],
        outputs: seq![
            Output {
                view: value_view(logits_place(6), n, true),
                source: Operand::Body(1),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
    }
}

/// The contracts, by number.
pub open spec fn one_contracts() -> Seq<KernelContract> {
    seq![
        table_contract(fill(4), 2, 1),
        table_contract(upload(0, 4), 1, 0),
        client_contract(block_fill(), 2, 1),
        client_contract(block_upload(), 1, 3),
        look_contract(),
        pick_contract(),
        back_contract(),
        read_contract(),
    ]
}

/// The contracts, one by one.
pub proof fn lemma_contract_list()
    ensures
        one_contracts().len() == 8,
        one_contracts()[0] == table_contract(fill(4), 2, 1) && one_contracts()[1] == table_contract(
            upload(0, 4),
            1,
            0,
        ),
        one_contracts()[2] == client_contract(block_fill(), 2, 1) && one_contracts()[3]
            == client_contract(block_upload(), 1, 3),
        one_contracts()[4] == look_contract() && one_contracts()[5] == pick_contract(),
        one_contracts()[6] == back_contract() && one_contracts()[7] == read_contract(),
{
}

// ---------------------------------------------------------------- Plans
/// The lookup's names.
pub open spec fn look_names() -> Binding {
    row_names(
        seq![node_id(6), node_id(4)],
        seq![row_name(0), load_name(3), kept_name(of_word(num(0), 1, 11))],
        seq![row_name(4)],
    )
}

/// The load plan. A buffer that is kept has one number in every plan, so this one has buffers 3 and
/// 4 too, and reads and writes neither.
pub open spec fn load_execution_plan() -> ExecutionPlan {
    ExecutionPlan {
        units: seq![unit_of_contract(0, table_names(), 1), unit_of_contract(1, table_names(), 0)],
        streams: 2,
        sync: one_by_one(2),
        entry: seq![states(table_place(2), num(1), load_name(3))],
        exit: seq![states(table_place(0), num(1), load_name(3))],
        frame: frame_of(
            Seq::empty(),
            seq![
                alloc_of(1, 16),
                alloc_of(0, 16),
                alloc_of(0, 16),
                alloc_of(1, 48),
                alloc_of(1, 8),
            ],
        ),
    }
}

/// The token plan.
pub open spec fn token_execution_plan() -> ExecutionPlan {
    let n = row_count();
    ExecutionPlan {
        units: token_steps(),
        streams: 3,
        sync: one_by_one(6),
        entry: seq![
            states(table_place(0), num(1), load_name(3)),
            states(position_place(2), n, row_name(1)),
            states(token_place(2), n, row_name(0)),
            states(settings_place(2), n, row_name(2)),
            kept_entry(),
        ],
        exit: seq![
            states(table_place(0), num(1), load_name(3)),
            states(picked_place(5), n, row_name(5)),
            states(picked_place(4), n, row_name(5)),
        ],
        frame: frame_of(
            seq![ParamRange { lo: 1, hi: 1 }, ParamRange { lo: 0, hi: 1 }],
            seq![
                alloc_of(1, 16),
                alloc_of(0, 48),
                alloc_of(0, 48),
                alloc_of(1, 48),
                alloc_of(1, 8),
                alloc_of(2, 8),
                alloc_of(1, 8),
            ],
        ),
    }
}

// ---------------------------------------------------------------- The graph
/// The nodes: token, position, settings, table, the token's row of the table, the sampled token,
/// the word that the step computes on. The last reads the token of its own step and, over the feed
/// edge 2, the sampled token of the step before.
pub open spec fn one_nodes() -> Seq<GraphNode> {
    seq![
        GraphNode { op: OpId(0), inputs: Seq::empty() },
        GraphNode { op: OpId(1), inputs: Seq::empty() },
        GraphNode { op: OpId(2), inputs: Seq::empty() },
        GraphNode { op: OpId(3), inputs: Seq::empty() },
        GraphNode { op: OpId(4), inputs: seq![reads_node(6, 0, 0), reads_node(3, 1, 1)] },
        GraphNode {
            op: OpId(5),
            inputs: seq![reads_node(4, 0, 0), reads_node(2, 0, 0), reads_node(1, 0, 0)],
        },
        GraphNode { op: OpId(6), inputs: seq![reads_node(0, 0, 0), reads_node(5, 2, 1)] },
    ]
}

/// The kinds of the ops.
pub open spec fn one_kinds() -> Seq<OpKind> {
    seq![
        OpKind::ClientInput,
        OpKind::ClientInput,
        OpKind::ClientInput,
        OpKind::Weight,
        OpKind::Continuous,
        OpKind::Discrete,
        OpKind::Continuous,
    ]
}

/// The nodes of stage `s`: 0 gives a token, 1 only takes one in, 2 loads.
pub open spec fn one_stage(s: nat) -> ISet<GraphNodeId> {
    ISet::new(
        |n: GraphNodeId|
            n.sub == 0 && if s == 0 {
                n.base < 7 && n.base != 3
            } else if s == 1 {
                n.base < 2
            } else {
                n.base == 3
            },
    )
}

/// How many numbers node `n` has.
pub open spec fn one_len(n: nat) -> nat {
    if n == 2 {
        7
    } else if n == 3 {
        4
    } else if n == 4 {
        2
    } else if n < 7 {
        1
    } else {
        0
    }
}

/// The graph. No law is used, and no history is padded.
pub open spec fn one_graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 7,
            |n: GraphNodeId| one_nodes()[n.base as int],
        ),
        kinds: IMap::new(|o: OpId| o.0 < 7, |o: OpId| one_kinds()[o.0 as int]),
        laws: LawEnv {
            apply: |l: LawId, g: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| None,
            partition: |op: OpId, axis: PartitionAxis, extent: nat, ps: Seq<ISet<nat>>| None,
        },
        stages: IMap::new(|s: StageId| s.0 < 3, |s: StageId| one_stage(s.0)),
        outputs: IMap::new(|s: StageId| s.0 == 0, |s: StageId| seq![node_id(5)]),
        lens: |v: ValueId| one_len(v.node.base),
        padding: PaddingSpec { pad: None, padded: IMap::empty() },
    }
}

/// Every rewrite is the identity.
pub open spec fn one_cert() -> RewriteCert {
    RewriteCert {
        rewrites: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 7,
            |n: GraphNodeId| Rewrite::Identity,
        ),
    }
}

} // verus!
