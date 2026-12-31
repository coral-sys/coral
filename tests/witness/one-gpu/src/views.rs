//! **What the parts of the plan data denote** (`plan_parts`), one text for each example whose
//! `deploy` has the lookup and the graph.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::plan_numbers::*;
use super::data::ValuePlace;
#[cfg(verus_keep_ghost)]
use super::data::{I64, U32};
#[cfg(verus_keep_ghost)]
use super::size::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The first `count` numbers of `width` bytes of `buffer`, as one block; written when `write`.
pub open spec fn block_view(buffer: nat, count: int, width: nat, codec: nat, write: bool) -> View {
    View {
        rank: 1,
        bounds: seq![num(count)],
        guards: Seq::empty(),
        cells: seq![block_cell(buffer, width)],
        write_units: if write {
            seq![block_cell(buffer, width)]
        } else {
            Seq::empty()
        },
        codec: CodecId(codec),
        lane: num(0),
    }
}

/// The value at `p` for each of `items` items, one member an item; written when `write`.
pub open spec fn value_view(p: ValuePlace, items: Linear, write: bool) -> View {
    View {
        rank: 3,
        bounds: seq![items, num(1), num(p.count as int)],
        guards: Seq::empty(),
        cells: seq![value_cell(p)],
        write_units: if write {
            seq![value_cell(p)]
        } else {
            Seq::empty()
        },
        codec: CodecId(p.codec as nat),
        lane: num(0),
    }
}

/// The value at `p` for each of `items` items is `name`.
pub open spec fn states(p: ValuePlace, items: Linear, name: TargetName) -> MemAssert {
    MemAssert::Stores { view: value_view(p, items, false), target: name }
}

/// The port that reads the value at `p`.
pub open spec fn port_at(p: ValuePlace, items: Linear) -> Port {
    Port {
        view: value_view(p, items, false),
        members: plain(num(1)),
        zero: Seq::empty(),
        mirror: None,
        pin: no_pin(),
    }
}

/// What a copy leaves at `p`: its port `from`, moved.
pub open spec fn copy_of(p: ValuePlace, items: Linear, from: nat) -> Output {
    Output {
        view: value_view(p, items, false),
        source: Operand::Input(from),
        live: Seq::empty(),
        pin: no_pin(),
    }
}

/// A launch without a shape.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn bare_launch(
    kernel: nat,
    device: nat,
    digest: Seq<u8>,
    peer: Option<DeviceId>,
    slots: Seq<ArgSlot>,
) -> Launch {
    Launch {
        kernel: KernelId(kernel),
        rank: RankId(0),
        device: DeviceId(device),
        digest,
        grid: Seq::empty(),
        block: Seq::empty(),
        peer,
        slots,
        comm: None,
    }
}

/// The host's fill of the slot from its source, `words` words of 4 bytes.
pub open spec fn fill(words: int) -> AtomicEvent {
    copy_of_block(
        bare_launch(0, 0, code(0xc1), None, copy_slots(SOURCE as nat, SLOT as nat, 4 * words)),
        block_view(SOURCE as nat, words, 4, 0, false),
        block_view(SLOT as nat, words, 4, 0, true),
    )
}

/// The GPU's copy of the slot to `to`.
pub open spec fn upload(to: nat, words: int) -> AtomicEvent {
    copy_of_block(
        bare_launch(1, 1, code(0xc0), Some(DeviceId(0)), copy_slots(SLOT as nat, to, 4 * words)),
        block_view(SLOT as nat, words, 4, 0, false),
        block_view(to, words, 4, 0, true),
    )
}

/// A copy of the table.
pub open spec fn table_contract(event: AtomicEvent, from: u64, to: u64) -> KernelContract {
    KernelContract {
        events: seq![event],
        items: plain(num(1)),
        inputs: seq![port_at(table_place(from), num(1))],
        body: Seq::empty(),
        outputs: seq![copy_of(table_place(to), num(1), 0)],
    }
}

/// A copy of a row's client values: position, token, settings.
pub open spec fn client_contract(event: AtomicEvent, from: u64, to: u64) -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![event],
        items: plain(n),
        inputs: seq![
            port_at(position_place(from), n),
            port_at(token_place(from), n),
            port_at(settings_place(from), n),
        ],
        body: Seq::empty(),
        outputs: seq![
            copy_of(position_place(to), n, 0),
            copy_of(token_place(to), n, 1),
            copy_of(settings_place(to), n, 2),
        ],
    }
}

/// `c + k * rows` is at least 0.
pub open spec fn rows_bounded(c: int, k: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: plain(term(c, k, Var::Param(rows_param()))),
    }
}

/// A kernel's event: one launch on the GPU, of one thread.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn kernel_event(
    kernel: nat,
    digest: Seq<u8>,
    slots: Seq<ArgSlot>,
    reads: Seq<View>,
    write: View,
) -> AtomicEvent {
    let one = plain(num(1));
    AtomicEvent {
        launches: seq![
            Launch {
                grid: seq![one, one, one],
                block: seq![one, one, one],
                ..bare_launch(kernel, 1, digest, None, slots)
            },
        ],
        preds: Seq::empty(),
        reads,
        writes: seq![write],
        int_pre: seq![rows_bounded(ROWS as int, -1), rows_bounded(-1, 1)],
        int_post: Seq::empty(),
    }
}

/// The second kernel: the sampler over the lookup's row of logits. Its ports: logits, settings,
/// position.
pub open spec fn pick_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![pick_event()],
        items: plain(n),
        inputs: seq![
            port_at(logits_place(LOGITS), n),
            port_at(settings_place(BLOCK), n),
            port_at(position_place(BLOCK), n),
        ],
        body: seq![
            BodyNode {
                op: OpId(5),
                args: seq![Operand::Input(0), Operand::Input(1), Operand::Input(2)],
                len: plain(num(1)),
            },
        ],
        outputs: seq![
            Output {
                view: value_view(picked_place(PICKED), n, true),
                source: Operand::Body(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
    }
}

/// The GPU's copy of the sampled token to the outbox.
pub open spec fn back_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![
            copy_of_block(
                bare_launch(
                    1,
                    1,
                    code(0xc0),
                    Some(DeviceId(2)),
                    copy_slots(PICKED as nat, OUTBOX as nat, 8 * ROWS),
                ),
                block_view(PICKED as nat, ROWS as int, 8, 1, false),
                block_view(OUTBOX as nat, ROWS as int, 8, 1, true),
            ),
        ],
        items: plain(n),
        inputs: seq![port_at(picked_place(PICKED), n)],
        body: Seq::empty(),
        outputs: seq![copy_of(picked_place(OUTBOX), n, 0)],
    }
}

/// The reading host's read of the outbox.
pub open spec fn read_contract() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![bare_launch(3, 2, code(0xc2), None, Seq::empty())],
                preds: Seq::empty(),
                reads: seq![block_view(OUTBOX as nat, ROWS as int, 8, 1, false)],
                writes: Seq::empty(),
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: plain(num(1)),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// A frame whose buffer `b` is allocation `b`, whole.
pub open spec fn frame_of(params: Seq<ParamRange>, allocs: Seq<AllocFrame>) -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| p.0 < params.len(), |p: ParamId| params[p.0 as int]),
        allocs: IMap::new(|a: AllocId| a.0 < allocs.len(), |a: AllocId| allocs[a.0 as int]),
        buffers: IMap::new(
            |b: BufferId| b.0 < allocs.len(),
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// The token plan's units.
pub open spec fn token_steps() -> Seq<Unit> {
    seq![
        unit_of_contract(2, client_names(), 1),
        unit_of_contract(3, client_names(), 0),
        unit_of_contract(4, look_names(), 0),
        unit_of_contract(5, pick_names(), 0),
        unit_of_contract(6, back_names(), 0),
        unit_of_contract(7, read_names(), 2),
    ]
}

/// **The deployment.** Its graph runs as it is.
pub open spec fn one_d() -> Deployment {
    Deployment {
        devices: one_devices(),
        reference_graph: one_graph(),
        cert: one_cert(),
        contracts: IMap::new(|c: ContractId| c.0 < 8, |c: ContractId| one_contracts()[c.0 as int]),
        plans: seq![load_execution_plan(), token_execution_plan()],
    }
}

/// The load plan of `one_d` starts from stored values alone.
pub proof fn lemma_load_entry()
    ensures
        load_no() < one_d().plans.len(),
        forall|x: int|
            0 <= x < one_d().plans[load_no() as int].entry.len() ==> (
            #[trigger] one_d().plans[load_no() as int].entry[x]) is Stores,
{
    assert(one_d().plans[LOAD_PLAN as int] == load_execution_plan());
}

} // verus!
