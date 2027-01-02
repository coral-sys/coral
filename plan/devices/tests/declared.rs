//! **What a card declares, at a start** (`DeclarationCheck`): every contract that a plan runs on a
//! GPU is what the card declares for its kernel, put where its origin says. One plan runs one
//! contract; each refused case differs from the right one in one thing, and the right one is taken
//! beside it.
//!
//! The card is made up: [`Card`] declares a kernel for blocks of 1 to 4,096, one with two buffers,
//! one that counts to 512, a sum over two ranks, the same with a kernel beside it, and one whose
//! text has no launch.
#![allow(
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::each_part::Sequential;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::plugin::kernels::{
    DeclaredKernel, DeclaredOp, KernelDeclarations, NamesKernels, OwnRead, OwnReadWhy, RoleData,
};
use coral_plan_devices::contract_bytes::placed::{OriginData, RolePlace};
use coral_plan_devices::declared::{
    buffers_meet, no_contract, no_origin, not_aligned, not_as_declared, not_made_for, other_card,
    masks_unread, other_meaning, other_ranks, other_target, past_its_buffer, past_its_length,
    past_its_range, read_untold, shows_unread, DeclarationCheck, DeclaredVerdict,
};

/// The kernels of the made-up card.
const ADD: &str = "add";
/// Asks a fact for the value alone.
const ASKING: &str = "asking";
const SUM_OF_TWO: &str = "sum of two";
const BESIDE_A_SUM: &str = "a sum and a kernel";
const NO_LAUNCH: &str = "nothing";
/// It has four bytes of one buffer, and eight of another as scratch.
const TWO_BUFFERS: &str = "two buffers";
/// The same, but it states two bytes of the first, of which it writes four.
const TOLD_SHORT: &str = "two buffers, one told short";
/// It reads one row of four bytes and shows it to one item.
const ONE_ROW: &str = "one row";
/// The same, and it masks the four bytes behind that row.
const MASKS_BEHIND: &str = "one row, and what it masks behind it";
/// The same, but it has two items, each with a row.
const TWO_ITEMS: &str = "one row for two items";
/// Its grid is a live count of 1 to 512.
const COUNTED: &str = "counted";

/// One launch that adds to its scratch, buffer 1: it reads a row there and is stated to write it.
const ADDS: &str = "adds to its scratch";
/// The same, with the read named.
const ADDS_BY_NAME: &str = "adds to its scratch, and says so";

/// The launches of a sum over two ranks, and after them a kernel on each, the first as rank
/// `ranks[0]`: all on `device`.
fn beside_a_sum(device: u64, ranks: [u64; 2]) -> ContractData {
    let on = |rank: u64, comm: Option<u64>| LaunchData {
        comm,
        ..launch(device, None, rank)
    };
    contract_of(vec![
        on(0, Some(0)),
        on(1, Some(0)),
        on(ranks[0], None),
        on(ranks[1], None),
    ])
}

/// A kernel with two buffers: it writes the bytes that the fixture's view names in the first, and
/// is handed the second.
fn two_buffers(device: u64, at: [i64; 2], buffers: [u64; 2]) -> ContractData {
    let mut k = contract(device, None);
    move_all(&mut k, at[0]);
    k.events[0].launches[0].args[1] = ArgData::Ptr {
        buffer: BufferIx(buffers[1]),
        offset: aff(at[1]),
    };
    k.events[0].writes = vec![k.outputs[0].view.clone()];
    k
}

/// A kernel that reads the first row of its scratch and writes it.
fn adds(device: u64) -> ContractData {
    let mut k = two_buffers(device, [0, 0], [0, 1]);
    let e = &mut k.events[0];
    let mut read = rows(0, 1);
    read.cells[0].buffer = BufferIx(1);
    let write = ViewData {
        write_units: read.cells.clone(),
        ..read.clone()
    };
    e.reads.push(read);
    e.writes.push(write);
    k
}

/// Rows `from ..` of four bytes of buffer 0, `n` of them, as a view.
fn rows(from: i64, n: i64) -> ViewData {
    let mut v = contract(0, None).outputs[0].view.clone();
    v.bounds = vec![lin(n)];
    v.write_units = vec![];
    v.cells[0].offset.linear = LinearData {
        constant: 4 * from,
        terms: vec![(4, VarData::Dim(0))],
        stride_terms: vec![],
    };
    v
}

/// A kernel that reads one row and shows `items` of them one each.
fn one_row(device: u64, items: i64) -> ContractData {
    let mut k = contract(device, None);
    k.events[0].reads = vec![rows(0, 1)];
    k.inputs = vec![PortData {
        view: rows(0, items),
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }];
    k
}

/// A kernel whose grid is parameter `n`.
fn counted(device: u64, n: u64) -> ContractData {
    let mut k = contract(device, None);
    let linear = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(n)))],
        stride_terms: vec![],
    };
    k.events[0].launches[0].grid = vec![AffineData {
        linear,
        words: vec![],
    }];
    k
}

thread_local! {
    /// How often this test's thread asked the card.
    static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A fact of its own for each `n`.
fn fact(n: i64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(n),
    }
}

/// `k` whose first event asks the facts `facts`.
fn asking(mut k: ContractData, facts: &[i64]) -> ContractData {
    k.events[0].int_pre = facts.iter().map(|n| fact(*n)).collect();
    k
}

/// A made-up card.
struct Card;

impl KernelDeclarations for Card {
    fn target() -> &'static str {
        GPU
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        ASKED.set(ASKED.get() + 1);
        let first = RoleData {
            bytes: Some(4),
            rank: 0,
            align: 4,
            scratch: false,
        };
        let (mut params, mut roles, mut masked) = (vec![], vec![first], vec![]);
        let (mut for_value, mut own_reads) = (vec![], vec![]);
        let contract = match (name, row, args) {
            (ADD, 0, [block @ 1..=4_096]) => contract_of(vec![LaunchData {
                block: vec![aff(*block)],
                ..launch(0, None, 0)
            }]),
            (ASKING, 0, [block @ 1..=4_096]) => {
                for_value = vec![fact(5)];
                asking(
                    contract_of(vec![LaunchData {
                        block: vec![aff(*block)],
                        ..launch(0, None, 0)
                    }]),
                    &[3, 5],
                )
            }
            (SUM_OF_TWO, 0, []) => contract_of(
                [0, 1]
                    .map(|r| LaunchData {
                        comm: Some(0),
                        ..launch(0, None, r)
                    })
                    .to_vec(),
            ),
            (BESIDE_A_SUM, 0, []) => beside_a_sum(0, [0, 1]),
            (NO_LAUNCH, 0, []) => contract_of(vec![]),
            (TWO_BUFFERS, 0, []) => {
                roles.push(RoleData {
                    bytes: Some(8),
                    align: 8,
                    scratch: true,
                    ..first
                });
                two_buffers(0, [0, 0], [0, 1])
            }
            (ADDS | ADDS_BY_NAME, 0, []) => {
                roles.push(RoleData {
                    bytes: Some(4),
                    scratch: true,
                    ..first
                });
                let k = adds(0);
                if name == ADDS_BY_NAME {
                    own_reads = vec![OwnRead {
                        event: 0,
                        view: k.events[0].reads[0].clone(),
                        why: OwnReadWhy::WrittenInside,
                    }];
                }
                k
            }
            (TOLD_SHORT, 0, []) => {
                roles = vec![
                    RoleData {
                        bytes: Some(2),
                        align: 1,
                        ..first
                    },
                    RoleData {
                        bytes: Some(8),
                        align: 2,
                        ..first
                    },
                ];
                two_buffers(0, [0, 0], [0, 1])
            }
            (ONE_ROW, 0, []) => {
                masked = vec![rows(0, 1)];
                one_row(0, 1)
            }
            (MASKS_BEHIND, 0, []) => {
                masked = vec![rows(1, 1)];
                one_row(0, 1)
            }
            (TWO_ITEMS, 0, []) => one_row(0, 2),
            (COUNTED, 0, []) => {
                params = vec![(1, 512)];
                counted(0, 0)
            }
            _ => return None,
        };
        let ops = vec![DeclaredOp {
            id: "t/add".into(),
            words: vec![Some(1)],
        }];
        Some(DeclaredKernel {
            contract,
            ops,
            codecs: vec![(0, row_of("t/word"))],
            params,
            roles,
            places: vec![],
            masked,
            own_reads,
            for_value,
        })
    }
}

/// A server's library, as far as it names the kernels.
struct Lib;

impl NamesKernels for Lib {
    type Kernels = Card;
}

const GPU: &str = "hip:gfx90a";

/// The launch digest of the fixture's kernel.
const CODE: [u8; 32] = [0xa1; 32];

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

fn row_of(id: &str) -> RegisteredSpec {
    RegisteredSpec {
        id: id.to_string(),
        attributes: vec![1],
    }
}

fn launch(device: u64, peer: Option<u64>, rank: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank,
        device,
        digest: CODE.to_vec(),
        grid: vec![aff(1)],
        block: vec![aff(64)],
        peer,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(0),
                offset: aff(0),
            },
            ArgData::Scalar {
                value: aff(7),
                width: 4,
            },
        ],
        comm: None,
    }
}

fn cell() -> CellData {
    CellData {
        buffer: BufferIx(0),
        offset: aff(0),
        width: 4,
    }
}

/// A contract with the launches `ls`, one body node of op 0, and one output that stores it through
/// codec 0.
fn contract_of(ls: Vec<LaunchData>) -> ContractData {
    let view = ViewData {
        rank: 1,
        bounds: vec![lin(1)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    };
    ContractData {
        events: vec![EventData {
            launches: ls,
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(1),
        inputs: vec![],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![],
            len: aff(1),
        }],
        outputs: vec![OutputData {
            view,
            source: OperandData::Body(0),
            live: vec![],
            pin: None,
        }],
    }
}

fn contract(device: u64, peer: Option<u64>) -> ContractData {
    contract_of(vec![launch(device, peer, 0)])
}

fn unit(c: u64) -> UnitData {
    UnitData {
        contract: ContractIx(c),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// Devices: 0 the host, 1 a `hip:gfx90a` GPU, 2 a `cuda:sm_90` GPU. One plan with one unit of
/// contract 0, `k`, and two buffers of 64 bytes on GPU 1; op specs `ops` and the codec spec
/// `t/word`.
fn dep(k: ContractData, ops: Vec<RegisteredSpec>) -> DeploymentData {
    let dev = |kind: DeviceKindData, ordinal: u64| DeviceData {
        node: 0,
        kind,
        ordinal,
    };
    DeploymentData {
        policy: PolicyData {
            ops,
            codecs: vec![row_of("t/word")],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            dev(DeviceKindData::Host, 0),
            dev(
                DeviceKindData::Device {
                    backend: GPU.to_string(),
                },
                0,
            ),
            dev(
                DeviceKindData::Device {
                    backend: "cuda:sm_90".to_string(),
                },
                0,
            ),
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
        contracts: vec![k],
        plans: vec![PlanData {
            units: vec![unit(0)],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![AllocData {
                    device: 1,
                    tiles: vec![lin(64), lin(64)],
                }],
                buffers: vec![
                    BufferData {
                        alloc: 0,
                        first: 0,
                        count: 1,
                    },
                    BufferData {
                        alloc: 0,
                        first: 1,
                        count: 1,
                    },
                ],
            },
            captured: None,
            hints: vec![],
        }],
    }
}

/// The right plan: blocks of 64 on GPU 1.
fn right() -> DeploymentData {
    dep(contract(1, None), vec![row_of("t/add")])
}

/// Where a contract of [`dep`] comes from: the declaration's ranks are the plan's, and each other
/// number is its own. Each launch of [`Card`] is on the device of rank 0, which is GPU 1.
fn origin(name: &str, args: &[i64]) -> OriginData {
    OriginData {
        name: name.into(),
        variant: 0,
        args: args.to_vec(),
        places: vec![place(0, 0)],
        params: vec![],
        ops: vec![0],
        codecs: vec![(0, 0)],
        cards: vec![(0, 1), (1, 1)],
        values: true,
    }
}

/// Byte `at` of buffer `buffer`.
fn place(buffer: u64, at: i64) -> RolePlace {
    RolePlace {
        buffer: BufferIx(buffer),
        at: lin(at),
    }
}

/// The origin of the right plan's contract.
fn from_add() -> OriginData {
    origin(ADD, &[64])
}

/// What a start says of `d` when its contracts come from `origins`: `None`, it is taken.
fn asked(d: &DeploymentData, origins: &[Option<OriginData>]) -> Option<Refusal> {
    DeclarationCheck::<Lib>::of(d, origins)
        .deployment_verdict(&Sequential, &mut 0)
        .err()
}

/// `r` refuses unit `u` of plan 0, which runs contract `c`, for cause `why`.
fn refused_at(r: Option<Refusal>, why: &str, (u, c): (u64, u64)) {
    let at =
        |s: &Site| (s.plan, s.unit, s.contract) == (Some(0), Some(UnitIx(u)), Some(ContractIx(c)));
    assert!(
        matches!(&r, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause, site, .. }) if *cause == why && at(site)),
        "expected a refusal ({why}) at unit {u}, contract {c}, got {r:?}"
    );
}

/// The same at the only unit.
fn refused_for(r: Option<Refusal>, why: &str) {
    refused_at(r, why, (0, 0));
}

/// The right plan with `change` made to its contract.
fn changed(change: impl FnOnce(&mut ContractData)) -> DeploymentData {
    let mut d = right();
    change(&mut d.contracts[0]);
    d
}

/// Every offset of `k` into its buffer is `by` bytes further on: the pointer, the view's cell and
/// the bytes that it says it writes.
fn move_all(k: &mut ContractData, by: i64) {
    k.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(0),
        offset: aff(by),
    };
    let view = &mut k.outputs[0].view;
    for c in view.cells.iter_mut().chain(&mut view.write_units) {
        c.offset = aff(by);
    }
}

// ---------------------------------------------------------------- Taken
#[test]
fn what_the_card_declares_is_taken() {
    assert_eq!(asked(&right(), &[Some(from_add())]), None);
}

#[test]
fn a_copy_and_host_built_work_need_no_declaration() {
    for k in [contract(1, Some(0)), contract(0, None)] {
        assert_eq!(asked(&dep(k, vec![row_of("t/add")]), &[]), None);
    }
}

/// The plan has the operator, the format and the buffer by other numbers than the declaration, and
/// the place 16 bytes further on: the origin says so, and it is the same kernel.
#[test]
fn a_declared_contract_is_taken_wherever_it_is_put() {
    let mut d = changed(|k| {
        move_all(k, 16);
        k.body[0].op = 1;
        k.outputs[0].view.codec = 1;
    });
    d.policy.ops.insert(0, row_of("t/mul"));
    d.policy.codecs.insert(0, row_of("t/half"));
    let mut o = from_add();
    (o.ops, o.codecs, o.places) = (vec![1], vec![(0, 1)], vec![place(0, 16)]);
    assert_eq!(asked(&d, &[Some(o)]), None);
    refused_for(asked(&d, &[Some(from_add())]), not_as_declared());
}

// ---------------------------------------------------------------- Refused: the origin
#[test]
fn a_contract_from_nowhere_is_refused() {
    for origins in [&[][..], &[None]] {
        refused_for(asked(&right(), origins), no_origin());
    }
}

/// **A kernel is declared for its legal sizes alone**: the largest is taken, one more is refused,
/// and so are a row that there is not and arguments too few or too many. The plan's own contract is
/// each time the one that the kernel would have at that size.
#[test]
fn a_row_or_a_size_that_is_not_declared_is_refused() {
    let at = |block: i64| changed(|k| k.events[0].launches[0].block = vec![aff(block)]);
    for block in [1, 64, 4_096] {
        assert_eq!(
            asked(&at(block), &[Some(origin(ADD, &[block]))]),
            None,
            "{block}"
        );
    }
    for block in [0, 4_097, -1, i64::MAX] {
        refused_for(
            asked(&at(block), &[Some(origin(ADD, &[block]))]),
            not_made_for(),
        );
    }
    for o in [
        OriginData {
            variant: 1,
            ..from_add()
        },
        origin("sub", &[64]),
        origin(ADD, &[]),
        origin(ADD, &[64, 64]),
    ] {
        refused_for(asked(&right(), &[Some(o)]), not_made_for());
    }
}

/// An origin that names another kernel or another size than the contract has helps nobody: the
/// contract is compared with what it names.
#[test]
fn an_origin_of_another_contract_is_refused() {
    for o in [origin(ADD, &[65]), origin(SUM_OF_TWO, &[])] {
        refused_for(asked(&right(), &[Some(o)]), not_as_declared());
    }
}

/// A change of an origin.
type Bend = fn(&mut OriginData);

/// An origin whose tables are too short or too long, or that names a number or a place that the
/// contract does not have, is refused for the first thing that does not fit.
#[test]
fn a_broken_origin_is_refused() {
    let changes: [(Bend, &str); 11] = [
        (|o| o.places.clear(), not_as_declared()),
        (|o| o.places = vec![place(1, 0)], not_as_declared()),
        (|o| o.places = vec![place(0, 4)], not_as_declared()),
        (|o| o.places = vec![place(0, i64::MIN)], not_as_declared()),
        (|o| o.cards.clear(), not_as_declared()),
        (|o| o.cards[0] = (0, 2), not_as_declared()),
        (|o| o.ops.clear(), not_as_declared()),
        (|o| o.ops.push(0), other_meaning()),
        (|o| o.codecs.clear(), not_as_declared()),
        (|o| o.codecs.push((5, 0)), other_meaning()),
        (|o| o.params.push(ParamIx(0)), past_its_range()),
    ];
    for (i, (change, why)) in changes.into_iter().enumerate() {
        let mut o = from_add();
        change(&mut o);
        let r = asked(&right(), &[Some(o)]);
        assert!(r.is_some(), "change {i} is taken");
        refused_for(r, why);
    }
}

/// **A contract that names no value is taken only if the origin says so and it has the declared
/// calls**, as the plans of a proposer have; one that keeps a value or changes a call is refused.
#[test]
fn a_contract_without_values_has_the_declared_calls() {
    let mute = || {
        [Some(OriginData {
            values: false,
            ..from_add()
        })]
    };
    let silent = changed(|k| (k.items, k.body, k.outputs) = (aff(1), vec![], vec![]));
    assert_eq!(asked(&silent, &mute()), None);
    refused_for(asked(&silent, &[Some(from_add())]), not_as_declared());
    refused_for(asked(&right(), &mute()), not_as_declared());
    let mut other = silent;
    other.contracts[0].events[0].launches[0].block = vec![aff(65)];
    refused_for(asked(&other, &mute()), not_as_declared());
}

/// **What a launch asks for the value alone is asked where a value is stated, and only there**: the
/// kernel asks the facts 3 and 5, the second for the value alone. A plan that states values asks
/// both; one that states none asks the first alone. All else is refused.
#[test]
fn a_fact_for_the_value_is_asked_with_a_value_and_only_then() {
    let start = |values: bool, facts: &[i64]| {
        let d = changed(|k| {
            k.events[0].int_pre = facts.iter().map(|n| fact(*n)).collect();
            if !values {
                (k.items, k.body, k.outputs) = (aff(1), vec![], vec![]);
            }
        });
        let of = OriginData {
            name: ASKING.into(),
            values,
            ..from_add()
        };
        asked(&d, &[Some(of)])
    };
    assert_eq!(start(true, &[3, 5]), None);
    assert_eq!(start(false, &[3]), None);
    for (values, facts, what) in [
        (true, &[3][..], "a value without the fact for it"),
        (true, &[5], "a value without the other fact"),
        (false, &[3, 5], "no value, and the fact for it"),
        (false, &[], "no value, and no fact at all"),
        (
            false,
            &[5],
            "no value, and the fact for it in the other's place",
        ),
        (false, &[3, 3], "no value, and one fact twice"),
    ] {
        let r = start(values, facts);
        assert!(r.is_some(), "taken: {what}");
        refused_for(r, not_as_declared());
    }
}

// ---------------------------------------------------------------- Refused: the contract
/// **The whole contract is compared**: each of these differs from the declared one in one thing.
#[test]
fn a_contract_one_thing_off_is_refused() {
    let own = |change: fn(&mut LaunchData)| changed(|k| change(&mut k.events[0].launches[0]));
    let others = [
        ("the code", own(|l| l.digest = vec![0xa2; 32])),
        ("the grid", own(|l| l.grid = vec![aff(2)])),
        ("the block", own(|l| l.block = vec![aff(65)])),
        (
            "an argument",
            own(|l| {
                l.args[1] = ArgData::Scalar {
                    value: aff(8),
                    width: 4,
                }
            }),
        ),
        (
            "an argument's width",
            own(|l| {
                l.args[1] = ArgData::Scalar {
                    value: aff(7),
                    width: 8,
                }
            }),
        ),
        (
            "one argument more",
            own(|l| {
                l.args.push(ArgData::Scalar {
                    value: aff(7),
                    width: 4,
                })
            }),
        ),
        ("two arguments exchanged", own(|l| l.args.swap(0, 1))),
        (
            "the pointer alone",
            own(|l| {
                l.args[0] = ArgData::Ptr {
                    buffer: BufferIx(0),
                    offset: aff(4),
                }
            }),
        ),
        (
            "the pointer's buffer",
            own(|l| {
                l.args[0] = ArgData::Ptr {
                    buffer: BufferIx(1),
                    offset: aff(0),
                }
            }),
        ),
        ("a communicator", own(|l| l.comm = Some(0))),
        (
            "one launch more",
            changed(|k| k.events[0].launches.push(launch(1, None, 0))),
        ),
        (
            "the view's place alone",
            changed(|k| k.outputs[0].view.cells[0].offset = aff(4)),
        ),
        (
            "what the view says it writes",
            changed(|k| k.outputs[0].view.write_units[0].width = 8),
        ),
        ("its rows", changed(|k| k.items = aff(2))),
        (
            "a fact that the kernel does not ask",
            changed(|k| {
                k.events[0].int_pre.push(AssertData::AllHold {
                    rank: 0,
                    bounds: vec![],
                    guards: vec![],
                    conclusion: aff(0),
                });
            }),
        ),
    ];
    for (what, d) in others {
        let r = asked(&d, &[Some(from_add())]);
        assert!(r.is_some(), "{what} may change");
        refused_for(r, not_as_declared());
    }
}

/// **A pointer, its view and its place move together or not at all**: with all of them 4 bytes
/// further on the contract is the declared one put there; with the pointer or the view left after
/// it is refused, wherever the origin says that the buffer begins.
#[test]
fn a_pointer_does_not_move_without_its_view() {
    let at = |at: i64| {
        [Some(OriginData {
            places: vec![place(0, at)],
            ..from_add()
        })]
    };
    let whole = changed(|k| move_all(k, 4));
    assert_eq!(asked(&whole, &at(4)), None);
    let (mut pointer, mut view) = (whole.clone(), whole);
    pointer.contracts[0].events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(0),
        offset: aff(0),
    };
    view.contracts[0].outputs[0].view.cells[0].offset = aff(0);
    for d in [pointer, view] {
        for byte in [0, 4] {
            refused_for(asked(&d, &at(byte)), not_as_declared());
        }
    }
}

/// A change of the plan's tables.
type Change = fn(&mut PolicyData, RegisteredSpec);

/// The operator's and the format's words are the declaration's, by the plan's own tables; a number
/// past a table names nothing.
#[test]
fn another_operator_or_format_is_refused() {
    let words = |id: &str| RegisteredSpec {
        id: id.into(),
        attributes: vec![2],
    };
    let with = |change: Change, r: RegisteredSpec| {
        let mut d = right();
        change(&mut d.policy, r);
        d
    };
    let (op, codec): (Change, Change) = (|p, r| p.ops[0] = r, |p, r| p.codecs[0] = r);
    let mut none = right();
    none.policy.ops.clear();
    for d in [
        with(op, words("t/add")),
        with(op, row_of("t/mul")),
        with(codec, words("t/word")),
        with(codec, row_of("t/half")),
        none,
    ] {
        refused_for(asked(&d, &[Some(from_add())]), other_meaning());
    }
}

/// A contract that runs on another card than the one whose kernels are asked, though the origin
/// names that device.
#[test]
fn another_card_is_refused() {
    let mut o = from_add();
    o.cards = vec![(0, 2)];
    refused_for(
        asked(&dep(contract(2, None), vec![row_of("t/add")]), &[Some(o)]),
        other_target(),
    );
}

/// **A contract without a launch is not declared**, though the card's text would give it: there is
/// no kernel of which it speaks.
#[test]
fn a_contract_with_no_launch_is_refused() {
    let d = dep(contract_of(vec![]), vec![row_of("t/add")]);
    refused_for(asked(&d, &[Some(origin(NO_LAUNCH, &[]))]), other_target());
}

#[test]
fn a_copy_launch_beside_a_kernel_launch_needs_a_declaration() {
    let d = dep(
        contract_of(vec![launch(1, Some(0), 0), launch(1, None, 0)]),
        vec![row_of("t/add")],
    );
    refused_for(asked(&d, &[]), no_origin());
    refused_for(asked(&d, &[Some(from_add())]), not_as_declared());
}

#[test]
fn a_unit_that_names_no_contract_is_refused() {
    let mut d = right();
    d.plans[0].units[0].contract = ContractIx(1);
    refused_at(asked(&d, &[Some(from_add())]), no_contract(), (0, 1));
}

/// The second contract is asked as the first is, with the origin at its own number.
#[test]
fn every_contract_is_asked() {
    let mut d = right();
    let mut other = d.contracts[0].clone();
    other.events[0].launches[0].block = vec![aff(128)];
    d.contracts.push(other);
    d.plans[0].units.push(unit(1));
    assert_eq!(
        asked(&d, &[Some(from_add()), Some(origin(ADD, &[128]))]),
        None
    );
    refused_at(asked(&d, &[Some(from_add())]), no_origin(), (1, 1));
    refused_at(
        asked(&d, &[Some(from_add()), Some(from_add())]),
        not_as_declared(),
        (1, 1),
    );
}

// ---------------------------------------------------------------- Ranks
/// The sum over two ranks, launch `i` as rank `ranks[i]` on communicator `comms[i]`.
fn sum(ranks: [u64; 2], comms: [u64; 2]) -> DeploymentData {
    let on = |i: usize| LaunchData {
        comm: Some(comms[i]),
        ..launch(1, None, ranks[i])
    };
    dep(contract_of(vec![on(0), on(1)]), vec![row_of("t/add")])
}

/// A collective's two launches keep their ranks, and are of one communicator.
#[test]
fn a_collective_keeps_its_ranks_and_its_communicator() {
    let asks = |d: &DeploymentData| asked(d, &[Some(origin(SUM_OF_TWO, &[]))]);
    assert_eq!(asks(&sum([0, 1], [0, 0])), None);
    for d in [
        sum([1, 0], [0, 0]),
        sum([0, 0], [0, 0]),
        sum([0, 1], [0, 1]),
    ] {
        refused_for(asks(&d), not_as_declared());
    }
}

/// A kernel beside a collective on each rank keeps its rank too: with the two kernels on the other
/// ranks it is another contract.
#[test]
fn a_kernel_beside_a_collective_keeps_its_rank() {
    let asks = |ranks: [u64; 2]| {
        asked(
            &dep(beside_a_sum(1, ranks), vec![row_of("t/add")]),
            &[Some(origin(BESIDE_A_SUM, &[]))],
        )
    };
    assert_eq!(asks([0, 1]), None);
    refused_for(asks([1, 0]), not_as_declared());
}

/// **The origin cannot give a collective's ranks other names**: which half of the result a rank has
/// hangs on its number. A kernel that joins nobody may run as any rank.
#[test]
fn a_collectives_ranks_are_not_renamed() {
    let turned = |o: OriginData| {
        [Some(OriginData {
            cards: vec![(1, 1), (0, 1)],
            ..o
        })]
    };
    refused_for(
        asked(&sum([1, 0], [0, 0]), &turned(origin(SUM_OF_TWO, &[]))),
        other_ranks(),
    );
    let alone = changed(|k| k.events[0].launches[0].rank = 1);
    assert_eq!(asked(&alone, &turned(from_add())), None);
}

// ---------------------------------------------------------------- Where the buffers lie, and how
// much a plan serves
/// **Two buffers of one call do not meet**: in two buffers of the plan, or in one after each other,
/// they are taken; a byte in common is refused, though the contract is the declared one put there.
#[test]
fn two_buffers_that_meet_are_refused() {
    let asks = |at: [i64; 2], buffers: [u64; 2]| {
        let d = dep(two_buffers(1, at, buffers), vec![row_of("t/add")]);
        let places = vec![place(0, at[0]), place(buffers[1], at[1])];
        asked(
            &d,
            &[Some(OriginData {
                places,
                ..origin(TWO_BUFFERS, &[])
            })],
        )
    };
    for (at, buffers) in [
        ([0, 0], [0, 1]),
        ([0, 8], [0, 0]),
        ([4, 8], [0, 0]),
        ([8, 0], [0, 0]),
    ] {
        assert_eq!(asks(at, buffers), None, "{at:?} in {buffers:?}");
    }
    for at in [[0, 0], [4, 0], [8, 8], [12, 8]] {
        refused_for(asks(at, [0, 0]), buffers_meet());
    }
}

/// **A declaration that states too short a length tells its buffers apart by it in vain**: the
/// kernel writes four bytes and says two, so in one buffer of the plan the second may lie on what
/// the first writes, and the plan's own bounds see nothing. It is refused wherever the plan puts
/// it, also where the two lie apart.
#[test]
fn a_kernel_that_writes_past_its_stated_length_is_refused() {
    for (second, buffers) in [(2, [0, 0]), (8, [0, 0]), (0, [0, 1])] {
        let d = dep(two_buffers(1, [0, second], buffers), vec![row_of("t/add")]);
        let places = vec![place(0, 0), place(buffers[1], second)];
        refused_for(
            asked(
                &d,
                &[Some(OriginData {
                    places,
                    ..origin(TOLD_SHORT, &[])
                })],
            ),
            past_its_length(),
        );
    }
}

/// **A declaration that masks a byte that no event of it reads, or shows an item a row that none
/// does, is refused**, though the plan's contract is the declared one. The honest one beside it is
/// taken.
#[test]
fn a_kernel_that_masks_or_shows_what_it_does_not_read_is_refused() {
    let asks = |name: &str, items| {
        let d = dep(one_row(1, items), vec![row_of("t/add")]);
        asked(
            &d,
            &[Some(OriginData {
                places: vec![place(0, 0)],
                ..origin(name, &[])
            })],
        )
    };
    assert_eq!(asks(ONE_ROW, 1), None);
    refused_for(asks(MASKS_BEHIND, 1), masks_unread());
    refused_for(asks(TWO_ITEMS, 2), shows_unread());
}

/// **A kernel that adds to its scratch is refused by its own declaration**, with the launch and the
/// buffer, unless the declaration names the read. Another unit that writes the buffer first excuses
/// it not.
#[test]
fn a_kernel_that_adds_to_its_scratch_is_refused_whoever_writes_it_first() {
    let asks = |name: &str, filled_first: bool| {
        let mut d = dep(adds(1), vec![row_of("t/add")]);
        let mut origins = vec![Some(OriginData {
            places: vec![place(0, 0), place(1, 0)],
            ..origin(name, &[])
        })];
        if filled_first {
            // A copy from the host into the scratch, in front of the kernel.
            let mut copy = contract(1, Some(0));
            copy.events[0].writes = vec![adds(1).events[0].writes[1].clone()];
            d.contracts.push(copy);
            d.plans[0].units.insert(0, unit(1));
            origins.push(None);
        }
        asked(&d, &origins)
    };
    for filled_first in [false, true] {
        assert_eq!(asks(ADDS_BY_NAME, filled_first), None);
        let Some(Refusal::Failed {
            rule,
            cause,
            site,
            values,
        }) = asks(ADDS, filled_first)
        else {
            panic!("it was taken")
        };
        assert!(matches!(rule, Rule::KernelDeclared));
        assert_eq!((cause, site.contract), (read_untold(), Some(ContractIx(0))));
        assert_eq!(values, [0, 1], "the launch and the buffer");
    }
}

/// The kernel with two buffers, the second from byte `second` of the plan's buffer 1, which has 64.
fn second_from(second: i64) -> Option<Refusal> {
    let d = dep(two_buffers(1, [0, second], [0, 1]), vec![row_of("t/add")]);
    asked(
        &d,
        &[Some(OriginData {
            places: vec![place(0, 0), place(1, second)],
            ..origin(TWO_BUFFERS, &[])
        })],
    )
}

/// A buffer begins at a byte that its alignment divides.
#[test]
fn a_buffer_off_its_alignment_is_refused() {
    assert_eq!(second_from(16), None);
    for second in [4, 1, 17] {
        refused_for(second_from(second), not_aligned());
    }
}

/// A buffer of the kernel lies inside the plan's: up to its last byte it is taken, and past it or
/// in front of it refused.
#[test]
fn a_buffer_past_the_plans_is_refused() {
    for second in [0, 56] {
        assert_eq!(second_from(second), None, "from byte {second}");
    }
    for second in [64, -8] {
        refused_for(second_from(second), past_its_buffer());
    }
}

/// **A buffer lies on the card on which its launch runs**, by the memory that the plan's frame
/// gives it: in memory of its own there it is taken, and in the other card's or the host's refused,
/// though contract and origin agree.
#[test]
fn a_buffer_on_another_card_is_refused() {
    let on = |device: u64| {
        let mut d = dep(two_buffers(1, [0, 0], [0, 1]), vec![row_of("t/add")]);
        let frame = &mut d.plans[0].frame;
        frame.allocs.push(AllocData {
            device,
            tiles: vec![lin(64)],
        });
        frame.buffers[1] = BufferData {
            alloc: 1,
            first: 0,
            count: 1,
        };
        asked(
            &d,
            &[Some(OriginData {
                places: vec![place(0, 0), place(1, 0)],
                ..origin(TWO_BUFFERS, &[])
            })],
        )
    };
    assert_eq!(on(1), None);
    for device in [0, 2] {
        refused_for(on(device), other_card());
    }
}

/// [`counted`] by the plans' parameter 2, which plan `i` serves from `served[i].0` to
/// `served[i].1`.
fn serves(served: &[(i64, i64)]) -> DeploymentData {
    let mut d = dep(counted(1, 2), vec![row_of("t/add")]);
    let plan = d.plans.remove(0);
    d.plans = served.iter().map(|_| plan.clone()).collect();
    for (p, range) in d.plans.iter_mut().zip(served) {
        p.frame.params = vec![(1, 1), (0, 9_999), *range];
    }
    d
}

/// **A plan serves a kernel within its legal range and no further**: at the largest value it is
/// taken; one more, or one less than the least, is refused, in whichever plan it stands. The
/// parameter that is asked is the one that the contract names, not another with a fitting range.
#[test]
fn a_size_past_the_legal_range_is_refused() {
    let by = |param: u64| {
        [Some(OriginData {
            params: vec![ParamIx(param)],
            ..origin(COUNTED, &[])
        })]
    };
    for range in [(1, 512), (1, 1), (512, 512)] {
        assert_eq!(asked(&serves(&[range]), &by(2)), None, "{range:?}");
    }
    for range in [(1, 513), (0, 512), (-1, 1), (513, 513), (1, i64::MAX)] {
        refused_for(asked(&serves(&[range]), &by(2)), past_its_range());
    }
    for (served, at) in [([(1, 64), (1, 513)], 1), ([(1, 513), (1, 64)], 0)] {
        let r = asked(&serves(&served), &by(2));
        assert!(
            matches!(&r, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause, site, .. }) if *cause == past_its_range() && site.plan == Some(at)),
            "{served:?}: {r:?}"
        );
    }
    for param in [0, 9] {
        refused_for(asked(&serves(&[(1, 513)]), &by(param)), not_as_declared());
    }
}

// ---------------------------------------------------------------- One contract, and the cost
/// **One contract's answer**, as a report of a start asks it.
#[test]
fn a_contracts_verdict_says_why() {
    let copy = dep(contract(1, Some(0)), vec![row_of("t/add")]);
    let of = |d: &DeploymentData, o: &[Option<OriginData>], p, c| {
        DeclarationCheck::<Lib>::of(d, o).contract_verdict(PlanIx(p), ContractIx(c))
    };
    let says = |d: &DeploymentData, o: &[Option<OriginData>], c| of(d, o, 0, c);
    assert_eq!(says(&copy, &[], 0), DeclaredVerdict::NeedsNone);
    assert_eq!(says(&right(), &[], 0), DeclaredVerdict::Lacks(no_origin()));
    assert_eq!(
        says(&right(), &[Some(from_add())], 0),
        DeclaredVerdict::Declared
    );
    for c in [1, u64::MAX] {
        assert_eq!(
            says(&right(), &[Some(from_add())], c),
            DeclaredVerdict::NotThere
        );
        assert_eq!(
            of(&right(), &[Some(from_add())], c, 0),
            DeclaredVerdict::NotThere
        );
    }
}

/// **A later layer is held to its own contract, though the card's answer is shared**: each layer
/// has a contract of its own, all of one kernel at one size, and one plan each time differs in the
/// last layer alone.
#[test]
fn a_later_layer_is_asked_for_itself() {
    const LAYERS: u64 = 4;
    let last = (LAYERS - 1, LAYERS - 1);
    let layers = |k: ContractData, change: &dyn Fn(&mut ContractData)| {
        let mut d = dep(k.clone(), vec![row_of("t/add")]);
        d.contracts = vec![k; LAYERS as usize];
        change(&mut d.contracts[LAYERS as usize - 1]);
        d.plans[0].units = (0..LAYERS).map(unit).collect();
        d
    };
    let all = |o: &dyn Fn() -> OriginData| (0..LAYERS).map(|_| Some(o())).collect::<Vec<_>>();
    let asks_once = |d: &DeploymentData, origins: &[Option<OriginData>]| {
        ASKED.set(0);
        let said = asked(d, origins);
        (said, ASKED.get())
    };
    let named = || OriginData {
        places: vec![place(0, 0), place(1, 0)],
        ..origin(ADDS_BY_NAME, &[])
    };
    let right = layers(adds(1), &|_| ());
    assert_eq!(asks_once(&right, &all(&named)), (None, 1));
    // The last layer reads four bytes more, which nobody wrote.
    let more = layers(adds(1), &|k| {
        let mut again = k.events[0].reads[0].clone();
        again.cells[0].offset.linear.constant += 4;
        k.events[0].reads.push(again);
    });
    let (said, times) = asks_once(&more, &all(&named));
    refused_at(said, not_as_declared(), last);
    assert_eq!(times, 1);
    // Its contract is right, and it is that of a kernel which does not say why it reads there.
    let mut origins = all(&named);
    if let Some(Some(o)) = origins.last_mut() {
        o.name = ADDS.into();
    }
    let (said, times) = asks_once(&right, &origins);
    refused_at(said, read_untold(), last);
    assert_eq!(times, 2);
    // The last layer goes by another parameter, which the plan serves past the legal range.
    let counts = |by: u64| {
        let mut d = layers(counted(1, 0), &|k| *k = counted(1, by));
        d.plans[0].frame.params = vec![(1, 512), (1, 513), (1, 64)];
        let of = |p| OriginData {
            params: vec![ParamIx(p)],
            ..origin(COUNTED, &[])
        };
        let mut origins = all(&|| of(0));
        origins[LAYERS as usize - 1] = Some(of(by));
        asks_once(&d, &origins)
    };
    assert_eq!(counts(2), (None, 1));
    let (said, times) = counts(1);
    refused_at(said, past_its_range(), last);
    assert_eq!(times, 1);
}

/// A unit more costs one step: a contract that many units run is compared once.
#[test]
fn a_shared_contract_is_compared_once() {
    let steps_for = |units: usize| {
        let mut d = right();
        (1..units).for_each(|_| d.plans[0].units.push(unit(0)));
        let mut steps = 0;
        assert!(DeclarationCheck::<Lib>::of(&d, &[Some(from_add())])
            .deployment_verdict(&Sequential, &mut steps)
            .is_ok());
        steps
    };
    assert_eq!(steps_for(10_000) - steps_for(100), 9_900);
}

/// **A plan asks the card each different question once**, however many of its contracts have it,
/// and a contract gets the answer to its own question and to no other. Planted: a contract whose
/// origin says another size than the one that it was made at is refused beside one that is right,
/// whichever of the two asks first.
#[test]
fn a_question_is_asked_once() {
    let made = |block: i64| {
        contract_of(vec![LaunchData {
            block: vec![aff(block)],
            ..launch(1, None, 0)
        }])
    };
    let of = |blocks: &[i64], says: &[i64]| {
        let mut d = right();
        d.contracts = blocks.iter().map(|b| made(*b)).collect();
        d.plans[0].units = (0..blocks.len() as u64).map(unit).collect();
        let origins: Vec<_> = says.iter().map(|b| Some(origin(ADD, &[*b]))).collect();
        ASKED.set(0);
        let said = asked(&d, &origins);
        (said, ASKED.get())
    };
    assert_eq!(of(&[64], &[64]), (None, 1));
    assert_eq!(
        of(&[64, 128, 64, 64, 128], &[64, 128, 64, 64, 128]),
        (None, 2)
    );
    refused_at(of(&[64, 64], &[64, 128]).0, not_as_declared(), (1, 1));
    refused_at(of(&[128, 64], &[64, 64]).0, not_as_declared(), (0, 0));
    // A size that the kernel is not made for has an answer too: that there is none.
    let (said, times) = of(&[64, 64], &[0, 0]);
    refused_at(said, not_made_for(), (0, 0));
    assert_eq!(times, 1);
}
