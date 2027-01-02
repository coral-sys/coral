//! What the start reads off the plans, and that it refuses uses that do not fit them. The plans
//! here are made up, with one store of pages: the load, a plan of steps, one that writes the block
//! table, one that brings a page back, and one that runs after the steps.
use super::*;
use coral_plan_schema::data::{
    AffineWire, AllocWire, AssertWire, BindingWire, BufferWire, CellWire, ContractWire, DeviceWire,
    EventWire, FrameWire, GraphWire, HistoryWire, NodeIdWire, PolicyWire, TargetWire, UnitWire,
    ViewWire,
};
use coral_plan_schema::ids::{ContractIxWire, NodeIxWire, StreamIxWire};
use coral_plan_schema::planned::{PlannedBuffer, StepLimits};
use coral_plan_schema::token_step::{ProposingPlanLayout, PassLayout, TokenRule};

/// The buffers of every plan here: the pages, the block table, and host memory for a page.
const PAGES: u64 = 0;
const TABLE: u64 = 1;
const HOST: u64 = 2;
/// The plans.
const LOAD: usize = 0;
const STEPS: usize = 1;
const TABLE_WRITER: usize = 2;
const RESTORES: usize = 3;
const AFTER: usize = 4;

fn number(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn affine(constant: i64) -> AffineWire {
    AffineWire {
        linear: number(constant),
        words: vec![],
    }
}

/// One cell in `buffer`.
fn view(buffer: u64) -> ViewWire {
    ViewWire {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(buffer),
            offset: affine(0),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    }
}

/// A value lies in `buffer`.
fn lies(buffer: u64) -> AssertWire {
    let node = NodeIdWire {
        base: NodeIxWire(0),
        sub: 0,
    };
    AssertWire::Stores {
        view: view(buffer),
        target: TargetWire {
            node,
            group: affine(0),
            index: affine(0),
            element: affine(0),
            pin: None,
        },
    }
}

/// A contract whose one event writes `buffer`.
fn writes(buffer: u64) -> ContractWire {
    ContractWire {
        inputs: vec![],
        outputs: vec![],
        body: vec![],
        items: affine(1),
        events: vec![EventWire {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![view(buffer)],
            int_pre: vec![],
            int_post: vec![],
        }],
    }
}

fn deployment() -> DeploymentWire {
    let written = [None, None, Some(TABLE), Some(PAGES), None];
    let plan = |contract: Option<u64>| PlanWire {
        units: contract
            .into_iter()
            .map(|c| UnitWire {
                contract: ContractIxWire(c),
                int_srcs: vec![],
                binding: BindingWire {
                    body_nodes: vec![],
                    item_group: affine(0),
                    item_index: affine(0),
                    inputs: vec![],
                    outputs: vec![],
                },
                stream: StreamIxWire(0),
                waits: vec![],
            })
            .collect(),
        streams: 1,
        entry: vec![lies(PAGES)],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameWire {
            params: vec![],
            allocs: [(1, 6 * 100), (1, 32), (0, 100)]
                .map(|(device, bytes)| AllocWire {
                    device,
                    tiles: vec![number(bytes)],
                })
                .to_vec(),
            buffers: (0..3)
                .map(|alloc| BufferWire {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    };
    let device = |kind| DeviceWire {
        node: 0,
        kind,
        ordinal: 0,
    };
    DeploymentWire {
        policy: PolicyWire {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindWire::Host),
            device(DeviceKindWire::Device {
                backend: "toy".into(),
            }),
        ],
        reference_graph: GraphWire {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            hist: HistoryWire {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![writes(TABLE), writes(PAGES)],
        plans: written
            .map(|w| plan(w.map(|b| u64::from(b == PAGES))))
            .to_vec(),
    }
}

fn uses() -> PlanUses {
    let steps = PlanPurpose::Steps(StepLimits {
        requests: 4,
        steps: 32,
        takes_silent_steps: true,
        proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    let buffer = |buffer, name: &str, holds| PlannedBuffer {
        buffer: BufferIxWire(buffer),
        name: name.into(),
        holds,
        read_later: false,
    };
    let of = |purpose| PlanUse {
        purpose,
        buffers: vec![
            buffer(PAGES, "pages", BufferContent::Pages(7)),
            buffer(TABLE, "table", BufferContent::BlockTable(7)),
        ],
    };
    let mut plans = [
        PlanPurpose::BetweenSteps,
        steps,
        PlanPurpose::BetweenSteps,
        PlanPurpose::BetweenSteps,
        PlanPurpose::RunsAfter(STEPS as u64),
    ]
    .map(of)
    .to_vec();
    plans[RESTORES]
        .buffers
        .push(buffer(HOST, "host", BufferContent::HostCache));
    PlanUses {
        load_plan: LOAD as u64,
        plans,
        stores: vec![PagedStore {
            store: 7,
            table: "blocks".into(),
            table_bytes: 32,
            units: 6,
            reserved_pages: 0,
            cells: 16,
            unit_bytes: 100,
            back: None,
            pass_rows: false,
        }],
        store_of: vec![0],
        proposing: Some(vec![ProposingPlanLayout {
            plan: AFTER as u64,
            has_pick_table: true,
            passes: vec![PassLayout {
                tokens: TokenRule::Every,
                token: None,
                place: None,
                settings: None,
                proposed_tokens: None,
                reach: None,
                ahead: 0,
            }],
            tables: vec![],
        }]),
    }
}

#[test]
fn what_the_plans_say_is_read_off_them() {
    let (d, u) = (deployment(), uses());
    assert_eq!(check_uses(&d, &u), Ok(()));
    assert_eq!(table_writers(&d, &u, &u.stores[0]), [TABLE_WRITER as u64]);
    assert_eq!(
        restored_bytes(&d, &u, |h| h == BufferContent::Pages(7)),
        100
    );
    assert_eq!(restored_bytes(&d, &u, |h| h == BufferContent::States(0)), 0);
    let sized: Vec<_> = (0..5).map(|q| step_size(&u.plans, q)).collect();
    let four = Some((4, 32));
    assert_eq!(sized, [None, four, None, None, four]);
    let taken: Vec<_> = sizes(&u).iter().map(Option::is_some).collect();
    assert_eq!(taken, [false, true, false, false, false]);
}

/// Each fault that a builder's word can have, and the reason that the start gives. None is a panic.
#[test]
fn uses_that_do_not_fit_the_plans_are_refused() {
    let said = |change: &dyn Fn(&mut DeploymentWire, &mut PlanUses)| {
        let (mut d, mut u) = (deployment(), uses());
        change(&mut d, &mut u);
        check_uses(&d, &u).expect_err("a refusal")
    };
    let after = |q: u64| said(&|_, u| u.plans[AFTER].purpose = PlanPurpose::RunsAfter(q));
    assert_eq!(after(4), "plan 4 is to run after itself");
    let no_steps = |q| format!("plan 4 is to run after plan {q}, which is no plan that runs steps");
    assert_eq!(after(99), no_steps(99));
    assert_eq!(after(u64::MAX), no_steps(u64::MAX));
    assert_eq!(after(2), no_steps(2));
    assert_eq!(
        said(&|d, _| d.contracts[0] = writes(HOST)),
        "the builder made no plan that writes the block table \"blocks\""
    );
    assert_eq!(
        said(&|_, u| u.stores[0].store = 8),
        "buffer 0 of plan 0 holds pages of store 7, which the builder does not count"
    );
    assert!(said(&|_, u| u.stores[0].units = 5).contains("have 500 bytes on a GPU"));
    assert!(said(&|_, u| u.stores[0].units = 7).contains("and 600 on device 1 in plan 1"));
    assert!(said(&|_, u| u.stores[0].table_bytes = 36).contains("has 36 bytes"));
    assert_eq!(
        said(&|d, _| d.plans[STEPS].entry.push(lies(3))),
        "plan 1 finds something in buffer 3 at its start, and the plan has no such buffer"
    );
    assert_eq!(
        said(&|_, u| drop(u.plans[STEPS].buffers.remove(0))),
        "plan 1 finds something in buffer 0 at its start, and the builder does not say what"
    );
    assert!(
        said(&|_, u| u.plans[LOAD].buffers[0].buffer = BufferIxWire(9))
            .starts_with("plan 0 has no buffer 9")
    );
    assert!(said(&|_, u| u.load_plan = 1).starts_with("plan 1 is to load the weights"));
    assert!(said(&|_, u| u.load_plan = u64::MAX).contains("is to load the weights"));
    assert!(said(&|_, u| drop(u.plans.pop())).starts_with("the builder made 5 plans"));
    assert!(said(&|_, u| u.proposing = None).starts_with("plans [4] run after another"));
    assert!(said(&|_, u| u.proposing = Some(vec![])).ends_with("and names none"));
}

/// Which plans have a line in the digest of the step plans: those that [`step_size`] knows, and a
/// plan that computes an auxiliary input, if it is captured. A captured plan that runs between
/// steps has none, and the digest refuses it.
#[test]
fn a_captured_plan_that_makes_an_auxiliary_input_has_a_line() {
    let line = |purpose: Option<PlanPurpose>, captured: bool| {
        let (mut d, mut u) = (deployment(), uses());
        d.plans[RESTORES].captured = captured.then(Vec::new);
        if let Some(purpose) = purpose {
            u.plans[RESTORES].purpose = purpose;
        }
        let all = d.plans.iter().enumerate();
        let sizes: Vec<_> = all.map(|(q, p)| line_size(p, &u.plans, q)).collect();
        let others = [sizes[LOAD], sizes[STEPS], sizes[TABLE_WRITER], sizes[AFTER]];
        assert_eq!(others, [None, Some((4, 32)), None, Some((4, 32))]);
        let said = coral_plan_schema::steps::set_line(&d, &sizes, |_| [7; 32]);
        (sizes[RESTORES], said.map(|l| l.contains(" 1x1")))
    };
    let makes = || Some(PlanPurpose::MakesAuxiliaryInput);
    assert_eq!(line(makes(), true), (Some((1, 1)), Ok(true)));
    assert_eq!(line(makes(), false), (None, Ok(false)));
    assert_eq!(line(None, false), (None, Ok(false)));
    let no = "plan 3 is captured, and is not said to run a step".to_string();
    assert_eq!(line(None, true), (None, Err(no)));
}
