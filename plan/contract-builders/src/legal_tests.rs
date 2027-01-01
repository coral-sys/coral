//! What a count's range hangs on: each place of a contract where something may go by a count, one
//! at a time.
use super::*;
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;

/// The parameter that is asked for.
const N: u64 = 3;

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The parameter itself.
fn param() -> LinearData {
    LinearData {
        terms: vec![(1, VarData::Param(ParamIx(N)))],
        ..number(0)
    }
}

/// A coordinate times the parameter.
fn stride() -> LinearData {
    LinearData {
        stride_terms: vec![(0, N)],
        ..number(0)
    }
}

fn alone(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn view(at: LinearData) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![number(1)],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(0),
            offset: alone(at),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    }
}

fn target(group: LinearData, pin: Option<PinData>) -> TargetData {
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    TargetData {
        node,
        group: alone(group),
        index: alone(number(0)),
        element: alone(number(0)),
        pin,
    }
}

fn holds(conclusion: LinearData) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: alone(conclusion),
    }
}

/// A contract of one event without a launch, which asks `pre` and leaves `post`.
fn contract(pre: Vec<AssertData>, post: Vec<AssertData>) -> ContractData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: pre,
        int_post: post,
    };
    ContractData {
        events: vec![event],
        items: alone(number(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

#[test]
fn a_parameter_that_something_goes_by_is_found_in_each_place() {
    let bare = || contract(vec![], vec![]);
    assert!(!bare().is_by(N));
    let carry = || OperandData::Carry {
        init: 0,
        body: 0,
        cont: alone(param()),
    };
    let extended = OperandData::Extended {
        init: 0,
        body: 0,
        count: alone(param()),
        own: OwnItemsData::up_to_reader(),
    };
    let ends_by = OperandData::Extended {
        init: 0,
        body: 0,
        count: alone(number(1)),
        own: OwnItemsData {
            last: alone(param()),
            every: 1,
        },
    };
    let stores = |t: TargetData| AssertData::Stores {
        view: view(number(0)),
        target: t,
    };
    let pinned = PinData {
        guards: vec![],
        count: param(),
    };
    let family = |value: LinearData| FamilyData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        value: alone(value),
    };
    let output = OutputData {
        view: view(number(0)),
        source: carry(),
        live: vec![],
        pin: None,
    };
    let all = [
        (
            "the items",
            ContractData {
                items: alone(param()),
                ..bare()
            },
        ),
        (
            "a stride",
            ContractData {
                items: alone(stride()),
                ..bare()
            },
        ),
        (
            "a node's carry",
            ContractData {
                body: vec![BodyNodeData {
                    op: 0,
                    args: vec![carry()],
                    len: alone(number(1)),
                }],
                ..bare()
            },
        ),
        (
            "how many members a node's operand has",
            ContractData {
                body: vec![BodyNodeData {
                    op: 0,
                    args: vec![extended],
                    len: alone(number(1)),
                }],
                ..bare()
            },
        ),
        (
            "the item of the last member of a node's operand",
            ContractData {
                body: vec![BodyNodeData {
                    op: 0,
                    args: vec![ends_by],
                    len: alone(number(1)),
                }],
                ..bare()
            },
        ),
        (
            "an output's carry",
            ContractData {
                outputs: vec![output],
                ..bare()
            },
        ),
        (
            "a stored value's group",
            contract(vec![stores(target(param(), None))], vec![]),
        ),
        (
            "a stored value's pin",
            contract(vec![stores(target(number(0), Some(pinned)))], vec![]),
        ),
        (
            "a stored value's cells",
            contract(
                vec![AssertData::Stores {
                    view: view(param()),
                    target: target(number(0), None),
                }],
                vec![],
            ),
        ),
        (
            "a value that is left",
            contract(vec![], vec![stores(target(param(), None))]),
        ),
        (
            "a fact that is left",
            contract(vec![], vec![holds(param())]),
        ),
        (
            "two families that are left apart",
            contract(
                vec![],
                vec![AssertData::Apart {
                    left: family(number(0)),
                    right: family(stride()),
                }],
            ),
        ),
    ];
    for (place, c) in &all {
        assert!(c.is_by(N), "{place}");
        assert!(!c.is_by(N + 1), "{place}: another parameter");
        assert_eq!(range_of(c, N), None, "{place}");
    }
}

/// A fact over integers that a launch asks for binds no kernel to the parameter: the plan is asked
/// for it at each value.
#[test]
fn a_fact_that_is_asked_leaves_a_parameter_free() {
    let c = contract(vec![holds(param()), holds(stride())], vec![]);
    assert!(!c.is_by(N));
    // `n >= 0` is a lower end and no upper one, and nothing goes by it.
    assert_eq!(range_of(&c, N), Some((0, i64::MAX)));
}

#[test]
fn two_ends_that_leave_no_number_are_no_range() {
    let (at_least, at_most) = (
        |n: i64| {
            holds(LinearData {
                constant: -n,
                ..param()
            })
        },
        |n: i64| {
            holds(LinearData {
                constant: n,
                terms: vec![(-1, VarData::Param(ParamIx(N)))],
                stride_terms: vec![],
            })
        },
    );
    assert_eq!(
        range_of(&contract(vec![at_least(2), at_most(2)], vec![]), N),
        Some((2, 2))
    );
    assert_eq!(
        range_of(&contract(vec![at_least(3), at_most(2)], vec![]), N),
        None
    );
}

/// A fact with a coordinate and no bound for it speaks of no number, so it is no end.
#[test]
fn a_fact_of_no_number_is_no_end() {
    let fact = |rank, sign, constant| AssertData::AllHold {
        rank,
        bounds: vec![],
        guards: vec![],
        conclusion: alone(LinearData {
            constant,
            terms: vec![(sign, VarData::Param(ParamIx(N)))],
            stride_terms: vec![],
        }),
    };
    let of = |rank| {
        let asked = vec![fact(0, 1, -1), fact(rank, -1, 8)];
        let mut c = contract(asked, vec![]);
        c.items = alone(param());
        range_of(&c, N)
    };
    assert_eq!(of(0), Some((1, 8)));
    assert_eq!(of(1), None);
}
