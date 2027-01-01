//! What `contract_entry.rs` refuses, each with its text, and the choices that no served plan shows.
//! That every served entry follows from its contract is held against the catalog in `tests/plans`,
//! where both are in reach.
use crate::declared::OpModeWire;
use crate::text_read::TextRead;
use crate::binary::BinaryUse;
use crate::contract_entry::*;
use crate::data::*;
use crate::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use crate::kernel::*;
use crate::normal::normal;
use crate::plan_numbers::own_param;

fn number(constant: i64) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// Rows of 8 values of buffer `b`; with `moves` each row has its own.
fn view(b: u64, moves: bool) -> ViewWire {
    let bound = |c| number(c).linear;
    let mut offset = number(0);
    offset
        .linear
        .terms
        .extend(moves.then_some((16, VarWire::Dim(0))));
    offset.linear.terms.push((2, VarWire::Dim(2)));
    ViewWire {
        rank: 3,
        bounds: vec![bound(4), bound(1), bound(8)],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(b),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: bound(0),
    }
}

/// `body` over the ports x, by row, and w, the same for every row; an output for each of `outputs`.
fn contract(body: &[(u64, &[OperandWire])], outputs: &[OperandWire]) -> ContractWire {
    let port = |view| PortWire {
        view,
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = |s: &OperandWire| OutputWire {
        view: view(2, true),
        source: s.clone(),
        live: vec![],
        pin: None,
    };
    ContractWire {
        events: vec![],
        items: number(4),
        inputs: vec![port(view(0, true)), port(view(1, false))],
        body: body
            .iter()
            .map(|(op, args)| BodyNodeWire {
                op: *op,
                args: args.to_vec(),
                len: number(8),
            })
            .collect(),
        outputs: outputs.iter().map(output).collect(),
    }
}

fn buffer(i: u64, role: &'static str, bytes: EntryBytes) -> EntryBuffer {
    EntryBuffer {
        buffer: BufferIxWire(i),
        role,
        usage: BinaryUse::Read,
        bytes,
        rank: None,
    }
}

/// The operations by how each is made, the outputs by what each copies, and three buffers.
fn row(ops: &[OpModeWire], copied: &[Option<usize>]) -> EntryVariant {
    let known = EntryBytes::Known(64);
    EntryVariant {
        origin: None,
        ops: ops
            .iter()
            .map(|how| (*how, "t/op", vec![Some(3), None], Some(8)))
            .collect(),
        buffers: vec![
            buffer(0, "x", known),
            buffer(1, "w", known),
            buffer(2, "y", known),
        ],
        copied: copied.to_vec(),
        keyed: None,
        keys: vec![],
        formats: vec![],
        for_value: vec![],
    }
}

fn node(base: u64, sub: u64) -> NodeIdWire {
    NodeIdWire {
        base: NodeIxWire(base),
        sub,
    }
}

const NO_NUMBERS: PolicyWire = PolicyWire {
    ops: vec![],
    codecs: vec![],
    decode: vec![],
    laws: vec![],
    parts: vec![],
};

/// Operations 20, 21, .. with the inputs `inputs`, on rank `rank` of two; 32 requests, 40 slots.
fn need(inputs: &[&[u64]], rank: u64) -> NeedWire<'static> {
    static POLICY: PolicyWire = NO_NUMBERS;
    let op = |(i, inputs): (u64, &&[u64])| NeedOpWire {
        node: node(20 + i, 0),
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        inputs: inputs.iter().map(|&n| node(n, 0)).collect(),
        op: i,
        len: 8,
    };
    NeedWire {
        policy: &POLICY,
        leaves: &[],
        target: "t".into(),
        ops: (0..).zip(inputs).map(op).collect(),
        bucket: BatchBucketWire {
            requests: 32,
            tokens: 32,
        },
        max_picked_tokens: 32,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: 512,
            cells_per_unit: 16,
            layer: 0,
            max_requests: 40,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: vec![("rows".into(), ParamIxWire(0))],
        rank,
        device: rank,
        ranks: vec![0, 1],
    }
}

/// The binding and the roles of a contract without a view that needs the plan's codecs.
fn bind(
    c: &ContractWire,
    r: &EntryVariant,
    n: &NeedWire<'_>,
) -> Result<(BindingWire, Vec<BufferRoleWire>), &'static str> {
    let ids = PolicyWire {
        codecs: vec![RegisteredSpecWire {
            id: "coral/bf16".into(),
            attributes: vec![],
        }],
        ..NO_NUMBERS
    };
    let got = built(
        c.clone(),
        &[],
        |_| None,
        r,
        &NeedWire {
            policy: &ids,
            ..n.clone()
        },
    )?;
    Ok((got.binding, got.buffers))
}

const X: OperandWire = OperandWire::Input(0);
const W: OperandWire = OperandWire::Input(1);
const FIRST: OperandWire = OperandWire::Body(0);

#[test]
fn a_contract_that_does_not_fit_its_need_is_refused() {
    let plain = || contract(&[(0, &[X, W])], &[FIRST]);
    let one = || row(&[OpModeWire::Compute], &[None]);
    let refused = |c: ContractWire, r: EntryVariant, n: &NeedWire<'_>| bind(&c, &r, n).err();
    let n = need(&[&[1, 2], &[20, 2]], 0);
    assert_eq!(refused(plain(), one(), &n), None);
    let said = Some("the need has fewer ops than the entry covers");
    assert_eq!(
        refused(contract(&[(2, &[X, W])], &[FIRST]), one(), &n),
        said
    );
    let said = Some("a covered op has fewer inputs than its pattern");
    assert_eq!(refused(plain(), one(), &need(&[&[1]], 0)), said);
    let said = Some("two operations of the contract read another value at one port");
    assert_eq!(
        refused(contract(&[(0, &[X, W]), (1, &[X, W])], &[FIRST]), one(), &n),
        said
    );
    let said = Some("an operation of the need does not read the one it follows in the contract");
    let after = contract(&[(0, &[X, W]), (1, &[FIRST, W])], &[FIRST]);
    assert_eq!(refused(after.clone(), one(), &n), None);
    assert_eq!(refused(after, one(), &need(&[&[1, 2], &[1, 2]], 0)), said);
    // An operand that reads the item before it: its port is read, and its node is the one that the
    // graph reads there.
    let before = |init, body| OperandWire::Carry {
        init,
        body,
        cont: number(-1),
    };
    let own = need(&[&[20, 2]], 0);
    assert_eq!(
        refused(contract(&[(0, &[before(0, 0), W])], &[FIRST]), one(), &own),
        None
    );
    assert_eq!(
        refused(contract(&[(0, &[before(0, 0), W])], &[FIRST]), one(), &n),
        said
    );
    let said = Some("two operations of the contract read another value at one port");
    assert_eq!(
        refused(contract(&[(0, &[before(1, 0), W])], &[FIRST]), one(), &own),
        said
    );
    let said = Some("no operation of the contract reads one of its ports");
    assert_eq!(refused(contract(&[(0, &[X])], &[FIRST]), one(), &n), said);
    let said = Some("an operand is a port that is not there");
    assert_eq!(
        refused(
            contract(&[(0, &[OperandWire::Input(2)])], &[FIRST]),
            one(),
            &n
        ),
        said
    );
    assert_eq!(
        refused(contract(&[(0, &[before(2, 0), W])], &[FIRST]), one(), &own),
        said
    );
    let said = Some("an operand is a node that is not there");
    assert_eq!(
        refused(
            contract(&[(0, &[OperandWire::Body(1)])], &[FIRST]),
            one(),
            &n
        ),
        said
    );
    assert_eq!(
        refused(contract(&[(0, &[before(0, 1), W])], &[FIRST]), one(), &own),
        said
    );
    let said = Some("a contract says of another number of outputs what they copy");
    assert_eq!(refused(plain(), row(&[OpModeWire::Compute], &[]), &n), said);
    let said = Some("an output copies a port or a node, and says which");
    for (source, copied) in [
        (OperandWire::Input(9), None),
        (OperandWire::Body(1), None),
        (OperandWire::Body(1), Some(0)),
    ] {
        assert_eq!(
            refused(
                contract(&[(0, &[X, W])], &[source]),
                row(&[OpModeWire::Compute], &[copied]),
                &n
            ),
            said
        );
    }
    // A port's value in a second place, of which nobody says who made it: it is what the operation
    // reads at that port.
    for (source, port) in [(X, 0), (W, 1)] {
        let bound = bind(
            &contract(&[(0, &[X, W])], &[FIRST, source]),
            &row(&[OpModeWire::Compute], &[None, None]),
            &n,
        );
        assert!(
            bound.is_ok_and(|(b, _)| b.outputs[1].node == b.inputs[port].node
                && b.outputs[1].node != b.outputs[0].node)
        );
    }
    // A copy of the contract's own value names that value, and not another operation's.
    let own_copy = |place| {
        refused(
            contract(&[(0, &[X, W])], &[FIRST, FIRST]),
            row(&[OpModeWire::Compute; 2], &[None, Some(place)]),
            &n,
        )
    };
    assert_eq!((own_copy(0), own_copy(1)), (None, said));
    let said = Some("a key is for a port that is not there");
    let key = |port| EntryKey {
        port,
        group: Some(number(-4)),
        index: number(0),
    };
    assert_eq!(
        refused(
            plain(),
            EntryVariant {
                keys: vec![key(1)],
                ..one()
            },
            &n
        ),
        None
    );
    assert_eq!(
        refused(
            plain(),
            EntryVariant {
                keys: vec![key(2)],
                ..one()
            },
            &n
        ),
        said
    );
    let said = Some("a key without a group is for a pinned port");
    assert_eq!(
        refused(
            plain(),
            EntryVariant {
                keys: vec![EntryKey {
                    group: None,
                    ..key(1)
                }],
                ..one()
            },
            &n
        ),
        said
    );
    let said = Some("the table that names the items is no buffer here");
    assert_eq!(
        refused(
            plain(),
            EntryVariant {
                keyed: Some(BufferIxWire(3)),
                ..one()
            },
            &n
        ),
        said
    );
}

/// A pinned port is keyed by its request and its position. A key of its own can give another
/// position under the same pin, or name an entry of a kept table, which has none.
#[test]
fn a_key_of_a_pinned_port_keeps_its_pin_or_names_a_table() -> Result<(), &'static str> {
    let mut c = contract(&[(0, &[X, W])], &[FIRST]);
    let pin = PinWire {
        guards: vec![number(5)],
        count: number(3).linear,
    };
    c.inputs[0].pin = Some(pin.clone());
    let n = need(&[&[1, 2]], 0);
    let dim = |d| AffineWire {
        linear: LinearWire {
            terms: vec![(1, VarWire::Dim(d))],
            ..number(0).linear
        },
        words: vec![],
    };
    let of = |keys: Vec<EntryKey>| {
        let t = bind(
            &c,
            &EntryVariant {
                keys,
                ..row(&[OpModeWire::Compute], &[None])
            },
            &n,
        )?
        .0
        .inputs
        .swap_remove(0);
        Ok::<_, &str>((t.group, t.index, t.pin))
    };
    assert_eq!(of(vec![])?, (dim(3), dim(1), Some(pin.clone())));
    let key = |group| {
        vec![EntryKey {
            port: 0,
            group,
            index: number(7),
        }]
    };
    assert_eq!(of(key(None))?, (dim(3), number(7), Some(pin)));
    assert_eq!(of(key(Some(number(-4))))?, (number(-4), number(7), None));
    Ok(())
}

#[test]
fn a_table_of_the_deployment_has_a_row_a_slot() -> Result<(), &'static str> {
    let c = contract(&[(0, &[X, W])], &[FIRST]);
    let with = |most| {
        let mut r = row(&[OpModeWire::Compute], &[None]);
        r.buffers[1] = buffer(1, "w", EntryBytes::Table { row: 100, most });
        r.buffers[2] = buffer(2, "y", EntryBytes::Pool);
        r
    };
    let n = need(&[&[1, 2]], 0);
    let roles = bind(&c, &with(40), &n)?.1;
    let of: Vec<_> = roles.iter().map(|b| (b.bytes, b.persistent)).collect();
    assert_eq!(of, [(Some(64), false), (Some(4000), true), (None, false)]);
    let refused = |r: EntryVariant, n: &NeedWire<'_>| bind(&c, &r, n).err();
    assert_eq!(
        refused(with(39), &n),
        Some("the block table has more rows than the largest one tested")
    );
    let many = NeedWire {
        bucket: BatchBucketWire {
            requests: 41,
            tokens: 41,
        },
        ..n.clone()
    };
    assert_eq!(
        refused(with(40), &many),
        Some("the class has more requests than the block table has rows")
    );
    let without = NeedWire {
        state_layout: None,
        ..n
    };
    assert_eq!(
        refused(with(40), &without),
        Some("the need gives no state layout")
    );
    Ok(())
}

/// The row of a group is the one whose page stride the plan's pool has. A pool with a stride that
/// no row lists is refused.
#[test]
fn the_row_of_the_pools_page_stride_is_taken() {
    let n = need(&[], 0);
    assert_eq!(
        (row_of_pool(&[512, 64], &n), row_of_pool(&[64, 512], &n)),
        (Ok(0), Ok(1))
    );
    let said = "no variant of the contract has the page stride of the plan's pool";
    assert_eq!(
        (row_of_pool(&[64, 1024], &n), row_of_pool(&[], &n)),
        (Err(said), Err(said))
    );
    assert_eq!(
        row_of_pool(
            &[512],
            &NeedWire {
                state_layout: None,
                ..n
            }
        ),
        Err("the need gives no state layout")
    );
}

/// Two copies of one value, a rank's own copy, and rank 0's table of names beside a later rank's
/// own.
#[test]
fn copies_and_names_are_numbered() -> Result<(), &'static str> {
    let twice = contract(
        &[(0, &[X, W]), (1, &[FIRST, W]), (0, &[X, W])],
        &[OperandWire::Body(1), OperandWire::Body(2)],
    );
    let (names, r) = (
        |n: &[NodeIdWire]| n.iter().map(|n| (n.base.0, n.sub)).collect::<Vec<_>>(),
        row(&[OpModeWire::Compute; 2], &[None; 2]),
    );
    let n = need(&[&[1, 2], &[20, 2]], 1);
    assert_eq!(
        names(&bind(&twice, &r, &n)?.0.body_nodes),
        [(20, 1), (21, 0), (20, 2)]
    );
    let copy = NeedWire {
        part: PartNeedWire::Copy { rank: 1, count: 2 },
        ..n.clone()
    };
    let b = bind(&twice, &r, &copy)?.0;
    assert_eq!(names(&b.body_nodes), [(20, 1), (21, 1), (20, 2)]);
    assert_eq!(
        names(&b.outputs.iter().map(|t| t.node.clone()).collect::<Vec<_>>()),
        [(21, 1), (20, 2)]
    );
    assert_eq!(
        b.inputs
            .iter()
            .map(|t| t.group.linear.constant)
            .collect::<Vec<_>>(),
        [-2, -1]
    );
    // The names read rank 0's table: the rank's own on rank 0, one more buffer on rank 1.
    let keyed = EntryVariant {
        keyed: Some(BufferIxWire(1)),
        ..r
    };
    for (rank, table, all) in [(0, 1, 3), (1, 3, 4)] {
        let (b, roles) = bind(&twice, &keyed, &NeedWire { rank, ..n.clone() })?;
        for index in [
            &b.item_index,
            &b.inputs[0].index,
            &b.outputs[0].index,
            &b.outputs[1].index,
        ] {
            assert_eq!(
                index
                    .words
                    .iter()
                    .map(|(_, w)| w.buffer.0)
                    .collect::<Vec<_>>(),
                [table]
            );
        }
        assert_eq!((b.inputs[1].index.words.len(), roles.len()), (0, all));
        assert_eq!(
            roles.get(3).map(|r| (r.role.as_str(), r.rank)),
            (rank == 1).then_some(("w", Some(0)))
        );
    }
    // Rank 0's table is there for the names alone, so the origin has the declaration's three on
    // both.
    let origin = Some(EntryOrigin {
        name: "k",
        variant: 0,
        params: vec![],
        args: vec![],
    });
    let declared = EntryVariant { origin, ..keyed };
    let ids = PolicyWire {
        codecs: vec![RegisteredSpecWire {
            id: "coral/bf16".into(),
            attributes: vec![],
        }],
        ..NO_NUMBERS
    };
    for (rank, all) in [(0, 3), (1, 4)] {
        let b = built(
            twice.clone(),
            &[],
            |_| None,
            &declared,
            &NeedWire {
                rank,
                policy: &ids,
                ..n.clone()
            },
        )?;
        let places = b.origin.ok_or("no origin")?.places;
        assert_eq!(
            (
                b.buffers.len(),
                places.iter().map(|p| p.buffer.0).collect::<Vec<_>>()
            ),
            (all, vec![0, 1, 2])
        );
    }
    Ok(())
}

#[test]
fn an_entry_covers_what_its_operations_say() -> Result<(), &'static str> {
    const ROWS: [BatchBucketWire; 1] = [BatchBucketWire {
        requests: 1,
        tokens: 2,
    }];
    let place = EntryPlace {
        buckets: &ROWS,
        part: PartPatternWire::Copy { count: 2 },
    };
    let c = contract(&[(0, &[X, W])], &[FIRST, X, X]);
    let mut r = row(
        &[
            OpModeWire::Compute,
            OpModeWire::Store(4),
            OpModeWire::Gather,
        ],
        &[None, Some(1), Some(2)],
    );
    r.ops[2].3 = None;
    let got = covers(&c, &r, "t", &place)?;
    let of: Vec<_> = got
        .ops
        .iter()
        .map(|o| (o.mode, o.steps, o.len.clone()))
        .collect();
    use {OpModeWire::*, StepsWire::*, WordRuleWire::*};
    assert_eq!(
        of,
        [
            (Compute, All, Is(8)),
            (Store(4), All, Is(8)),
            (Gather, All, Is(8))
        ]
    );
    assert_eq!(
        (got.ops[0].words.clone(), got.parts, got.buckets),
        (vec![Is(3), Any], vec![place.part], ROWS.to_vec())
    );
    let picked = EntryVariant {
        keyed: Some(BufferIxWire(0)),
        ..r.clone()
    };
    let steps: Vec<_> = covers(&c, &picked, "t", &place)?
        .ops
        .iter()
        .map(|o| o.steps)
        .collect();
    assert_eq!(steps, [Emitting, All, Emitting]);
    // A gather with a word in its port, in a place or a guard, reads the value of every step; so
    // does one with one such copy among others, one whose port has no cells, and one that reads the
    // item before it.
    let gathers =
        |c: &ContractWire, r: &EntryVariant| Ok::<_, &str>(covers(c, r, "t", &place)?.ops[2].steps);
    let word = || {
        let word = WordWire {
            buffer: BufferIxWire(3),
            index: number(0).linear,
            kind: WordKindWire::I32,
        };
        AffineWire {
            words: vec![(1, word)],
            ..number(0)
        }
    };
    let changed = |change: &dyn Fn(&mut ContractWire)| {
        let mut c = c.clone();
        change(&mut c);
        c
    };
    assert_eq!(
        gathers(
            &changed(&|c| c.inputs[0].view.cells[0].offset.words = word().words),
            &picked
        )?,
        All
    );
    assert_eq!(
        gathers(&changed(&|c| c.inputs[0].view.guards.push(word())), &picked)?,
        All
    );
    assert_eq!(
        gathers(&changed(&|c| c.inputs[0].view.cells.clear()), &picked)?,
        All
    );
    let before = OperandWire::Carry {
        init: 0,
        body: 0,
        cont: number(0),
    };
    assert_eq!(
        gathers(&changed(&|c| c.outputs[2].source = before.clone()), &picked)?,
        All
    );
    let twice = EntryVariant {
        copied: vec![None, Some(2), Some(2)],
        ..picked.clone()
    };
    assert_eq!(gathers(&c, &twice)?, Emitting);
    let one_by_word = changed(&|c| {
        c.outputs[2].source = W;
        c.inputs[1].view.cells[0].offset.words = word().words;
    });
    assert_eq!(gathers(&one_by_word, &twice)?, All);
    r.ops[0].3 = None;
    let said = "nothing says how long a covered operation's value is";
    assert_eq!(covers(&c, &r, "t", &place).err(), Some(said));
    let said = "a value is stored once in a block of one row or more";
    assert_eq!(
        covers(&c, &row(&[OpModeWire::Store(0)], &[None]), "t", &place).err(),
        Some(said)
    );
    let said = "a contract without a launch has no name";
    assert_eq!(
        id("t", &c, EntryName::Builds(&[]), None, place.part).err(),
        Some(said)
    );
    Ok(())
}

/// **A port of a node that the contract makes itself is the value of the step before**: a state.
/// Every other port keeps the key that its shape gives it: a value of the row's own step, also
/// where the contract writes over it, a weight, and a kept value under a pin.
#[test]
fn a_port_of_a_node_that_the_contract_makes_is_of_the_step_before() -> Result<(), &'static str> {
    let keys = |c: &ContractWire, r: &EntryVariant, first: u64| {
        let (b, _) = bind(c, r, &need(&[&[first, 2]], 0))?;
        let own_row = b.inputs[0].index == b.item_index;
        Ok::<_, &'static str>((
            b.inputs.iter().map(|t| t.group.clone()).collect::<Vec<_>>(),
            own_row,
        ))
    };
    let (c, r) = (
        contract(&[(0, &[X, W])], &[FIRST]),
        row(&[OpModeWire::Compute], &[None]),
    );
    assert_eq!(keys(&c, &r, 20)?, (vec![number(-3), number(-1)], true));
    // The items may be named by a table.
    let keyed = EntryVariant {
        keyed: Some(BufferIxWire(1)),
        ..r.clone()
    };
    assert_eq!(keys(&c, &keyed, 20)?, (vec![number(-3), number(-1)], true));
    // Another node's value, in a buffer of its own and in the one that the result goes to.
    let mut over = c.clone();
    over.outputs[0].view = view(0, true);
    for c in [&c, &over] {
        assert_eq!(keys(c, &r, 1)?, (vec![number(-2), number(-1)], true));
    }
    // A part of the node that the contract makes: a joint kernel puts the parts together, in one
    // step.
    let mut parts = need(&[&[20, 2]], 0);
    parts.ops[0].inputs[0].sub = 1;
    assert_eq!(bind(&c, &r, &parts)?.0.inputs[0].group, number(-2));
    let mut pinned = c.clone();
    pinned.inputs[0].pin = Some(PinWire {
        guards: vec![number(5)],
        count: number(3).linear,
    });
    assert_eq!(keys(&pinned, &r, 20)?.0, keys(&pinned, &r, 1)?.0);
    Ok(())
}

/// A pinned output, as a request's next state in a launch of several rows, has the item's own key
/// under its own pin; one without a pin has none.
#[test]
fn a_pinned_output_keeps_its_pin() -> Result<(), &'static str> {
    let mut c = contract(&[(0, &[X, W])], &[FIRST, FIRST]);
    let pin = Some(PinWire {
        guards: vec![number(5)],
        count: number(3).linear,
    });
    c.outputs[0].pin = pin.clone();
    let b = bind(
        &c,
        &row(&[OpModeWire::Compute], &[None, None]),
        &need(&[&[1, 2]], 0),
    )?
    .0;
    let of: Vec<_> = b
        .outputs
        .iter()
        .map(|t| (&t.group, &t.index, &t.pin))
        .collect();
    assert_eq!(
        of,
        [
            (&number(-2), &b.item_index, &pin),
            (&number(-2), &b.item_index, &None)
        ]
    );
    Ok(())
}

/// **A pinned port that an operand starts from is the state before the request's piece**: of the
/// step before the piece's first row, which the operand's own term names, under the port's pin. A
/// pinned port that no operand starts from so keeps its position in the request.
#[test]
fn a_pinned_port_that_a_piece_starts_from_is_of_the_step_before_its_first_row(
) -> Result<(), &'static str> {
    let dim = |constant, d| LinearWire {
        terms: vec![(1, VarWire::Dim(d))],
        ..number(constant).linear
    };
    let word = |at| WordWire {
        buffer: BufferIxWire(3),
        index: dim(at, 3),
        kind: WordKindWire::I32,
    };
    let cont = |at, row| AffineWire {
        linear: dim(row, 0),
        words: vec![(-1, word(at))],
    };
    let from = |cont| OperandWire::Carry {
        init: 0,
        body: 0,
        cont,
    };
    let pin = Some(PinWire {
        guards: vec![number(5)],
        count: number(3).linear,
    });
    let of = |body: &[(u64, &[OperandWire])]| {
        let mut c = contract(body, &[FIRST]);
        c.inputs[0].pin = pin.clone();
        let n = need(&[&[20, 2], &[20, 2]], 0);
        Ok::<_, &str>(
            bind(&c, &row(&[OpModeWire::Compute; 2], &[None]), &n)?
                .0
                .inputs
                .swap_remove(0),
        )
    };
    let start = AffineWire {
        words: vec![(1, word(0))],
        ..number(0)
    };
    let own = of(&[(0, &[from(cont(0, -1)), W])])?;
    assert_eq!(
        (own.node, own.group, own.index, own.pin),
        (node(20, 0), number(-3), start.clone(), pin.clone())
    );
    // Two operations may go on from one node, as a state's next value and the result do.
    assert_eq!(
        of(&[(0, &[from(cont(0, -1)), W]), (1, &[from(cont(0, -1)), W])])?.index,
        start
    );
    let said = "two operands start from one pinned port at different rows";
    assert_eq!(
        of(&[(0, &[from(cont(0, -1)), W]), (1, &[from(cont(1, -1)), W])]).err(),
        Some(said)
    );
    // A term of another form says no row.
    let said = "an operand that starts from a pinned port does not count its rows from a word";
    let twice = AffineWire {
        words: vec![(-1, word(0)), (-1, word(0))],
        ..cont(0, -1)
    };
    let up = AffineWire {
        words: vec![(1, word(0))],
        ..cont(0, -1)
    };
    for other in [number(-1), cont(0, 0), twice, up] {
        assert_eq!(of(&[(0, &[from(other), W])]).err(), Some(said));
    }
    Ok(())
}

/// **A plan may count two roles by one parameter, and the contract has the facts of its declaration
/// in their order all the same.** The control is a text that was told the one number for both:
/// another order, and a fact less.
#[test]
fn two_counts_under_one_number_do_not_change_the_order() -> Result<(), &'static str> {
    let of = |p: u64| LinearWire {
        terms: vec![(1, VarWire::Param(ParamIxWire(p)))],
        ..number(0).linear
    };
    let fact = |p: u64, end: i64| AssertWire::AllHold {
        rank: 1,
        bounds: vec![of(p)],
        guards: vec![],
        conclusion: number(end),
    };
    let text = |[rows, prev]: [u64; 2]| {
        let mut c = contract(&[(0, &[X, W])], &[FIRST]);
        c.items.linear = of(prev);
        let int_pre = vec![fact(rows, 1), fact(prev, 2), fact(rows, 3), fact(prev, 3)];
        c.events = vec![EventWire {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre,
            int_post: vec![],
        }];
        c
    };
    let ids = PolicyWire {
        codecs: vec![RegisteredSpecWire {
            id: "coral/bf16".into(),
            attributes: vec![],
        }],
        ..NO_NUMBERS
    };
    let of_plan = |numbers: [u64; 2]| {
        let params = ["rows", "prev"]
            .iter()
            .zip(numbers)
            .map(|(r, p)| (r.to_string(), ParamIxWire(p)))
            .collect();
        let n = NeedWire {
            policy: &ids,
            params,
            ..need(&[&[1, 2]], 0)
        };
        let params = ["rows", "prev"].map(|r| own_param(&n, r).expect("a role"));
        let origin = Some(EntryOrigin {
            name: "k",
            variant: 0,
            params: params.to_vec(),
            args: vec![],
        });
        let said = EntryVariant {
            origin,
            for_value: vec![fact(params[1].0, 3)],
            ..row(&[OpModeWire::Compute], &[None])
        };
        let read = TextRead::of(text(params.map(|p| p.0)), vec![], said, 0)?;
        built(read.contract, &[], |_| None, &read.said, &n)
    };
    let (two, one) = (of_plan([5, 6])?, of_plan([5, 5])?);
    assert_eq!(
        two.contract.events[0].int_pre,
        [fact(6, 2), fact(6, 3), fact(5, 1), fact(5, 3)]
    );
    // The last of each two is the same fact under one number. Both stand, as in the declaration.
    assert_eq!(
        one.contract.events[0].int_pre,
        [fact(5, 2), fact(5, 3), fact(5, 1), fact(5, 3)]
    );
    // What is asked for the value alone is told by its place, and so it is the one of the two that
    // the text means. A launch that runs once a step states no value and asks none for one.
    let place = |b: &BuiltWire| b.origin.as_ref().map(|o| o.for_value.clone());
    assert_eq!(
        (place(&two), place(&one)),
        (Some(vec![(0, 1)]), Some(vec![(0, 1)]))
    );
    assert_eq!(
        apart(two, 1).err(),
        Some("a launch that runs once a step asks a fact for the value alone")
    );
    assert_eq!(
        one.origin.ok_or("no origin")?.params,
        [ParamIxWire(5), ParamIxWire(5)]
    );
    // Of the launches behind the first two each ask has its place, one event number less by two.
    assert_eq!(behind(&[(2, 1), (4, 0)], 2), Ok(vec![(0, 1), (2, 0)]));
    // Told one number for both, the sort gives another order and drops the fact that is there
    // twice.
    assert_eq!(
        normal(text([5, 5]))?.events[0].int_pre,
        [fact(5, 1), fact(5, 2), fact(5, 3)]
    );
    // Asked with the plan's own numbers it is refused, also where each is the place of a parameter;
    // so is a number past the last, in the contract, in the key of a port and in the origin.
    let params = vec![
        ("rows".into(), ParamIxWire(1)),
        ("prev".into(), ParamIxWire(0)),
    ];
    let n = NeedWire {
        policy: &ids,
        params,
        ..need(&[&[1, 2]], 0)
    };
    let own = ["rows", "prev"].map(|r| own_param(&n, r).expect("a role").0);
    let one = row(&[OpModeWire::Compute], &[None]);
    let said = |c: ContractWire, r: &EntryVariant| built(c, &[], |_| None, r, &n).err();
    assert_eq!(said(text([own[0], own[1]]), &one), None);
    let refused =
        Some("a contract is asked by `own_param`, and names a parameter that is none of them");
    for wrong in [[1, 0], [0, own[1]], [own[0], own[1] + 1]] {
        assert_eq!(said(text(wrong), &one), refused, "{wrong:?}");
    }
    let origin = Some(EntryOrigin {
        name: "k",
        variant: 0,
        params: vec![ParamIxWire(1)],
        args: vec![],
    });
    assert_eq!(
        said(
            text([own[0], own[1]]),
            &EntryVariant {
                origin,
                ..one.clone()
            }
        ),
        refused
    );
    let index = AffineWire {
        linear: of(1),
        words: vec![],
    };
    let keys = vec![EntryKey {
        port: 0,
        group: None,
        index,
    }];
    assert_eq!(
        said(text([own[0], own[1]]), &EntryVariant { keys, ..one }),
        refused
    );
    Ok(())
}
