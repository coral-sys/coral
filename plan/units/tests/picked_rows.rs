//! A gather as one unit: item `p` reads row `W[p]` of a buffer of rows, for the pick table `W`. Its
//! two guards are two facts of the unit's first event, word for word. The check of its port
//! (`port_points`) passes it, and refuses it with one thing wrong.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_units::kept_points::*;
use coral_plan_units::port_points::*;
use coral_plan_units::unit_pick::*;
use coral_plan_units::words::WritesSeen;
use coral_spec::model::value::WordKindData;
/// Buffers: the rows the picks read, and the pick table. Parameters: the live picks `M`, the live
/// rows `N`.
const ROWS: u64 = 0;
const TABLE: u64 = 1;
const PICKS: u64 = 0;
const LIVE: u64 = 1;
/// Bytes of a row, and its elements.
const STRIDE: i64 = 8192;
const ELEMS: i64 = 4096;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn param(k: i64, p: u64, c: i64) -> LinearData {
    lin(c, vec![(k, VarData::Param(ParamIx(p)))])
}

fn plain_term(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// `c + k * W[p]`.
fn picked(linear: LinearData, k: i64) -> AffineData {
    let index = lin(0, vec![(1, VarData::Dim(0))]);
    AffineData {
        linear,
        words: vec![(
            k,
            WordData {
                buffer: BufferIx(TABLE),
                index,
                kind: WordKindData::I32,
            },
        )],
    }
}

/// `W[p] >= 0`, then `N - 1 - W[p] >= 0`.
fn in_record() -> Vec<AffineData> {
    vec![picked(lin(0, vec![]), 1), picked(param(1, LIVE, -1), -1)]
}

/// The gather's port: bounds `[M, 1, 4096]`, cell `8192 W[p] + 2 e`.
fn gather() -> ViewData {
    let offset = picked(lin(0, vec![(2, VarData::Dim(2))]), STRIDE);
    ViewData {
        rank: 3,
        bounds: vec![param(1, PICKS, 0), lin(1, vec![]), lin(ELEMS, vec![])],
        guards: in_record(),
        cells: vec![CellData {
            buffer: BufferIx(ROWS),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn fact(items: LinearData, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![items],
        guards: vec![],
        conclusion,
    }
}

/// The two facts that the guards need, for every live pick: `W[p] >= 0` and `N - 1 - W[p] >= 0`.
fn facts() -> Vec<AssertData> {
    in_record()
        .into_iter()
        .map(|g| fact(param(1, PICKS, 0), g))
        .collect()
}

/// The gather with the view `v` and the facts `pre`.
fn check(v: &ViewData, pre: Vec<AssertData>) -> Result<(), &'static str> {
    unit(|k, _| {
        k.inputs[0].view = v.clone();
        k.events[0].int_pre = pre.clone();
    })
}

#[test]
fn the_served_gather_passes() {
    assert_eq!(check(&gather(), facts()), Ok(()));
    // The order of the facts does not matter, and a view without guards passes too.
    assert_eq!(
        check(&gather(), facts().into_iter().rev().collect()),
        Ok(())
    );
    assert_eq!(
        check(
            &ViewData {
                guards: vec![],
                ..gather()
            },
            facts()
        ),
        Ok(())
    );
}

#[test]
fn a_guard_that_is_no_fact_is_refused() {
    // Either fact missing.
    for keep in 0..2 {
        let one = facts().into_iter().skip(keep).take(1).collect();
        assert_eq!(check(&gather(), one), Err(PORT_POINTS));
    }
    // `W[p] <= N` lets the last pick name the row after the record; the guard would drop it.
    let mut wide = facts();
    wide[1] = fact(param(1, PICKS, 0), picked(param(1, LIVE, 0), -1));
    assert_eq!(check(&gather(), wide), Err(PORT_POINTS));
    // The facts cover one pick fewer than the unit has.
    let short = in_record()
        .into_iter()
        .map(|g| fact(param(1, PICKS, -1), g))
        .collect();
    assert_eq!(check(&gather(), short), Err(PORT_POINTS));
    // A fact that holds only under a condition does not make the guard true.
    let mut under = facts();
    if let AssertData::AllHold { guards, .. } = &mut under[0] {
        guards.push(in_record().remove(0));
    }
    assert_eq!(check(&gather(), under), Err(PORT_POINTS));
    // A guard that drops element 0; one that every element passes takes none away.
    let with = |least: i64| {
        let mut v = gather();
        v.guards
            .push(plain_term(lin(-least, vec![(1, VarData::Dim(2))])));
        check(&v, facts())
    };
    assert_eq!(with(1), Err(PORT_POINTS));
    assert_eq!(with(0), Ok(()));
}

/// Facts that no memory satisfies, as those of a contract that takes fewer pages than the pool has,
/// say nothing against a port. The check of each fact's source refuses the plan, and names the
/// reason: a refusal here would hide it.
#[test]
fn facts_that_hold_nowhere_refuse_no_port() {
    let never = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: plain_term(lin(-1, vec![])),
    };
    assert_eq!(check(&gather(), vec![]), Err(PORT_POINTS));
    assert_eq!(check(&gather(), vec![never]), Ok(()));
}

#[test]
fn a_view_of_another_shape_is_refused() {
    // The view runs over the record's rows, the unit over the picks.
    let mut v = gather();
    v.bounds[0] = param(1, LIVE, 0);
    assert_eq!(check(&v, facts()), Err(PORT_POINTS));
    // Two members where the port says one.
    let mut v = gather();
    v.bounds[1] = lin(2, vec![]);
    assert_eq!(check(&v, facts()), Err(PORT_POINTS));
}

// ------------------------------------------------------------ The whole port check
/// Buffers of 12 rows, of the table (12 picks of 4 bytes), and of the gathered rows. `M` and `N`
/// are at most 12.
fn frame() -> FrameData {
    let alloc = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let buffers = (0..3)
        .map(|alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    FrameData {
        params: vec![(0, 12), (1, 12)],
        allocs: vec![alloc(12 * STRIDE), alloc(48), alloc(12 * STRIDE)],
        buffers,
    }
}

/// Rows of `cols` elements of `width` bytes, for every pick, in buffer `b`.
fn dense(b: u64, cols: i64, width: i64) -> ViewData {
    let offset = || {
        plain_term(lin(
            0,
            vec![(cols * width, VarData::Dim(0)), (width, VarData::Dim(2))],
        ))
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: offset(),
        width: width as u64,
    };
    ViewData {
        rank: 3,
        bounds: vec![param(1, PICKS, 0), lin(1, vec![]), lin(cols, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The key of a pick's row: `(-2, W[p])`.
fn name() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: plain_term(lin(-2, vec![])),
        index: picked(lin(0, vec![]), 1),
        element: plain_term(lin(0, vec![(1, VarData::Dim(2))])),
        pin: None,
    }
}

/// The gather, as one unit: it reads the rows and the table and writes the gathered rows.
fn unit(change: impl Fn(&mut ContractData, &mut BindingData)) -> Result<(), &'static str> {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![gather()],
        writes: vec![dense(2, ELEMS, 2)],
        int_pre: facts(),
        int_post: vec![],
    };
    let port = PortData {
        view: gather(),
        members: plain_term(lin(1, vec![])),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let mut k = ContractData {
        events: vec![event],
        items: plain_term(param(1, PICKS, 0)),
        inputs: vec![port],
        body: vec![],
        outputs: vec![],
    };
    let mut b = BindingData {
        item_group: name().group,
        item_index: name().index,
        body_nodes: vec![],
        inputs: vec![name()],
        outputs: vec![],
    };
    change(&mut k, &mut b);
    assert!(
        check_key_kept(
            &frame(),
            &k.events,
            &k.items.linear,
            &b,
            &mut WritesSeen::new(),
            &mut 0
        ) || k.events[0].writes.len() > 1
    );
    let (f, mut kept) = (frame(), PointsKept::new());
    let given = kept.given(&f.params, &k.events[0].int_pre);
    check_port(
        &f,
        &k,
        &b,
        (0, ELEMS as u64),
        &mut UnitAsked::new(given),
        &mut kept,
        &mut 0,
    )
}

#[test]
fn the_gather_passes_as_a_unit() {
    assert_eq!(unit(|_, _| {}), Ok(()));
}

#[test]
fn a_unit_that_writes_its_pick_table_is_refused() {
    assert_eq!(
        unit(|k, _| k.events[0].writes.push(dense(TABLE, 1, 4))),
        Err(PORT_WRITTEN)
    );
    // Also when only a later event writes it.
    let later = |k: &mut ContractData, _: &mut BindingData| {
        k.events.push(EventData {
            launches: vec![],
            preds: vec![0],
            reads: vec![],
            writes: vec![dense(TABLE, 1, 4), dense(2, ELEMS, 2)],
            int_pre: vec![],
            int_post: vec![],
        });
        k.events[0].writes.push(dense(2, ELEMS, 2));
    };
    assert_eq!(unit(later), Err(PORT_WRITTEN));
}

#[test]
fn a_wrong_port_is_refused_by_name() {
    // Zero points. (Which port a mirror copies is `mirror`'s to say; its own points are checked as
    // any port's.)
    assert_eq!(
        unit(|k, _| k.inputs[0].zero = vec![plain_term(lin(0, vec![]))]),
        Err(PORT_SHAPE)
    );
    assert_eq!(unit(|k, _| k.inputs[0].mirror = Some(0)), Ok(()));
    // A stored word equal to the row count: the fact allows it, the guard does not.
    assert_eq!(
        unit(
            |k, _| k.events[0].int_pre[1] = fact(param(1, PICKS, 0), picked(param(1, LIVE, 0), -1))
        ),
        Err(PORT_POINTS)
    );
    // The view reads its row at the next entry of the table, which no fact covers for the last
    // pick.
    let next = |k: &mut ContractData, _: &mut BindingData| {
        k.inputs[0].view.cells[0].offset.words[0].1.index.constant = 1;
    };
    assert_eq!(unit(next), Err(PORT_POINTS));
    // The name reads the element, or an entry past the table's end.
    assert_eq!(
        unit(|_, b| b.inputs[0].group = plain_term(lin(0, vec![(1, VarData::Dim(2))]))),
        Err(PORT_NAME)
    );
    assert_eq!(
        unit(|_, b| b.inputs[0].index = shifted(1)),
        Err(PORT_WRITTEN)
    );
    assert_eq!(
        unit(|_, b| b.inputs[0].element = picked(lin(0, vec![]), 1)),
        Err(PORT_NAME)
    );
}

/// `W[p + more]`.
fn shifted(more: i64) -> AffineData {
    let mut a = picked(lin(0, vec![]), 1);
    a.words[0].1.index.constant = more;
    a
}
