//! A made-up kernel for the short convolution's two operators, as a contract alone: no device runs
//! it. Row `t` reads the last step's value in unit `from[t]` of the store where `started[t]` is 1,
//! and writes its own to unit `to[t]`. It is written for what the plan builder and the plan
//! verifier read of a contract; which contract a real kernel of a carried value gets is not decided
//! here. In a class with several rows a request it runs a piece of each: batched request `r` has
//! the three words and rows `starts[r] .. starts[r + 1]`, and a row goes on from the row before it,
//! the piece's first one from the store.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::*;

/// The buffers, by number: the store, the row's inputs, the weight, the three words of a row, the
/// results and where the pieces start.
const ROLES: [&str; 8] = [
    "store", "x", "weight", "from", "to", "started", "out", "starts",
];
const STORE: u64 = 0;
const X: u64 = 1;
const WEIGHT: u64 = 2;
const FROM: u64 = 3;
const TO: u64 = 4;
const STARTED: u64 = 5;
const OUT: u64 = 6;
const STARTS: u64 = 7;

/// Each byte of the code digest that it names.
pub(super) const DIGEST: u8 = 77;

fn lin(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn aff(constant: i64) -> AffineWire {
    AffineWire {
        linear: lin(constant, &[]),
        words: vec![],
    }
}

fn dim(k: i64, d: u64) -> LinearWire {
    lin(0, &[(k, VarWire::Dim(d))])
}

/// `constant + k * table[t]`, where `t` is the row.
fn word(constant: i64, k: i64, table: u64) -> AffineWire {
    table_word(constant, k, table, dim(1, 0))
}

fn table_word(constant: i64, k: i64, table: u64, index: LinearWire) -> AffineWire {
    let word = WordWire {
        buffer: BufferIxWire(table),
        index,
        kind: WordKindWire::I32,
    };
    AffineWire {
        linear: lin(constant, &[]),
        words: vec![(k, word)],
    }
}

/// The contract for `need`: the value that a step keeps, then the step's result.
pub(super) fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let [kept, step, ..] = &need.ops[..] else {
        return Err("two operators");
    };
    let shape = need.state_layout.ok_or("the need gives no state layout")?;
    let words = &need.op_spec(kept).ok_or("no operator")?.attributes;
    let units = shape.units.ok_or("a store of pages")?;
    if (shape.cells_per_unit, shape.unit_stride_bytes) != (1, 4 * words[0] * words[1]) {
        return Err("a unit of the store is not one value");
    }
    let f32s = need.codec("coral/f32", &[]).ok_or("no format")?;
    let live = lin(
        0,
        &[(1, VarWire::Param(need.param("rows").ok_or("no rows")?))],
    );
    let piece = need.bucket.tokens > need.bucket.requests;
    // The batched requests: the requests, which are the rows themselves where each has one.
    let batch = lin(
        0,
        &[(
            1,
            VarWire::Param(
                need.param(if piece { "requests" } else { "rows" })
                    .ok_or("no requests")?,
            ),
        )],
    );
    let weights = kept.len + step.len;
    let view = |b: u64,
                len: u64,
                row: LinearWire,
                words: Vec<(i64, WordWire)>,
                guards: Vec<AffineWire>| {
        let mut linear = row;
        linear.terms.push((4, VarWire::Dim(2)));
        let cell = CellWire {
            buffer: BufferIxWire(b),
            offset: AffineWire { linear, words },
            width: 4,
        };
        ViewWire {
            rank: 3,
            bounds: vec![live.clone(), lin(1, &[]), lin(len as i64, &[])],
            guards,
            write_units: vec![cell.clone()],
            cells: vec![cell],
            codec: f32s,
            lane: lin(0, &[]),
        }
    };
    let unit = |table| word(0, 4 * kept.len as i64, table).words;
    let last = units as i64 - 1;
    let held = vec![word(-1, 1, STARTED), word(0, 1, FROM), word(last, -1, FROM)];
    let each = |v: ViewWire| ViewWire {
        bounds: vec![batch.clone(), v.bounds[1].clone(), v.bounds[2].clone()],
        ..v
    };
    let old = each(view(STORE, kept.len, lin(0, &[]), unit(FROM), held.clone()));
    let new = each(view(STORE, kept.len, lin(0, &[]), unit(TO), vec![]));
    let rows = |b, len: u64| view(b, len, dim(4 * len as i64, 0), vec![], vec![]);
    let (x, weight, out) = (
        rows(X, step.len),
        view(WEIGHT, weights, lin(0, &[]), vec![], vec![]),
        rows(OUT, step.len),
    );
    let all = |conclusion| AssertWire::AllHold {
        rank: 1,
        bounds: vec![batch.clone()],
        guards: vec![],
        conclusion,
    };
    let read = |v: &ViewWire| ViewWire {
        write_units: vec![],
        ..v.clone()
    };
    let port = |v: &ViewWire, members| PortWire {
        view: read(v),
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let name = |node: &NodeIdWire, group, index| TargetWire {
        node: node.clone(),
        group: aff(group),
        index: AffineWire {
            linear: index,
            words: vec![],
        },
        element: AffineWire {
            linear: dim(1, 2),
            words: vec![],
        },
        pin: None,
    };
    let body = |op: &NeedOpWire, args: &[u64]| BodyNodeWire {
        op: op.op,
        args: args.iter().map(|i| OperandWire::Input(*i)).collect(),
        len: aff(op.len as i64),
    };
    let output = |view: &ViewWire, j| OutputWire {
        view: view.clone(),
        source: OperandWire::Body(j),
        live: vec![],
        pin: None,
    };
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: vec![DIGEST; 32],
        grid: vec![aff(need.bucket.tokens as i64), aff(1), aff(1)],
        block: vec![aff(1); 3],
        peer: None,
        comm: None,
        args: (0..8)
            .map(|b| ArgWire::Ptr {
                buffer: BufferIxWire(b),
                offset: aff(0),
            })
            .collect(),
    };
    let contract = ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads: vec![read(&old), read(&x), read(&weight)],
            writes: vec![new.clone(), out.clone()],
            int_pre: vec![
                all(word(0, 1, FROM)),
                all(word(last, -1, FROM)),
                all(word(0, 1, TO)),
                all(word(last, -1, TO)),
                all(word(0, 1, STARTED)),
                all(word(1, -1, STARTED)),
                AssertWire::Distinct {
                    rank: 1,
                    bounds: vec![batch.clone()],
                    guards: vec![],
                    value: word(0, 1, TO),
                },
                AssertWire::Apart {
                    left: FamilyWire {
                        rank: 1,
                        bounds: vec![batch.clone()],
                        guards: vec![],
                        value: word(0, 1, TO),
                    },
                    right: FamilyWire {
                        rank: 1,
                        bounds: vec![batch.clone()],
                        guards: held[..1].to_vec(),
                        value: word(0, 1, FROM),
                    },
                },
            ],
            int_post: vec![],
        }],
        items: AffineWire {
            linear: live.clone(),
            words: vec![],
        },
        inputs: vec![
            port(&old, word(0, 1, STARTED)),
            port(&x, aff(1)),
            port(&weight, aff(1)),
        ],
        body: vec![body(kept, &[0, 1]), body(step, &[0, 1, 2])],
        outputs: vec![output(&new, 0), output(&out, 1)],
    };
    let sizes = [
        units * 4 * kept.len,
        4 * step.len * need.bucket.tokens,
        4 * weights,
    ];
    let bytes = |b: u64| match b {
        STORE | X | WEIGHT => sizes[b as usize],
        OUT => sizes[1],
        STARTS => 4 * (need.bucket.requests + 1),
        _ => 4 * need.bucket.requests,
    };
    let buffers = (0..).zip(ROLES).map(|(b, role)| BufferRoleWire {
        buffer: BufferIxWire(b),
        role: role.to_string(),
        bytes: Some(bytes(b)),
        scratch: false,
        rank: None,
        persistent: false,
    });
    let binding = BindingWire {
        body_nodes: vec![kept.node.clone(), step.node.clone()],
        item_group: aff(-2),
        item_index: AffineWire {
            linear: dim(1, 0),
            words: vec![],
        },
        inputs: vec![
            name(&kept.node, -3, dim(1, 0)),
            name(&step.inputs[1], -2, dim(1, 0)),
            name(&step.inputs[2], -1, lin(0, &[])),
        ],
        outputs: vec![
            name(&kept.node, -2, dim(1, 0)),
            name(&step.node, -2, dim(1, 0)),
        ],
    };
    let one = BuiltWire {
        origin: None,
        contract,
        run_first: None,
        buffers: buffers.collect(),
        binding,
    };
    Ok(if piece {
        pieces(one, &batch, need.bucket.requests)
    } else {
        one
    })
}

/// What the kernel `b` asks of its words if it cannot start a state: the word of every request says
/// that it has one.
pub(super) fn has_state(b: &BuiltWire) -> AssertWire {
    let starts = |a: &&AssertWire| matches!(a, AssertWire::AllHold { conclusion, .. } if *conclusion == word(0, 1, STARTED));
    let mut fact = b.contract.events[0]
        .int_pre
        .iter()
        .find(starts)
        .expect("the word is 0 at least")
        .clone();
    if let AssertWire::AllHold { conclusion, .. } = &mut fact {
        conclusion.linear.constant = -1;
    }
    fact
}

/// The rows of a piece whose kernel keeps the state after each of them.
pub(super) const KEPT: u64 = 4;

/// [`build`] for pieces of up to [`KEPT`] rows, whose state is kept after every row: word
/// `KEPT r + j` of the table is the unit of the state after row `j` of piece `r`, and one output
/// for each `j` is live in that row alone.
pub(super) fn each_row(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = build(need)?;
    let words = KEPT as i64;
    let to = |w: &WordWire| w.buffer == BufferIxWire(TO);
    let placed = |a: &mut AffineWire, j: i64| {
        for (_, w) in a.words.iter_mut().filter(|(_, w)| to(w)) {
            w.index.terms.iter_mut().for_each(|(k, _)| *k *= words);
            w.index.constant += j;
        }
    };
    let at = |v: &ViewWire, j: i64| {
        let mut v = v.clone();
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| placed(&mut c.offset, j));
        v
    };
    let event = &mut b.contract.events[0];
    let by_word = |v: &ViewWire| {
        v.cells
            .iter()
            .flat_map(|c| &c.offset.words)
            .any(|(_, w)| to(w))
    };
    let each = |v: &ViewWire| {
        if by_word(v) {
            (0..words).map(|j| at(v, j)).collect()
        } else {
            vec![v.clone()]
        }
    };
    event.writes = event.writes.iter().flat_map(each).collect();
    // What is said of a word of the table is said of all of them, over entries that follow each
    // other.
    let all = lin(words * need.bucket.requests as i64, &[]);
    for a in &mut event.int_pre {
        match a {
            AssertWire::AllHold {
                bounds, conclusion, ..
            } if conclusion.words.iter().any(|(_, w)| to(w)) => {
                *bounds = vec![all.clone()];
            }
            AssertWire::Distinct { bounds, .. } => *bounds = vec![all.clone()],
            AssertWire::Apart { left, .. } => left.bounds = vec![all.clone()],
            _ => {}
        }
    }
    let kept = b.contract.outputs.remove(0);
    let [last] = &kept.live[..] else {
        return Err("a class without pieces");
    };
    let start = |k: i64, j: i64| {
        let mut a = last.clone();
        a.linear = lin(-k * j, &[(k, VarWire::Dim(0))]);
        a.words[0].0 = -k;
        a.words[0].1.index.constant -= 1;
        a
    };
    let name = b.binding.outputs[0].clone();
    for j in 0..words {
        let live = vec![start(1, j), start(-1, j)];
        let mut view = at(&kept.view, j);
        view.guards.splice(0..1, live.clone());
        // The last row's output first: the plan's facts are in the rows' order all the same.
        b.contract.outputs.insert(
            0,
            OutputWire {
                view,
                live,
                ..kept.clone()
            },
        );
        if j > 0 {
            b.binding.outputs.insert(0, name.clone());
        }
    }
    b.buffers[TO as usize].bytes = b.buffers[TO as usize].bytes.map(|n| n * KEPT);
    Ok(b)
}

/// `one` for a piece of each of the `batch` requests: a token row is pinned to the request `r`,
/// coordinate 3, whose piece it is in.
fn pieces(mut one: BuiltWire, batch: &LinearWire, room: u64) -> BuiltWire {
    let row = |k| dim(k, 0);
    let start =
        |constant, k, next| table_word(constant, k, STARTS, lin(next, &[(1, VarWire::Dim(3))]));
    let plus = |a: AffineWire, linear: LinearWire| AffineWire {
        linear: lin(a.linear.constant, &linear.terms),
        ..a
    };
    let own = vec![
        plus(start(0, -1, 0), row(1)),
        plus(start(-1, 1, 1), row(-1)),
    ];
    let pin = Some(PinWire {
        guards: own.clone(),
        count: batch.clone(),
    });
    let live = one.contract.items.linear.clone();
    // The batched request's words are read at the pinned coordinate.
    let moved = |a: &AffineWire| {
        let mut a = a.clone();
        a.words.iter_mut().for_each(|(_, w)| w.index = dim(1, 3));
        a
    };
    let pinned = |v: &ViewWire| {
        let mut v = v.clone();
        (v.rank, v.bounds[0]) = (4, live.clone());
        v.bounds.push(batch.clone());
        v.guards = own
            .iter()
            .cloned()
            .chain(v.guards.iter().map(moved))
            .collect();
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| c.offset = moved(&c.offset));
        v
    };
    let c = &mut one.contract;
    c.events[0].int_pre.extend(rows_of(batch, &live, room));
    // The launch looks through every row start for the piece that a row is in.
    let mut starts = c.inputs[0].view.clone();
    (starts.rank, starts.guards) = (3, vec![]);
    starts.bounds = vec![lin(room as i64 + 1, &[]), lin(1, &[]), lin(1, &[])];
    starts.cells = vec![CellWire {
        buffer: BufferIxWire(STARTS),
        offset: AffineWire {
            linear: dim(4, 0),
            words: vec![],
        },
        width: 4,
    }];
    c.events[0].reads.push(starts);
    let old = &mut c.inputs[0];
    (old.view, old.members, old.pin) = (pinned(&old.view), moved(&old.members), pin.clone());
    let new = &mut c.outputs[0];
    (new.view, new.pin, new.live) = (
        pinned(&new.view),
        pin.clone(),
        vec![plus(start(1, -1, 1), row(1))],
    );
    // The view says first that the row is its piece's last.
    new.view.guards.insert(0, new.live[0].clone());
    // Both operators read the value that the row before made, body node 0, but in the piece's first
    // row.
    let cont = plus(start(-1, -1, 0), row(1));
    c.body.iter_mut().for_each(|n| {
        n.args[0] = OperandWire::Carry {
            init: 0,
            body: 0,
            cont: cont.clone(),
        }
    });
    // The contract macro puts the pin into the name of a pinned output as well.
    one.binding.outputs[0].pin = pin.clone();
    let name = &mut one.binding.inputs[0];
    (name.index, name.pin) = (start(0, 1, 0), pin);
    one
}

/// Whose the `rows` token rows are: the `batch` requests' pieces stand one after the other from row
/// 0 to the last, and each request has one row at least, so that some row leaves its state. The
/// table has `room` for so many requests, is 0 at least in each place, and never decreases: the
/// kernel library says both of the whole table too (`run_starts`).
fn rows_of(batch: &LinearWire, rows: &LinearWire, room: u64) -> [AssertWire; 6] {
    let hold = |bounds: Vec<LinearWire>, conclusion| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion,
    };
    let each = || vec![batch.clone()];
    let all = || vec![lin(room as i64, &[])];
    let next = || lin(1, &[(1, VarWire::Dim(0))]);
    let minus = |l: &LinearWire| LinearWire {
        terms: l.terms.iter().map(|(k, v)| (-k, v.clone())).collect(),
        ..l.clone()
    };
    let with = |a: AffineWire, linear: LinearWire| AffineWire { linear, ..a };
    let mut grows = table_word(-1, 1, STARTS, next());
    grows.words.extend(word(0, -1, STARTS).words);
    let rises = AffineWire {
        linear: lin(0, &[]),
        words: grows.words.clone(),
    };
    [
        hold(all(), rises),
        hold(all(), word(0, 1, STARTS)),
        hold(vec![], table_word(0, -1, STARTS, lin(0, &[]))),
        hold(each(), grows),
        hold(
            each(),
            with(table_word(0, -1, STARTS, next()), rows.clone()),
        ),
        hold(
            vec![],
            with(table_word(0, 1, STARTS, batch.clone()), minus(rows)),
        ),
    ]
}
