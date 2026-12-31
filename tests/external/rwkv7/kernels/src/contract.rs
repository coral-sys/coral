//! The contract of a kernel here, as Coral's plan data: what one launch reads and writes for each
//! row, and which values of the graph those are. One function writes the contract of every kernel
//! here and of the outside Mamba-2's, from the covered operators and how each of their inputs lies.
//!
//! Item `t` is row `t` of the record. Its name is group -2 and its own number; a weight's is group
//! -1, the step that loaded it; and the state that a row finds has group -3, the step before the
//! row's own. A request keeps its state in one unit of a store: the words `unit` and `has` say
//! which, and whether there is one.
//!
//! **Pieces.** In a class with more tokens than requests each request has several rows, its piece:
//! rows `starts[r]` up to `starts[r + 1]` are those of request `r`. The words `unit` and `has` are
//! then a request's, not a row's. A row goes on from what the row before it made, and the first one
//! of a piece from the request's unit. The state after the last row is what the unit gets.
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire, NeedOpWire, NeedWire, StepsWire};

/// How an input of an operator lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lies {
    /// A row of the record.
    Row,
    /// The same numbers for every row.
    Shared,
    /// What the step before left.
    Before,
}

/// An operator that a kernel covers: how its inputs lie, and the lengths that its words give, of
/// its inputs and of its result.
pub struct Covered {
    pub lies: &'static [Lies],
    pub takes: Vec<u64>,
    pub gives: u64,
}

const ROW: VarWire = VarWire::Dim(0);
/// The request whose piece a token row is in.
const REQUEST: VarWire = VarWire::Dim(PINNED_DIM);
const NUMBER: VarWire = VarWire::Dim(2);
/// The port of a kernel's old state.
const OLD: OperandWire = OperandWire::Input(0);

fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn whole(n: u64) -> LinearWire {
    linear(n as i64, vec![])
}

fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

/// Word `t` of a table of 32-bit words, `more` after it.
fn word(table: BufferIxWire, more: LinearWire) -> WordWire {
    let LinearWire {
        constant,
        mut terms,
        ..
    } = more;
    terms.insert(0, (1, ROW));
    WordWire {
        buffer: table,
        index: linear(constant, terms),
        kind: WordKindWire::I32,
    }
}

/// `constant + by *` row `t`'s word of `table`.
fn said(constant: i64, by: i64, table: BufferIxWire) -> AffineWire {
    AffineWire {
        linear: linear(constant, vec![]),
        words: vec![(by, word(table, whole(0)))],
    }
}

/// `value >= 0` for each row below `bound`.
fn each(bound: LinearWire, value: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion: value,
    }
}

/// `len` numbers of 4 bytes for each of `rows`, where `at` says.
fn view(
    buffer: BufferIxWire,
    rows: LinearWire,
    len: u64,
    at: AffineWire,
    guards: Vec<AffineWire>,
    codec: u64,
) -> ViewWire {
    let cell = || CellWire {
        buffer,
        offset: at.clone(),
        width: 4,
    };
    ViewWire {
        rank: 3,
        bounds: vec![rows, whole(1), whole(len)],
        guards,
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: whole(0),
    }
}

/// Where the numbers of a row or of a shared input lie.
fn straight(lies: Lies, len: u64) -> AffineWire {
    let rows = (lies == Lies::Row).then_some((4 * len as i64, ROW));
    plain(linear(0, rows.into_iter().chain([(4, NUMBER)]).collect()))
}

/// A view that is only read.
fn reading(v: ViewWire) -> ViewWire {
    ViewWire {
        write_units: vec![],
        ..v
    }
}

/// The words by which a kernel finds the states, and what must hold of them. They have an entry for
/// each of the `class` requests.
struct Words {
    unit: BufferIxWire,
    has: BufferIxWire,
    /// Where the pieces start, and the parameter that counts the token rows. `None`: a request has
    /// one row, so the rows are the requests.
    pieces: Option<(BufferIxWire, ParamIxWire)>,
    /// The parameter that counts the requests.
    live: ParamIxWire,
    class: u64,
    units: u64,
}

/// `more`, and for each of `words` so many times a word: of which table, and where.
fn sum(more: LinearWire, words: Vec<(i64, BufferIxWire, LinearWire)>) -> AffineWire {
    let word = |(by, buffer, index)| {
        let kind = WordKindWire::I32;
        (
            by,
            WordWire {
                buffer,
                index,
                kind,
            },
        )
    };
    AffineWire {
        linear: more,
        words: words.into_iter().map(word).collect(),
    }
}

/// `a` with each word taken at the row's request.
fn by_request(a: &AffineWire) -> AffineWire {
    let mut a = a.clone();
    for (_, v) in a.words.iter_mut().flat_map(|(_, w)| &mut w.index.terms) {
        if *v == ROW {
            *v = REQUEST;
        }
    }
    a
}

impl Words {
    fn live(&self) -> LinearWire {
        linear(0, vec![(1, VarWire::Param(self.live))])
    }

    /// The last unit less the row's.
    fn room(&self) -> AffineWire {
        said(self.units as i64 - 1, -1, self.unit)
    }

    /// Every request has a unit of the store, and a state or none. No live one has unit 0, and no
    /// two have one unit. After the live ones the unit is 0.
    fn facts(&self) -> Vec<AssertWire> {
        let all = || whole(self.class);
        let mut facts = vec![
            each(all(), said(0, 1, self.has)),
            each(all(), said(1, -1, self.has)),
            each(all(), said(0, 1, self.unit)),
            each(all(), self.room()),
            each(self.live(), said(-1, 1, self.unit)),
            AssertWire::Distinct {
                rank: 1,
                bounds: vec![self.live()],
                guards: vec![],
                value: said(0, 1, self.unit),
            },
        ];
        for by in [1, -1] {
            let after = word(self.unit, self.live());
            let rest = linear(self.class as i64, vec![(-1, VarWire::Param(self.live))]);
            facts.push(each(
                rest,
                AffineWire {
                    linear: whole(0),
                    words: vec![(by, after)],
                },
            ));
        }
        if let Some((starts, rows)) = self.pieces {
            facts.extend(self.whose_rows(starts, rows));
        }
        facts
    }

    /// The pieces of the live requests stand one after the other from row 0 to the last of the
    /// `rows`, and each has a row at least.
    fn whose_rows(&self, starts: BufferIxWire, rows: ParamIxWire) -> Vec<AssertWire> {
        let at = |by, more| (by, starts, linear(more, vec![(1, ROW)]));
        let of_rows = |by| linear(0, vec![(by, VarWire::Param(rows))]);
        let alone = |conclusion| AssertWire::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            conclusion,
        };
        let mut facts = vec![
            each(whole(self.class), sum(whole(0), vec![at(1, 0)])),
            each(whole(self.class), sum(whole(0), vec![at(1, 1), at(-1, 0)])),
            each(whole(self.class), sum(of_rows(1), vec![at(-1, 1)])),
            each(
                self.live(),
                sum(whole(0).plus(-1), vec![at(1, 1), at(-1, 0)]),
            ),
        ];
        for by in [1, -1] {
            facts.push(alone(sum(whole(0), vec![(by, starts, whole(0))])));
            for end in [self.live(), whole(self.class)] {
                facts.push(alone(sum(of_rows(-by), vec![(by, starts, end)])));
            }
        }
        facts
    }

    /// The state of `len` numbers in a request's unit.
    fn state(
        &self,
        store: BufferIxWire,
        len: u64,
        guards: Vec<AffineWire>,
        codec: u64,
    ) -> ViewWire {
        let at = AffineWire {
            linear: linear(0, vec![(4, NUMBER)]),
            words: vec![(4 * len as i64, word(self.unit, whole(0)))],
        };
        view(store, self.live(), len, at, guards, codec)
    }
}

/// How a token row finds its request, where a request has a piece.
struct Pieces {
    starts: BufferIxWire,
    rows: ParamIxWire,
    pin: PinWire,
}

impl Pieces {
    fn of(w: &Words) -> Option<Pieces> {
        let (starts, rows) = w.pieces?;
        let start = |by, more| (by, starts, linear(more, vec![(1, REQUEST)]));
        let row = |constant, by| linear(constant, vec![(by, ROW)]);
        Some(Pieces {
            starts,
            rows,
            pin: PinWire {
                guards: vec![
                    sum(row(0, 1), vec![start(-1, 0)]),
                    sum(row(-1, -1), vec![start(1, 1)]),
                ],
                count: w.live(),
            },
        })
    }

    /// The row where the piece starts, at the row's request.
    fn first(&self) -> AffineWire {
        sum(
            whole(0),
            vec![(1, self.starts, linear(0, vec![(1, REQUEST)]))],
        )
    }

    /// The row is behind the first one of its piece.
    fn goes_on(&self) -> AffineWire {
        sum(
            linear(-1, vec![(1, ROW)]),
            vec![(-1, self.starts, linear(0, vec![(1, REQUEST)]))],
        )
    }

    /// The row is the last one of its piece.
    fn is_last(&self) -> AffineWire {
        sum(
            linear(1, vec![(1, ROW)]),
            vec![(-1, self.starts, linear(1, vec![(1, REQUEST)]))],
        )
    }

    /// `v`, of a request's unit, for each token row of the request, of those that `last` leaves.
    fn view(&self, v: &ViewWire, last: &[AffineWire]) -> ViewWire {
        let mut v = v.clone();
        v.rank = PINNED_DIM + 1;
        v.bounds[0] = linear(0, vec![(1, VarWire::Param(self.rows))]);
        v.bounds.push(self.pin.count.clone());
        v.guards = last
            .iter()
            .chain(&self.pin.guards)
            .cloned()
            .chain(v.guards.iter().map(by_request))
            .collect();
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset = by_request(&c.offset);
        }
        v
    }

    /// The port that finds the old state: a request's, at each row of its piece.
    fn port(&self, one: PortWire) -> PortWire {
        PortWire {
            view: self.view(&one.view, &[]),
            members: by_request(&one.members),
            pin: Some(self.pin.clone()),
            ..one
        }
    }

    /// The output that leaves the new state: the one of the piece's last row.
    fn output(&self, one: OutputWire) -> OutputWire {
        let live = vec![self.is_last()];
        OutputWire {
            view: self.view(&one.view, &live),
            live,
            pin: Some(self.pin.clone()),
            ..one
        }
    }
}

/// The name of a value: the group of its key, and its number there.
fn target(n: &NodeIdWire, group: i64, index: LinearWire) -> TargetWire {
    TargetWire {
        node: n.clone(),
        group: plain(whole(0).plus(group)),
        index: plain(index),
        element: plain(linear(0, vec![(1, NUMBER)])),
        pin: None,
    }
}

trait Plus {
    fn plus(self, more: i64) -> Self;
}

impl Plus for LinearWire {
    fn plus(self, more: i64) -> Self {
        LinearWire {
            constant: self.constant + more,
            ..self
        }
    }
}

/// **The contract of the kernel with code digest `digest` that computes the first operators of
/// `need`, `covered` in their order.** Its arguments are a pointer to each different input, in the
/// order in which the operators name them; for a kernel with a state the store and the words `unit`
/// and `has`; a pointer to each result that is no state; and the words of every operator. The first
/// operator makes the state, if there is one. For pieces the table `starts` stands behind `has`,
/// and the grid has the requests first and the token rows second.
pub fn contract(
    need: &NeedWire<'_>,
    digest: [u8; 32],
    covered: &[Covered],
) -> Result<BuiltWire, &'static str> {
    let ops: &[NeedOpWire] = need
        .ops
        .get(..covered.len())
        .ok_or("the need lists fewer operators than the kernel computes")?;
    if ops
        .iter()
        .any(|o| o.mode != OpModeWire::Compute || o.steps != StepsWire::All)
    {
        return Err("the kernel computes every row and keeps no value beside its state");
    }
    let f32 = need
        .codec("coral/f32", &[])
        .ok_or("the plan has no 32-bit float")?;
    let u32 = need
        .codec("coral/u32", &[])
        .ok_or("the plan has no 32-bit word")?;
    let rows = need
        .param("rows")
        .ok_or("the frame does not count its rows")?;
    let class = need.bucket.tokens;
    let has_state = covered.iter().any(|c| c.lies.contains(&Lies::Before));
    if has_state && class < need.bucket.requests {
        return Err("a class with fewer tokens than requests");
    }
    // The rows are the requests where each has one.
    let in_pieces = has_state && class > need.bucket.requests;
    let live = if in_pieces {
        need.param("requests")
            .ok_or("the frame does not count its requests")?
    } else {
        rows
    };
    let kept = &ops[0];

    // The different inputs, and each operator's operands: a value of this launch, or a port. Port 0
    // is the old state.
    let first = usize::from(has_state);
    let mut sources: Vec<(&NodeIdWire, Lies, u64)> = vec![];
    let mut body = vec![];
    for (at, (o, c)) in ops.iter().zip(covered).enumerate() {
        if o.len != c.gives || o.inputs.len() != c.takes.len() || c.lies.len() < c.takes.len() {
            return Err("an operator's words and its node disagree");
        }
        let mut operands = vec![];
        for ((n, lies), len) in o.inputs.iter().zip(c.lies).zip(&c.takes) {
            let made = ops[..at].iter().position(|b| b.node == *n);
            operands.push(match (lies, made) {
                (Lies::Before, _) if *n == kept.node && *len == kept.len => OLD,
                (Lies::Before, _) => {
                    return Err("the kernel reads the step before of its own state alone")
                }
                (_, Some(made)) => OperandWire::Body(made as u64),
                (_, None) => {
                    let known = sources.iter().position(|s| s.0 == n);
                    let place = known.unwrap_or_else(|| {
                        sources.push((n, *lies, *len));
                        sources.len() - 1
                    });
                    OperandWire::Input((first + place) as u64)
                }
            });
        }
        body.push(BodyNodeWire {
            op: o.op,
            args: operands,
            len: plain(whole(c.gives)),
        });
    }

    let row = || linear(0, vec![(1, ROW)]);
    let all_rows = || linear(0, vec![(1, VarWire::Param(rows))]);
    let at = |i: usize| BufferIxWire(i as u64);
    let n = sources.len();
    let w = Words {
        unit: at(n + 1),
        has: at(n + 2),
        pieces: in_pieces.then_some((at(n + 3), rows)),
        live,
        class: if in_pieces {
            need.bucket.requests
        } else {
            class
        },
        units: need.state_layout.and_then(|s| s.units).unwrap_or(0),
    };
    let pieces = Pieces::of(&w);
    if let Some(p) = &pieces {
        // What a row goes on from is what the row before it made, body node 0, but in the first row
        // of a piece.
        let before = OperandWire::Carry {
            init: 0,
            body: 0,
            cont: p.goes_on(),
        };
        for o in body.iter_mut().flat_map(|b| &mut b.args) {
            if *o == OLD {
                *o = before.clone();
            }
        }
    }
    let (mut roles, mut reads, mut writes) = (vec![], vec![], vec![]);
    let (mut inputs, mut found, mut outputs, mut left) = (vec![], vec![], vec![], vec![]);
    let port = |view, members| PortWire {
        view: reading(view),
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = |view, i| OutputWire {
        view,
        source: OperandWire::Body(i as u64),
        live: vec![],
        pin: None,
    };
    if has_state {
        let layout = need.state_layout.ok_or("the need gives no store")?;
        if layout.units.is_none()
            || layout.cells_per_unit != 1
            || layout.unit_stride_bytes != 4 * kept.len
        {
            return Err("the kernel keeps one state a request in a unit of its own");
        }
        // A port says the range of the unit once more: no fact at a plan's entry may speak of a
        // word that the record brings.
        let old = w.state(
            at(n),
            kept.len,
            vec![said(-1, 1, w.has), said(0, 1, w.unit), w.room()],
            f32,
        );
        let (one, mut name) = (
            port(old.clone(), said(0, 1, w.has)),
            target(&kept.node, -3, row()),
        );
        inputs.push(match &pieces {
            Some(p) => {
                (name.index, name.pin) = (p.first(), Some(p.pin.clone()));
                p.port(one)
            }
            None => one,
        });
        found.push(name);
        reads.push(old);
        let table = |b, words| {
            view(
                b,
                whole(words),
                1,
                plain(linear(0, vec![(4, ROW)])),
                vec![],
                u32,
            )
        };
        reads.extend([table(w.unit, w.class), table(w.has, w.class)]);
        let new = w.state(at(n), kept.len, vec![], f32);
        let (one, mut name) = (output(new.clone(), 0), target(&kept.node, -2, row()));
        outputs.push(match &pieces {
            Some(p) => {
                reads.push(table(p.starts, w.class + 1));
                name.pin = Some(p.pin.clone());
                p.output(one)
            }
            None => one,
        });
        left.push(name);
        writes.push(new);
    }
    for (i, (node, lies, len)) in sources.iter().enumerate() {
        let of = |rows| view(at(i), rows, *len, straight(*lies, *len), vec![], f32);
        inputs.push(port(of(all_rows()), plain(whole(1))));
        found.push(if *lies == Lies::Shared {
            target(node, -1, whole(0))
        } else {
            target(node, -2, row())
        });
        reads.push(of(whole(class)));
        roles.push((
            format!("in{i}"),
            4 * len * if *lies == Lies::Shared { 1 } else { class },
        ));
    }
    if has_state {
        roles.extend([
            ("state".to_string(), w.units * 4 * kept.len),
            ("unit".to_string(), 4 * w.class),
            ("has".to_string(), 4 * w.class),
        ]);
        roles.extend(in_pieces.then(|| ("starts".to_string(), 4 * (w.class + 1))));
    }
    for (i, o) in ops.iter().enumerate().skip(first) {
        let of = |rows| {
            view(
                at(roles.len()),
                rows,
                o.len,
                straight(Lies::Row, o.len),
                vec![],
                f32,
            )
        };
        // A kernel with a state leaves a row alone that is nobody's.
        writes.push(of(if has_state { all_rows() } else { whole(class) }));
        outputs.push(output(of(all_rows()), i));
        left.push(target(&o.node, -2, row()));
        roles.push((format!("out{i}"), 4 * o.len * class));
    }
    let words = ops
        .iter()
        .map(|o| need.op_spec(o).map(|r| r.attributes.clone()))
        .collect::<Option<Vec<_>>>()
        .ok_or("an operator without its words")?;
    let pointers = (0..roles.len()).map(|b| ArgWire::Ptr {
        buffer: at(b),
        offset: plain(whole(0)),
    });
    let scalars = words.concat().into_iter().map(|x| ArgWire::Scalar {
        value: plain(whole(x)),
        width: 8,
    });
    let one = || plain(whole(1));
    let grid = if in_pieces {
        vec![plain(whole(w.class)), plain(whole(class)), one()]
    } else {
        vec![plain(whole(class)), one(), one()]
    };
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: digest.to_vec(),
        grid,
        block: vec![one(), one(), one()],
        peer: None,
        comm: None,
        args: pointers.chain(scalars).collect(),
    };
    let int_pre = if has_state { w.facts() } else { vec![] };
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    };
    let binding = BindingWire {
        body_nodes: ops.iter().map(|o| o.node.clone()).collect(),
        item_group: plain(whole(0).plus(-2)),
        item_index: plain(row()),
        inputs: found,
        outputs: left,
    };
    let role = |(b, (role, bytes)): (usize, (String, u64))| BufferRoleWire {
        buffer: at(b),
        role,
        bytes: Some(bytes),
        scratch: false,
        rank: None,
        persistent: false,
    };
    Ok(BuiltWire {
        origin: None,
        run_first: None,
        contract: ContractWire {
            events: vec![event],
            items: plain(all_rows()),
            inputs,
            body,
            outputs,
        },
        binding,
        buffers: roles.into_iter().enumerate().map(role).collect(),
    })
}
