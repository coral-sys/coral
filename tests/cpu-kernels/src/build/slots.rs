//! The contracts of the kernels that make a state from the last step's: one launch gives the new
//! state and a result for one row of each request. The need's store has one state a unit
//! (`coral_plan_schema::kernel::StateShapeWire`): row `t` reads the state in unit `from[t]` where
//! `has[t]` is 1, else no cell, and writes the new one to unit `to[t]`. The two are one where a
//! request goes on in its own unit. Else no request writes the unit that is read: it is a state
//! that several may go on from. The served kernels say the same_node (`written_rows` and
//! `rows_started_from` of std/kernels/contract-parts). The kernels read every row before they write
//! one. The old state is a port of the state's own node, one step back (group -3); the new one is
//! an output of the same_node node.
//!
//! Where a step takes several rows of a request the same_node operators have other kernels, whose
//! contracts are made of these ([`super::runs`]).
use super::paged::{affine, i32_at, number, table_view};
use super::*;

/// The roles of the words, one a request: the unit that it reads, the one that it writes, and 1
/// where it has a state.
const FROM: &str = "from";
const TO: &str = "to";
const HAS: &str = "has";

const ROW: VarWire = VarWire::Dim(0);
const PLACE: VarWire = VarWire::Dim(2);

/// What a kernel reads beside the state: how it lies, and the node.
struct Input<'a>(Slot, &'a NodeIdWire);

fn of(constant: i64, terms: Vec<(i64, VarWire)>, words: Vec<(i64, WordWire)>) -> AffineWire {
    affine(linear(constant, terms), words)
}

/// `value >= 0` for each row below `bound` that `guards` leave.
fn each(bound: LinearWire, guards: Vec<AffineWire>, value: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards,
        conclusion: value,
    }
}

/// The buffers of the words, and the counts that the facts on them name.
pub(super) struct Words {
    pub(super) from: BufferIxWire,
    pub(super) to: BufferIxWire,
    pub(super) has: BufferIxWire,
    /// The live rows, each of a request of its own.
    pub(super) live: ParamIxWire,
    /// The class's rows, and the store's units.
    pub(super) class: u64,
    pub(super) store: u64,
}

impl Words {
    pub(super) fn live(&self) -> LinearWire {
        linear(0, vec![(1, VarWire::Param(self.live))])
    }

    /// `constant + sign *` row `t`'s word of `table`.
    fn at(&self, constant: i64, sign: i64, table: BufferIxWire) -> AffineWire {
        of(
            constant,
            vec![],
            vec![(sign, i32_at(table, linear(0, vec![(1, ROW)])))],
        )
    }

    /// The last unit less row `t`'s in `table`.
    fn below(&self, table: BufferIxWire) -> AffineWire {
        self.at(self.store as i64 - 1, -1, table)
    }

    /// `-1`, more row `t`'s word of `high`, less its word of `low`.
    fn over(&self, high: BufferIxWire, low: BufferIxWire) -> AffineWire {
        let word = |sign, table| (sign, i32_at(table, linear(0, vec![(1, ROW)])));
        of(-1, vec![], vec![word(1, high), word(-1, low)])
    }

    /// Row `t` has a state, and its unit is one of the store's. The words' facts say the last two
    /// of every row; a port states them too, since the plan's entry has the port's own text and no
    /// fact there may speak of a staged word (one that the record's upload writes).
    fn held(&self) -> Vec<AffineWire> {
        vec![
            self.at(-1, 1, self.has),
            self.at(0, 1, self.from),
            self.below(self.from),
        ]
    }

    /// The state in the unit that `table` names for row `t`, `len` numbers, for the rows that
    /// `guards` leave.
    fn state(
        &self,
        (store, table): (BufferIxWire, BufferIxWire),
        len: u64,
        guards: Vec<AffineWire>,
        codec: u64,
    ) -> ViewWire {
        let place = self.at(0, 4 * len as i64, table).words;
        let cell = || CellWire {
            buffer: store,
            offset: of(0, vec![(4, PLACE)], place.clone()),
            width: 4,
        };
        ViewWire {
            rank: 3,
            bounds: vec![self.live(), linear(1, vec![]), linear(len as i64, vec![])],
            guards,
            cells: vec![cell()],
            write_units: vec![cell()],
            codec,
            lane: linear(0, vec![]),
        }
    }

    /// What the words must say. Every row names units of the store, and has a state or none. Unit 0
    /// is nobody's, so no live row names it. No two requests write one unit, and none reads one
    /// that another writes: its own it may. After the live rows both units are 0, by which the
    /// kernels skip a row. The range is said of every row, and not once more of those with a state:
    /// a kernel is given the units of every row, and a bound under a guard is of no use to a reader
    /// that lacks the guard.
    fn facts(&self) -> Vec<AssertWire> {
        let whole = || linear(self.class as i64, vec![]);
        let mut facts = vec![
            each(whole(), vec![], self.at(0, 1, self.has)),
            each(whole(), vec![], self.at(1, -1, self.has)),
        ];
        for table in [self.from, self.to] {
            facts.push(each(whole(), vec![], self.at(0, 1, table)));
            facts.push(each(whole(), vec![], self.below(table)));
            facts.push(each(self.live(), vec![], self.at(-1, 1, table)));
        }
        let units = |table, guards| FamilyWire {
            rank: 1,
            bounds: vec![self.live()],
            guards,
            value: self.at(0, 1, table),
        };
        let FamilyWire {
            rank,
            bounds,
            guards,
            value,
        } = units(self.to, vec![]);
        facts.push(AssertWire::Distinct {
            rank,
            bounds,
            guards,
            value,
        });
        for other in [self.over(self.to, self.from), self.over(self.from, self.to)] {
            facts.push(AssertWire::Apart {
                left: units(self.to, vec![]),
                right: units(self.from, vec![other]),
            });
        }
        for (table, sign) in [(self.from, 1), (self.from, -1), (self.to, 1), (self.to, -1)] {
            let after = i32_at(
                table,
                linear(0, vec![(1, ROW), (1, VarWire::Param(self.live))]),
            );
            let rest = linear(self.class as i64, vec![(-1, VarWire::Param(self.live))]);
            facts.push(each(rest, vec![], of(0, vec![], vec![(sign, after)])));
        }
        facts
    }
}

/// The contract of a kernel of two ops: a state of `state` numbers a request, made of the old one
/// and `inputs`, and a result of `result` numbers a row. The buffers are the inputs, the store, the
/// words `from`, `to` and `has`, and the result, in this order. `args` are the operands of each op:
/// input 0 is the old state, and input `i + 1` is `inputs[i]`. `runs`: the kernel is one for
/// several rows a request.
fn stateful(
    need: &NeedWire<'_>,
    code: &Code,
    inputs: &[Input<'_>],
    (state, result): (u64, u64),
    args: (Vec<OperandWire>, Vec<OperandWire>),
    (extra, runs): (&[u64], bool),
) -> Result<BuiltWire, &'static str> {
    let ((made, _), (read, _)) = (op(need, 0)?, op(need, 1)?);
    let slots = need.state_layout.ok_or("the need gives no state layout")?;
    let units = slots.units.ok_or("the store has pages, no states")?;
    if slots.cells_per_unit != 1
        || slots.unit_stride_bytes != 4 * state
        || (need.bucket.requests < need.bucket.tokens) != runs
    {
        return Err("the store has no such states, or the kernel is for steps of another form");
    }
    if made.len != state || read.len != result {
        return Err("an op's words and its value's length disagree");
    }
    let tokens = need
        .param("rows")
        .ok_or("the frame has no parameter 'rows'")?;
    let live = if runs {
        need.param("requests")
            .ok_or("the frame has no parameter 'requests'")?
    } else {
        tokens
    };
    let steps = need.bucket.tokens;
    let (f32, u32) = (number(need, Format::F32)?, number(need, Format::U32)?);
    let at = |i: usize| BufferIxWire((inputs.len() + i) as u64);
    let (store, out) = (at(0), at(4));
    let w = Words {
        from: at(1),
        to: at(2),
        has: at(3),
        live,
        class: need.bucket.requests,
        store: units,
    };
    let frame = Frame {
        live: tokens,
        picks: None,
    };
    let rows_live = || linear(0, vec![(1, VarWire::Param(tokens))]);
    let whole = || linear(steps as i64, vec![]);
    let own = |n: &NodeIdWire, group: i64| TargetWire {
        node: node(n),
        group: plain(linear(group, vec![])),
        index: plain(linear(0, vec![(1, ROW)])),
        element: plain(linear(0, vec![(1, PLACE)])),
        pin: None,
    };
    let port = |view: ViewWire, members: AffineWire| PortWire {
        view: reading(view),
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let old = w.state((store, w.from), state, w.held(), f32);
    let new = w.state((store, w.to), state, vec![], f32);
    let (mut reads, mut ports, mut targets) = (
        vec![],
        vec![port(old.clone(), w.at(0, 1, w.has))],
        vec![own(&made.node, -3)],
    );
    let mut bytes = vec![];
    for (i, Input(slot, from)) in inputs.iter().enumerate() {
        let b = BufferIxWire(i as u64);
        reads.push(view(slot, b, whole(), &frame, f32));
        ports.push(port(
            view(slot, b, rows_live(), &frame, f32),
            constant_affine(1),
        ));
        let shared = slot.shape == Shape::Shared;
        targets.push(match shared {
            true => TargetWire {
                index: constant_affine(0),
                ..own(from, -1)
            },
            false => own(from, -2),
        });
        bytes.push((slot.role, 4 * slot.len * if shared { 1 } else { steps }));
    }
    reads.push(old);
    // The words are i32; these views name no value, only the bytes.
    reads.extend([w.from, w.to, w.has].map(|b| table_view(b, w.class, Format::U32, u32)));
    bytes.extend([
        ("state", units * 4 * state),
        (FROM, 4 * w.class),
        (TO, 4 * w.class),
        (HAS, 4 * w.class),
        ("out", 4 * result * steps),
    ]);
    let answer = view(&rows("out", result), out, rows_live(), &frame, f32);
    let pointers = (0..bytes.len() as u64).map(|b| ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: constant_affine(0),
    });
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: code.digest().to_vec(),
        grid: vec![
            constant_affine(steps),
            constant_affine(1),
            constant_affine(1),
        ],
        block: vec![constant_affine(1), constant_affine(1), constant_affine(1)],
        peer: None,
        comm: None,
        args: pointers.chain(consts(extra)).collect(),
    };
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes: vec![new.clone(), answer.clone()],
        int_pre: w.facts(),
        int_post: vec![],
    };
    let (first, second) = args;
    let body = [(made, first), (read, second)].map(|(o, args)| BodyNodeWire {
        op: o.op,
        args,
        len: constant_affine(o.len),
    });
    let output = |view, j| OutputWire {
        view,
        source: OperandWire::Body(j),
        live: vec![],
        pin: None,
    };
    let contract = ContractWire {
        events: vec![event],
        items: plain(rows_live()),
        inputs: ports,
        body: body.into(),
        outputs: vec![output(new, 0), output(answer, 1)],
    };
    let binding = BindingWire {
        body_nodes: vec![node(&made.node), node(&read.node)],
        item_group: plain(linear(-2, vec![])),
        item_index: own(&made.node, -2).index,
        inputs: targets,
        outputs: vec![own(&made.node, -2), own(&read.node, -2)],
    };
    let role = |(b, (role, bytes)): (usize, (&str, u64))| BufferRoleWire {
        buffer: BufferIxWire(b as u64),
        role: role.to_string(),
        bytes: Some(bytes),
        scratch: false,
        rank: None,
        persistent: false,
    };
    let one = BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers: bytes.into_iter().enumerate().map(role).collect(),
    };
    if runs {
        super::runs::of_runs(one, &w, tokens, u32)
    } else {
        Ok(one)
    }
}

const ORDER: &str = "the ops are not a state from its own last value and what is read of it";

/// The gated delta step and its read. `runs`: for several rows a request.
pub(crate) fn gated_delta(
    need: &NeedWire<'_>,
    code: &Code,
    runs: bool,
) -> Result<BuiltWire, &'static str> {
    let ((made, w), (read, r)) = (op(need, 0)?, op(need, 1)?);
    let ([own, y, b, a, a_log, dt_bias], [new, again]) = (&made.inputs[..], &read.inputs[..])
    else {
        return Err(ORDER);
    };
    let ([heads, v_heads, k, v, ..], true) = (
        w,
        same_node(own, &made.node) && same_node(new, &made.node) && same_node(y, again),
    ) else {
        return Err(ORDER);
    };
    if r.get(..w.len()) != Some(w) || *heads == 0 || v_heads % heads != 0 {
        return Err(
            "the two ops are of other sizes, or the value heads are no multiple of the key heads",
        );
    }
    let inputs = [
        Input(rows("qkv", 2 * heads * k + v_heads * v), y),
        Input(rows("beta", *v_heads), b),
        Input(rows("alpha", *v_heads), a),
        Input(shared("a_log", *v_heads), a_log),
        Input(shared("dt_bias", *v_heads), dt_bias),
    ];
    let args = (
        (0..6).map(OperandWire::Input).collect(),
        vec![OperandWire::Body(0), OperandWire::Input(1)],
    );
    stateful(
        need,
        code,
        &inputs,
        (v_heads * v * k, v_heads * v),
        args,
        (w, runs),
    )
}

/// The short convolution: what it keeps, then its result, which reads what the step before kept.
/// `runs`: for several rows a request.
pub(crate) fn short_conv(
    need: &NeedWire<'_>,
    code: &Code,
    runs: bool,
) -> Result<BuiltWire, &'static str> {
    let ((kept, w), (step, r)) = (op(need, 0)?, op(need, 1)?);
    let ([own, x], [old, again, weight]) = (&kept.inputs[..], &step.inputs[..]) else {
        return Err(ORDER);
    };
    let ([dim, taps], true) = (
        w,
        same_node(own, &kept.node) && same_node(old, &kept.node) && same_node(x, again),
    ) else {
        return Err(ORDER);
    };
    if r.get(..2) != Some(w) {
        return Err("the two ops are of other sizes");
    }
    let inputs = [
        Input(rows("x", *dim), x),
        Input(shared("weight", dim * (taps + 1)), weight),
    ];
    let args = (
        vec![OperandWire::Input(0), OperandWire::Input(1)],
        (0..3).map(OperandWire::Input).collect(),
    );
    stateful(need, code, &inputs, (dim * taps, *dim), args, (w, runs))
}
