//! A stand-in for the contract of a kernel that computes a layer's shared expert as one more pick
//! of the routed ones: it takes the shared expert's matrices from after the routed experts' own, in
//! the same buffers. It says what the kernel's contract says of its inputs and its one result, in
//! one launch that no code stands behind, so the tests can ask what a plan does with it. The sizes
//! are the need's, the numbers f32.
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::{
    AffineWire, ArgWire, BindingWire, BodyNodeWire, CellWire, ContractWire, EventWire, LaunchWire,
    LinearWire, NodeIdWire, OperandWire, OutputWire, PortWire, TargetWire, VarWire, ViewWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{
    KernelBuild, BufferRoleWire, BuiltWire, CoversWire, ItemFormWire, KernelEntryWire, NeedWire,
    OpPatternWire, PartPatternWire, BatchBucketWire, StepsWire, WordRuleWire,
};

/// The operators it covers, from the cut of the routed gates to the sum with the shared expert's
/// result, each with the number of its words.
pub const COVERED: [(&str, usize); 14] = [
    ("coral/slice", 4),
    ("coral/slice", 4),
    ("coral/expert-product", 9),
    ("coral/expert-product", 9),
    ("coral/gated-silu", 2),
    ("coral/expert-product", 9),
    ("coral/expert-sum", 3),
    ("coral/matmul", 4),
    ("coral/matmul", 4),
    ("coral/gated-silu", 2),
    ("coral/matmul", 4),
    ("coral/matmul", 4),
    ("coral/gated-sigmoid", 3),
    ("coral/add", 3),
];

/// The buffer with every gate and up matrix, and the one with every down matrix.
pub const GATE_UP: u64 = 3;
/// See [`GATE_UP`].
pub const DOWN: u64 = 4;
/// The unit's own list of picks, the shared expert's the last of each row, and the list of their
/// weights.
pub const PICKS: u64 = 7;
/// See [`PICKS`].
pub const SHARES: u64 = 8;
/// A matrix that does not lie after the routed ones.
const APART: u64 = 9;

/// The shared expert after the routed ones, its gate before its up, as an expert's own are.
pub const AFTER_ROUTED: usize = 0;
/// Its up before its gate.
pub const UP_FIRST: usize = 1;
/// In the place of the last routed expert.
pub const ONE_EARLY: usize = 2;
/// Its gate alone right after the routed ones, and its up in a buffer of its own.
pub const UP_APART: usize = 3;
/// Its up alone right after the routed ones, where [`UP_APART`] has the gate, and its gate in a
/// buffer of its own.
pub const GATE_APART: usize = 4;

/// The entry `id` for the classes `rows`, whose contract has the shared expert's matrices at
/// `PLACE`: [`AFTER_ROUTED`] or one of the others beside it.
#[must_use]
pub fn entry<const PLACE: usize>(
    id: &str,
    target: &str,
    buckets: &[BatchBucketWire],
) -> KernelEntryWire {
    let op = |(op, words): (&str, usize)| OpPatternWire {
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        op: op.to_string(),
        words: vec![WordRuleWire::Any; words],
        len: WordRuleWire::Any,
    };
    let covers = CoversWire {
        target: target.to_string(),
        ops: COVERED.map(op).to_vec(),
        buckets: buckets.to_vec(),
        items: vec![ItemFormWire::Row],
        parts: vec![PartPatternWire::Whole],
        followed_by: None,
    };
    KernelEntryWire {
        id: id.to_string(),
        covers,
        build: KernelBuild::Whole(contract::<PLACE>),
    }
}

/// One input or the result: its buffer, how many numbers come before it there, how many it has,
/// whether each row has its own, and its format.
struct Held {
    buffer: u64,
    from: u64,
    len: u64,
    each_row: bool,
    format: (&'static str, u64),
}

fn linear(constant: u64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant: constant as i64,
        terms,
        stride_terms: vec![],
    }
}

fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

impl Held {
    fn view(&self, rows: LinearWire, codec: u64) -> ViewWire {
        let width = self.format.1;
        let mut terms = vec![(width as i64, VarWire::Dim(2))];
        if self.each_row {
            terms.insert(0, ((width * self.len) as i64, VarWire::Dim(0)));
        }
        let cell = CellWire {
            buffer: BufferIxWire(self.buffer),
            offset: plain(linear(width * self.from, terms)),
            width,
        };
        let bounds = vec![rows, linear(1, vec![]), linear(self.len, vec![])];
        ViewWire {
            rank: 3,
            bounds,
            guards: vec![],
            cells: vec![cell],
            write_units: vec![],
            codec,
            lane: linear(0, vec![]),
        }
    }

    fn target(&self, node: &NodeIdWire) -> TargetWire {
        let (group, index) = if self.each_row {
            row()
        } else {
            (constant(-1), constant(0))
        };
        TargetWire {
            node: node.clone(),
            group,
            index,
            element: plain(linear(0, vec![(1, VarWire::Dim(2))])),
            pin: None,
        }
    }
}

fn constant(c: i64) -> AffineWire {
    plain(LinearWire {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    })
}

/// The key of a row's own step.
fn row() -> (AffineWire, AffineWire) {
    (constant(-2), plain(linear(0, vec![(1, VarWire::Dim(0))])))
}

fn contract<const PLACE: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let covered = need
        .ops
        .get(..COVERED.len())
        .ok_or("the need lists fewer ops than the entry covers")?;
    let product = &need
        .op_spec(&covered[2])
        .ok_or("an op of the need is not in the policy table")?
        .attributes;
    let [experts, picks, hidden, inner] = [0, 1, 2, 3].map(|i| product[i]);
    let (number, id) = (("coral/f32", 4), ("coral/i64", 8));
    let shared = &need
        .op_spec(&covered[7])
        .ok_or("an op of the need is not in the policy table")?
        .attributes;
    if shared[1..3] != [inner, hidden] {
        return Err(
            "the shared expert has another size than a routed one, so it is no pick of theirs",
        );
    }
    let one = inner * hidden;
    let after = if PLACE == ONE_EARLY {
        experts - 1
    } else {
        experts
    };
    let [gate, up] = match PLACE {
        UP_FIRST => [1, 0],
        GATE_APART => [0, 0],
        _ => [0, 1],
    };
    let each = |buffer, len, format| Held {
        buffer,
        from: 0,
        len,
        each_row: true,
        format,
    };
    let weight = |buffer, from, len| Held {
        buffer,
        from,
        len,
        each_row: false,
        format: number,
    };
    // In the order in which the ops first name them.
    let inputs = [
        weight(GATE_UP, 0, 2 * experts * one),
        each(0, hidden, number),
        each(1, picks, id),
        weight(DOWN, 0, experts * one),
        each(2, picks, number),
        if PLACE == GATE_APART {
            weight(APART, 0, one)
        } else {
            weight(GATE_UP, (2 * after + gate) * one, one)
        },
        if PLACE == UP_APART {
            weight(APART, 0, one)
        } else {
            weight(GATE_UP, (2 * after + up) * one, one)
        },
        weight(DOWN, after * one, one),
        weight(5, 0, hidden),
    ];
    let out = each(6, hidden, number);
    let scratch = [each(PICKS, picks + 1, id), each(SHARES, picks + 1, number)];

    let mut sources: Vec<&NodeIdWire> = vec![];
    let mut body = vec![];
    for (at, o) in covered.iter().enumerate() {
        let mut args = vec![];
        for n in &o.inputs {
            let before = (0u64..).zip(&covered[..at]).find(|(_, b)| b.node == *n);
            let known = (0u64..)
                .zip(&sources)
                .find(|(_, s)| **s == n)
                .map(|(s, _)| s);
            args.push(match (before, known) {
                (Some((b, _)), _) => OperandWire::Body(b),
                (None, Some(s)) => OperandWire::Input(s),
                (None, None) => {
                    sources.push(n);
                    OperandWire::Input(sources.len() as u64 - 1)
                }
            });
        }
        body.push(BodyNodeWire {
            op: o.op,
            args,
            len: constant(o.len as i64),
        });
    }
    if sources.len() != inputs.len() {
        return Err("the kernel takes another number of different inputs");
    }
    let live = need
        .param("rows")
        .ok_or("the frame lacks the parameter 'rows'")?;
    let rows = || linear(0, vec![(1, VarWire::Param(live))]);
    let class = need.bucket.tokens;
    let codec = |h: &Held| {
        need.codec(h.format.0, &[])
            .ok_or("the plan lists no codec for a number format of the kernel")
    };
    let read = |h: &Held, rows| Ok::<_, &'static str>(h.view(rows, codec(h)?));
    let written = |h: &Held, rows| {
        read(h, rows).map(|v| ViewWire {
            write_units: v.cells.clone(),
            ..v
        })
    };
    let all = || linear(class, vec![]);

    let mut roles = vec![
        "x", "ids", "weights", "gate_up", "down", "share", "out", "picks", "shares",
    ];
    if PLACE == UP_APART || PLACE == GATE_APART {
        roles.push("apart");
    }
    let buffers = (0u64..).zip(&roles).map(|(buffer, role)| {
        let of = inputs
            .iter()
            .chain([&out])
            .chain(&scratch)
            .filter(|h| h.buffer == buffer);
        let bytes = of
            .map(|h| h.format.1 * (h.from + h.len) * if h.each_row { class } else { 1 })
            .max();
        let (scratch, buffer) = (buffer == PICKS || buffer == SHARES, BufferIxWire(buffer));
        BufferRoleWire {
            buffer,
            role: role.to_string(),
            bytes,
            scratch,
            rank: None,
            persistent: false,
        }
    });
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: vec![0xF0 + PLACE as u8; 32],
        grid: [class, 1, 1].map(|n| constant(n as i64)).to_vec(),
        block: vec![constant(1); 3],
        peer: None,
        args: (0..roles.len() as u64)
            .map(|b| ArgWire::Ptr {
                buffer: BufferIxWire(b),
                offset: constant(0),
            })
            .collect(),
        comm: None,
    };
    let port = |view| PortWire {
        view,
        members: constant(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let last = &covered[covered.len() - 1];
    let (item_group, item_index) = row();
    Ok(BuiltWire {
        origin: None,
        run_first: None,
        contract: ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: inputs
                    .iter()
                    .map(|h| read(h, all()))
                    .collect::<Result<_, _>>()?,
                writes: [&out]
                    .into_iter()
                    .chain(&scratch)
                    .map(|h| written(h, all()))
                    .collect::<Result<_, _>>()?,
                int_pre: vec![],
                int_post: vec![],
            }],
            items: plain(rows()),
            inputs: inputs
                .iter()
                .map(|h| read(h, rows()).map(port))
                .collect::<Result<_, _>>()?,
            outputs: vec![OutputWire {
                view: written(&out, rows())?,
                source: OperandWire::Body(body.len() as u64 - 1),
                live: vec![],
                pin: None,
            }],
            body,
        },
        binding: BindingWire {
            body_nodes: covered.iter().map(|o| o.node.clone()).collect(),
            item_group,
            item_index,
            inputs: inputs
                .iter()
                .zip(sources)
                .map(|(h, n)| h.target(n))
                .collect(),
            outputs: vec![out.target(&last.node)],
        },
        buffers: buffers.collect(),
    })
}
