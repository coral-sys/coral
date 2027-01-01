//! The contracts of this crate's kernels as plan data. Each has one launch in one event; a read of
//! closed blocks has a second event in front, which counts them. Item `t` is row `t`, row `t` of an
//! input or a result is `len` numbers at `t * len`, and an input that every row shares (a weight)
//! has the same_node numbers for every item. Rows that are kept in pages or as a state lie as
//! `paged` and `slots` say. The body is made of the need's own ops, so it says exactly what the
//! model graph says.
//!
//! The key of an item and of its rows is `(-2, t)`, and a weight's is `(-1, 0)`, the step that
//! loaded it.
//!
//! An op that only the steps that emit compute has one item for each of them, `picks` in all. Item
//! `p` is the record's row `pick_rows[p]`, and its key names that row; its inputs were brought
//! together before, so they lie at row `p`.
use super::code::Code;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire, NeedWire, NeedOpWire, StepsWire, SECOND};

pub(super) mod block;
pub(super) mod feed;
pub(super) mod paged;
mod runs;
pub(super) mod slots;
pub mod stored;

/// The byte width of every scalar argument slot.
const SLOT: u64 = 8;

/// The scalar arguments `words`.
pub(super) fn consts(words: &[u64]) -> Vec<ArgWire> {
    words
        .iter()
        .map(|w| ArgWire::Scalar {
            value: constant_affine(*w),
            width: SLOT,
        })
        .collect()
}

/// The scalar argument that holds a frame parameter's value.
pub(super) fn param(p: ParamIxWire) -> ArgWire {
    ArgWire::Scalar {
        value: plain(linear(0, vec![(1, VarWire::Param(p))])),
        width: SLOT,
    }
}

/// The id and the byte width of a number format.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// 32-bit floats.
    F32,
    /// Whole numbers of 32 bits.
    I32,
    /// Whole numbers of 64 bits.
    I64,
    /// Whole numbers of 32 bits, none below 0.
    U32,
    /// 16-bit floats. This and those below stand in no kernel of this crate: a contract has them
    /// where a plan's numbers lie as a checkpoint and a GPU store them ([`stored`]).
    Bf16,
    /// FP8 codes alone.
    Fp8,
    /// Powers of two, a byte each: the scales of codes that lie elsewhere.
    Scales,
    /// Bytes: two FP4 codes in each.
    Bytes,
    /// Bytes from the first number to the second, and a file with another is refused: the scales of
    /// the experts, whose operator says what power of two each is.
    Within([u64; 2]),
    /// Whole numbers of 64 bits with such bounds: the experts that a table names.
    I64Within([u64; 2]),
    /// A weight of FP8 codes with a 32-bit float as the scale of each block of 128 by 128, right
    /// behind them: what a load makes of the file's codes and scales, whatever form the scales have
    /// there.
    Coded {
        /// The rows of codes.
        rows: u64,
        /// The codes of a row.
        cols: u64,
    },
}

impl Format {
    fn id(self) -> &'static str {
        match self {
            Format::F32 => "coral/f32",
            Format::I32 => "coral/i32",
            Format::I64 => "coral/i64",
            Format::U32 => "coral/u32",
            Format::Bf16 => "coral/bf16",
            Format::Fp8 => "coral/fp8-e4m3",
            Format::Scales => "coral/ue8m0",
            Format::Bytes => "coral/u8",
            Format::Within(_) => "coral/u8-within",
            Format::I64Within(_) => "coral/i64-within",
            Format::Coded { .. } => "coral/fp8-e4m3-blk",
        }
    }

    /// The words of its codec: for a coded weight the kind of its scales (0, 32-bit floats), for
    /// bytes and whole numbers that have bounds the two bounds, else none.
    fn words(&self) -> &[u64] {
        match self {
            Format::Coded { .. } => &[0],
            Format::Within(bounds) | Format::I64Within(bounds) => bounds,
            _ => &[],
        }
    }

    /// The bytes of `len` numbers, with their scales.
    pub(super) fn bytes(self, len: u64) -> u64 {
        match self {
            Format::Coded { rows, cols } => len + 4 * rows.div_ceil(CODED) * cols.div_ceil(CODED),
            _ => self.width() * len,
        }
    }

    pub(super) fn width(self) -> u64 {
        match self {
            Format::F32 | Format::I32 | Format::U32 => 4,
            Format::I64 | Format::I64Within(_) => 8,
            Format::Bf16 => 2,
            Format::Fp8
            | Format::Scales
            | Format::Bytes
            | Format::Within(_)
            | Format::Coded { .. } => 1,
        }
    }
}

/// How the numbers of one input or result lie in its buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    /// `len` numbers for each row.
    Rows,
    /// The same_node `len` numbers for every row.
    Shared,
    /// `len` numbers for each row of the record, of which an item reads the ones of its own row.
    Picked,
}

/// The side of a block of codes that one scale covers.
const CODED: u64 = 128;

/// `slot`, whose format may be that of a whole coded weight, for the part of it that a product of
/// `covered` reads: the rows and the columns of codes are the product's.
fn part_of_coded(need: &NeedWire<'_>, covered: &[NeedOpWire], slot: Slot) -> Slot {
    let Format::Coded { rows, cols } = slot.format else {
        return slot;
    };
    // The matrix of a product, of a grouped one, and of the product that experts have beside them.
    let product = |o: &NeedOpWire| {
        let sides = match need.op_spec(o)?.attributes[..] {
            [_, _, width, _, _, _, _, _, _, _, _, _, _, _, shared] => [width, shared],
            [groups, out, cols, ..] => [groups * out, cols],
            _ => return None,
        };
        let [rows, cols] = sides;
        (rows * cols == slot.len).then_some(Format::Coded { rows, cols })
    };
    let part = (rows * cols != slot.len).then(|| covered.iter().find_map(product));
    Slot {
        format: part.flatten().unwrap_or(slot.format),
        ..slot
    }
}

/// One input or result.
#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub(super) role: &'static str,
    pub(super) len: u64,
    pub(super) shape: Shape,
    pub(super) format: Format,
}

/// An input or result of f32 rows.
pub(super) fn rows(role: &'static str, len: u64) -> Slot {
    Slot {
        role,
        len,
        shape: Shape::Rows,
        format: Format::F32,
    }
}

/// An f32 input that every row shares.
pub(super) fn shared(role: &'static str, len: u64) -> Slot {
    Slot {
        shape: Shape::Shared,
        ..rows(role, len)
    }
}

const FEW: &str = "the need lists fewer ops than the entry covers";

/// The covered op at `i` and its attribute words.
pub(super) fn op<'a>(
    need: &'a NeedWire<'_>,
    i: usize,
) -> Result<(&'a NeedOpWire, &'a [u64]), &'static str> {
    let op = need.ops.get(i).ok_or(FEW)?;
    Ok((
        op,
        &need
            .op_spec(op)
            .ok_or("an op of the need is not in the policy table")?
            .attributes,
    ))
}

/// The format of the row numbers at `node`: the model's for a client input, which must be an
/// integer format, and i64 for numbers that a kernel makes, or 32 bits where the plan's own list of
/// formats says so of them.
pub(super) fn row_numbers(need: &NeedWire<'_>, node: &NodeIdWire) -> Result<Format, &'static str> {
    if stored::ask(|s| s.formats.get(&node.base.0) == Some(&Format::I32)) == Some(true) {
        return Ok(Format::I32);
    }
    match need
        .leaf_format(node)
        .map_or(Format::I64.id(), |row| row.id.as_str())
    {
        "coral/i32" => Ok(Format::I32),
        "coral/i64" => Ok(Format::I64),
        _ => Err("the kernel reads row numbers of 32 or 64 signed bits"),
    }
}

fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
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

fn constant_affine(c: u64) -> AffineWire {
    plain(linear(c as i64, vec![]))
}

fn node(n: &NodeIdWire) -> NodeIdWire {
    NodeIdWire {
        base: n.base,
        sub: n.sub,
    }
}

fn same_node(a: &NodeIdWire, b: &NodeIdWire) -> bool {
    a.base == b.base && a.sub == b.sub
}

/// The frame's parameters a contract names.
struct Frame {
    live: ParamIxWire,
    /// The table with each item's row, where item `t` is not row `t`, and the parameter with the
    /// record's rows.
    picks: Option<(BufferIxWire, ParamIxWire)>,
}

impl Frame {
    /// The item's key at row coordinate 0: group and index.
    fn key(&self) -> (AffineWire, AffineWire) {
        let row = (1, VarWire::Dim(0));
        let record = plain(linear(-2, vec![]));
        match self.picks {
            Some((t, _)) => (
                record,
                AffineWire {
                    linear: linear(0, vec![]),
                    words: vec![(1, pick_of(t))],
                },
            ),
            None => (record, plain(linear(0, vec![row]))),
        }
    }
}

/// What a kernel relies on for entry `p`: it names one of the record's rows. Both are `>= 0`.
fn pick_in_record(t: BufferIxWire, rows: ParamIxWire) -> [AffineWire; 2] {
    let affine = |linear, sign| AffineWire {
        linear,
        words: vec![(sign, pick_of(t))],
    };
    [
        affine(linear(0, vec![]), 1),
        affine(linear(-1, vec![(1, VarWire::Param(rows))]), -1),
    ]
}

/// Entry `p` of the table of emitting rows, for coordinate 0.
fn pick_of(table: BufferIxWire) -> WordWire {
    WordWire {
        buffer: table,
        index: linear(0, vec![(1, VarWire::Dim(0))]),
        kind: WordKindWire::I32,
    }
}

fn view(
    slot: &Slot,
    buffer: BufferIxWire,
    count: LinearWire,
    frame: &Frame,
    codec: u64,
) -> ViewWire {
    if let Format::Coded { rows, cols } = slot.format {
        return coded_view(slot.len, [rows, cols], buffer, count, codec);
    }
    let width = slot.format.width();
    let row = (width * slot.len) as i64;
    let coordinate = (slot.shape == Shape::Rows).then_some(0);
    let cell = || {
        let mut terms: Vec<_> = coordinate
            .map(|d| (row, VarWire::Dim(d)))
            .into_iter()
            .collect();
        terms.push((width as i64, VarWire::Dim(2)));
        let picked = frame.picks.filter(|_| slot.shape == Shape::Picked);
        let words = picked.map(|(t, _)| (row, pick_of(t))).into_iter().collect();
        CellWire {
            buffer,
            offset: AffineWire {
                linear: linear(0, terms),
                words,
            },
            width,
        }
    };
    let (cells, write_units) = (vec![cell()], vec![cell()]);
    let guards = match frame.picks {
        Some((t, rows)) if slot.shape == Shape::Picked => pick_in_record(t, rows).into(),
        _ => vec![],
    };
    let bounds = vec![count, linear(1, vec![]), linear(slot.len as i64, vec![])];
    ViewWire {
        rank: 3,
        bounds,
        guards,
        cells,
        write_units,
        codec,
        lane: linear(0, vec![]),
    }
}

/// The view of a weight of codes that every row shares: number `e` is column `c` of row `r`, a code
/// times the scale of its block. Coordinates: item, member, number, row, column, the row's block
/// and its place there, the column's.
fn coded_view(
    len: u64,
    [rows, cols]: [u64; 2],
    buffer: BufferIxWire,
    count: LinearWire,
    codec: u64,
) -> ViewWire {
    let size = |n: u64| linear(n as i64, vec![]);
    let split = |x: u64, at: u64, size: u64| {
        let term = |sign: i64| {
            let of = [(sign, x), (-sign * size as i64, at), (-sign, at + 1)];
            plain(linear(0, of.map(|(k, d)| (k, VarWire::Dim(d))).into()))
        };
        [term(1), term(-1)]
    };
    let (high, wide) = (rows.div_ceil(CODED), cols.div_ceil(CODED));
    let scale = vec![(4 * wide as i64, VarWire::Dim(5)), (4, VarWire::Dim(7))];
    let cell = |linear, width| CellWire {
        buffer,
        offset: plain(linear),
        width,
    };
    let cells = || {
        vec![
            cell(linear(0, vec![(1, VarWire::Dim(2))]), 1),
            cell(linear(len as i64, scale.clone()), 4),
        ]
    };
    let mut bounds = vec![count];
    bounds.extend([1, len, rows, cols, high, CODED, wide, CODED].map(size));
    ViewWire {
        rank: 9,
        bounds,
        guards: [split(2, 3, cols), split(3, 5, CODED), split(4, 7, CODED)].concat(),
        cells: cells(),
        write_units: cells(),
        codec,
        lane: linear(0, vec![]),
    }
}

/// The view of a port: a read has no write units.
fn reading(view: ViewWire) -> ViewWire {
    ViewWire {
        write_units: vec![],
        ..view
    }
}

/// The contract of one kernel whose inputs are the distinct sources of the covered ops, in the
/// order the ops name them, and whose results are the covered ops' values, one each. `extra` are
/// the arguments after the buffers.
pub(super) fn contract(
    need: &NeedWire<'_>,
    code: &Code,
    inputs: &[Slot],
    outputs: &[Slot],
    extra: Vec<ArgWire>,
) -> Result<BuiltWire, &'static str> {
    fused(need, code, inputs, &[], outputs, extra)
}

/// [`contract`] of a kernel that also covers ops whose values it stores nowhere: the first ones,
/// `inside` with the length of each. Only the ops after them read them.
pub(super) fn fused(
    need: &NeedWire<'_>,
    code: &Code,
    inputs: &[Slot],
    inside: &[u64],
    outputs: &[Slot],
    extra: Vec<ArgWire>,
) -> Result<BuiltWire, &'static str> {
    let covered = need.ops.get(..inside.len() + outputs.len()).ok_or(FEW)?;
    if covered.iter().any(|o| o.mode != OpModeWire::Compute) {
        return Err("the kernel computes values and stores none in a state of its own");
    }
    let emitting = covered.iter().any(|o| o.steps == StepsWire::Emitting);
    let role = |r| {
        need.param(r)
            .ok_or("the frame lacks one of the parameters 'rows' and 'picks'")
    };
    let table = BufferIxWire((inputs.len() + outputs.len()) as u64);
    let picks = if emitting {
        Some((table, role("rows")?))
    } else {
        None
    };
    let frame = Frame {
        live: role(if emitting { "picks" } else { "rows" })?,
        picks,
    };
    let class = if emitting {
        need.max_picked_tokens
    } else {
        need.bucket.tokens
    };
    let mut sources: Vec<&NodeIdWire> = vec![];
    let mut body = vec![];
    for (k, (o, len)) in covered
        .iter()
        .zip(inside.iter().copied().chain(outputs.iter().map(|s| s.len)))
        .enumerate()
    {
        let mut args = vec![];
        for n in &o.inputs {
            if let Some(at) = covered[..k.min(inside.len())]
                .iter()
                .position(|before| same_node(&before.node, n))
            {
                args.push(OperandWire::Body(at as u64));
                continue;
            }
            let at = sources
                .iter()
                .position(|s| same_node(s, n))
                .unwrap_or(sources.len());
            if at == sources.len() {
                sources.push(n);
            }
            args.push(OperandWire::Input(at as u64));
        }
        if o.len != len {
            return Err("an op's words and its value's length disagree");
        }
        body.push(BodyNodeWire {
            op: o.op,
            args,
            len: constant_affine(len),
        });
    }
    if sources.len() != inputs.len() {
        return Err("the kernel takes another number of different inputs");
    }
    let codec = |s: &Slot| {
        need.codec(s.format.id(), s.format.words())
            .ok_or("the plan lists no codec for a number format of the kernel")
    };
    // Each value in the format in which the plan has it.
    let slots: Vec<Slot> = (inputs.iter().zip(sources.iter().copied()))
        .chain(
            outputs
                .iter()
                .zip(covered[inside.len()..].iter().map(|o| &o.node)),
        )
        .map(|(slot, of)| part_of_coded(need, covered, stored::slot(slot, of)))
        .collect();
    let live = || linear(0, vec![(1, VarWire::Param(frame.live))]);
    let whole = || linear(class as i64, vec![]);
    let (mut ports, mut results, mut reads, mut writes) = (vec![], vec![], vec![], vec![]);
    let (mut buffers, mut args, mut targets, mut stored) = (vec![], vec![], vec![], vec![]);
    let (group, index) = frame.key();
    for (i, slot) in slots.iter().enumerate() {
        let b = BufferIxWire(i as u64);
        let is_input = i < inputs.len();
        let (mut group, mut index) = frame.key();
        if slot.shape == Shape::Shared {
            (group, index) = (plain(linear(-1, vec![])), constant_affine(0));
        }
        let one = slot.format.bytes(slot.len);
        let bytes = match slot.shape {
            Shape::Rows => one * class,
            Shape::Shared => one,
            Shape::Picked => one * need.bucket.tokens,
        };
        buffers.push(BufferRoleWire {
            buffer: b,
            role: slot.role.to_string(),
            bytes: Some(bytes),
            scratch: false,
            rank: None,
            persistent: false,
        });
        args.push(ArgWire::Ptr {
            buffer: b,
            offset: constant_affine(0),
        });
        let (named, all) = (
            view(slot, b, live(), &frame, codec(slot)?),
            view(slot, b, whole(), &frame, codec(slot)?),
        );
        let of = if is_input {
            sources[i]
        } else {
            &covered[inside.len() + i - inputs.len()].node
        };
        let element = plain(linear(0, vec![(1, VarWire::Dim(2))]));
        let target = TargetWire {
            node: node(of),
            group,
            index,
            element,
            pin: None,
        };
        if is_input {
            reads.push(all);
            targets.push(target);
            ports.push(PortWire {
                view: reading(named),
                members: constant_affine(1),
                zero: vec![],
                mirror: None,
                pin: None,
            });
        } else {
            writes.push(all);
            stored.push(target);
            let source = OperandWire::Body((inside.len() + i - inputs.len()) as u64);
            results.push(OutputWire {
                view: named,
                source,
                live: vec![],
                pin: None,
            });
        }
    }
    args.extend(extra);
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: code.digest().to_vec(),
        grid: vec![
            constant_affine(class),
            constant_affine(1),
            constant_affine(1),
        ],
        block: vec![constant_affine(1), constant_affine(1), constant_affine(1)],
        peer: None,
        comm: None,
        args,
    };
    // The ranges of the frame's parameters are the plan's to say, so no kernel asks for them. A
    // launch gets no pointer to the table, and the event reads none: only the names of its items
    // come from there.
    let mut int_pre = vec![];
    if let Some((t, record)) = frame.picks {
        buffers.push(BufferRoleWire {
            buffer: t,
            role: "pick_rows".to_string(),
            bytes: Some(4 * class),
            scratch: false,
            rank: None,
            persistent: false,
        });
        int_pre.extend(paged::pick_facts(t, frame.live, record));
    }
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    };
    let contract = ContractWire {
        events: vec![event],
        items: plain(live()),
        inputs: ports,
        body,
        outputs: results,
    };
    let binding = BindingWire {
        body_nodes: covered.iter().map(|o| node(&o.node)).collect(),
        item_group: group,
        item_index: index,
        inputs: targets,
        outputs: stored,
    };
    Ok(BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers,
    })
}
