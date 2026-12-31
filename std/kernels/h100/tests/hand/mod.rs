//! What the tests of this crate share to write a contract by hand: a plan's need with numbers that
//! no default gives, the pieces of a contract, and the names of the fields in which two contracts
//! differ.
#![allow(dead_code, reason = "each test file uses some of it")]
use coral_kernel_h100::catalog::{catalog_for, TARGET};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use AssertWire::AllHold;
use VarWire::{Dim, Param};

#[path = "../sizes/mod.rs"]
pub mod sizes;

// A plan's numbers, none of which a default gives. The first four are codecs, by their place in
// [`policy`].
pub const BF16: u64 = 1;
pub const U32: u64 = 2;
pub const I32: u64 = 3;
pub const I64: u64 = 4;
pub const DEVICE: u64 = 5;
pub const REQUESTS: ParamIxWire = ParamIxWire(6);
pub const ROWS: ParamIxWire = ParamIxWire(7);
pub const PAGES: ParamIxWire = ParamIxWire(8);
pub const PICKS: ParamIxWire = ParamIxWire(9);
pub const SLOTS: ParamIxWire = ParamIxWire(10);
pub const PREV: ParamIxWire = ParamIxWire(11);

/// The kernels for Llama's widths, for plans on one GPU at each of [`sizes::LLAMA`]. The entries
/// for two GPUs are among them.
pub fn catalog() -> KernelCatalogWire {
    catalog_for(1, sizes::LLAMA_KERNELS)
}

/// A plan's tables, with these operations.
pub fn policy(ops: &[(&str, &[u64])]) -> PolicyWire {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    PolicyWire {
        ops: ops.iter().map(|(id, words)| row(id, words)).collect(),
        codecs: [
            "coral/f32",
            "coral/bf16",
            "coral/u32",
            "coral/i32",
            "coral/i64",
        ]
        .map(|c| row(c, &[]))
        .to_vec(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    }
}

/// What a plan asks for: the operation by its place in [`policy`], how, on which steps, the graph
/// nodes that it reads, how many values.
pub type Op = (u64, OpModeWire, StepsWire, &'static [u64], u64);

pub fn need<'a>(policy: &'a PolicyWire, ops: &[Op], rows: BatchBucketWire) -> NeedWire<'a> {
    let node = |base| NodeIdWire {
        base: NodeIxWire(base),
        sub: 0,
    };
    let op = |(i, &(op, mode, steps, inputs, len)): (u64, &Op)| NeedOpWire {
        node: node(100 + i),
        mode,
        steps,
        inputs: inputs.iter().copied().map(node).collect(),
        op,
        len,
    };
    let roles = [
        ("requests", REQUESTS),
        ("rows", ROWS),
        ("pages", PAGES),
        ("picks", PICKS),
        ("slots", SLOTS),
        ("prev", PREV),
    ];
    NeedWire {
        policy,
        leaves: &[],
        target: TARGET.into(),
        ops: (0..).zip(ops).map(op).collect(),
        bucket: rows,
        max_picked_tokens: rows.requests,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: 65_536,
            cells_per_unit: 16,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: roles.map(|(role, p)| (role.into(), p)).to_vec(),
        rank: 0,
        device: DEVICE,
        ranks: vec![DEVICE],
    }
}

/// The contract of `$row`, taken from the contract's text and not from the catalog, with the
/// numbers of `$need` filled in as the catalog does it.
#[macro_export]
macro_rules! filled {
    ($row:expr, $need:expr) => {{
        let row = $row.expect("a row of the contract");
        let (wire, builds, formats) = (row.contract(), row.entries(), row.formats());
        let (wire, builds) = (wire.expect("a contract"), builds.expect("its builds"));
        let formats = formats.expect("its formats");
        let digest = coral_kernel_h100::declared::table_digest_of;
        coral_plan_schema::plan_numbers::filled(wire, &builds, digest, &formats, $need)
            .expect("filled")
    }};
}

// ---------------------------------------------------------------- pieces of a contract

pub fn sum(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

pub fn with(linear: LinearWire, words: &[(i64, WordWire)]) -> AffineWire {
    AffineWire {
        linear,
        words: words.to_vec(),
    }
}

pub fn number(n: i64) -> AffineWire {
    with(sum(n, &[]), &[])
}

/// So many, as a bound.
pub fn size(n: i64) -> LinearWire {
    sum(n, &[])
}

/// As many as the parameter says, as a bound.
pub fn live(n: ParamIxWire) -> LinearWire {
    sum(0, &[(1, Param(n))])
}

/// Word `at` of buffer `b`.
pub fn word(b: u64, kind: WordKindWire, at: LinearWire) -> WordWire {
    WordWire {
        buffer: BufferIxWire(b),
        index: at,
        kind,
    }
}

pub fn pointer(b: u64, bytes: i64) -> ArgWire {
    ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: number(bytes),
    }
}

pub fn long(n: i64) -> ArgWire {
    ArgWire::Scalar {
        value: number(n),
        width: 8,
    }
}

pub fn int(n: i64) -> ArgWire {
    ArgWire::Scalar {
        value: number(n),
        width: 4,
    }
}

/// A view over `bounds` of one cell of `width` bytes at `at` of buffer `b`.
pub fn view(
    b: u64,
    bounds: &[LinearWire],
    at: AffineWire,
    width: u64,
    codec: u64,
    written: bool,
) -> ViewWire {
    let cell = CellWire {
        buffer: BufferIxWire(b),
        offset: at,
        width,
    };
    ViewWire {
        rank: bounds.len() as u64,
        bounds: bounds.to_vec(),
        guards: vec![],
        cells: vec![cell.clone()],
        write_units: if written { vec![cell] } else { vec![] },
        codec,
        lane: size(0),
    }
}

/// `n` rows of `wide` values of `bytes` bytes each of buffer `b`, a row every `stride` bytes.
pub fn rows_of(
    b: u64,
    n: &LinearWire,
    wide: i64,
    stride: i64,
    (bytes, codec): (i64, u64),
    written: bool,
) -> ViewWire {
    let at = if wide == 1 {
        sum(0, &[(stride, Dim(0))])
    } else {
        sum(0, &[(stride, Dim(0)), (bytes, Dim(2))])
    };
    view(
        b,
        &[n.clone(), size(1), size(wide)],
        with(at, &[]),
        bytes as u64,
        codec,
        written,
    )
}

/// The kernel's word of error bits in buffer `b`: it is read and written.
pub fn flag(b: u64, written: bool) -> ViewWire {
    view(b, &[size(1)], number(0), 4, U32, written)
}

/// `conclusion >= 0` at every point of `bounds` where the guards hold.
pub fn all(bounds: &[LinearWire], guards: &[AffineWire], conclusion: AffineWire) -> AssertWire {
    AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.to_vec(),
        guards: guards.to_vec(),
        conclusion,
    }
}

/// `least <= n <= most`.
pub fn within(n: ParamIxWire, least: i64, most: i64) -> [AssertWire; 2] {
    [
        all(&[], &[], with(sum(-least, &[(1, Param(n))]), &[])),
        all(&[], &[], with(sum(most, &[(-1, Param(n))]), &[])),
    ]
}

/// The fields in which two contracts differ, by name.
pub fn differ(mine: &ContractWire, hand: &ContractWire) -> Vec<String> {
    let fields = |c: &ContractWire| {
        let mut out: Vec<(String, String)> = vec![];
        let mut each = |name: &str, all: Vec<String>| {
            out.push((format!("number of {name}s"), all.len().to_string()));
            out.extend(
                all.into_iter()
                    .enumerate()
                    .map(|(i, x)| (format!("{name} {i}"), x)),
            );
        };
        fn said<T: std::fmt::Debug>(all: &[T]) -> Vec<String> {
            all.iter().map(|x| format!("{x:?}")).collect()
        }
        for e in &c.events {
            for l in &e.launches {
                each("argument", said(&l.args));
                each(
                    "launch",
                    vec![format!(
                        "{:?}",
                        LaunchWire {
                            args: vec![],
                            ..l.clone()
                        }
                    )],
                );
            }
            each("earlier event", said(&e.preds));
            each("read", said(&e.reads));
            each("write", said(&e.writes));
            each("entry fact", said(&e.int_pre));
            each("exit fact", said(&e.int_post));
        }
        each("item", said(&[&c.items]));
        each("port", said(&c.inputs));
        each("node", said(&c.body));
        each("output", said(&c.outputs));
        out
    };
    let (a, b) = (fields(mine), fields(hand));
    let mut out: Vec<String> = a
        .iter()
        .zip(&b)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.0.clone())
        .collect();
    if mine != hand && out.is_empty() {
        out.push("a field that no name covers".into());
    }
    out
}

/// **The one number in which DeepSeek's schedule is not vLLM's, on purpose**: the cores that a step
/// of `rows` rows is cut for. vLLM has one part of the work for each of the card's 132 cores at
/// every size; at 96 and 128 rows we have two, since a few parts over 132 would run alone behind
/// the others.
pub fn cut_for(rows: usize) -> usize {
    132 * if [96, 128].contains(&rows) { 2 } else { 1 }
}
