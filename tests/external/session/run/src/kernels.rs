//! **The three kernels**: what each computes, and what each is declared to do. One function writes
//! a kernel's contract ([`contract`]). A plan has it in the plan's numbers, and the declaration
//! ([`Declared`]) in the kernel's own. So a plan with another contract is refused.
//!
//! That a kernel does what is declared of it is its author's word. Coral believes it, and Verus
//! reads neither.
use coral::plan::catalog::{
    AffineWire, ArgWire, AssertWire, BatchBucketListWire, BatchBucketWire, BindingWire,
    BodyNodeWire, BufferIxWire, BufferRoleWire, BuiltWire, CellWire, CodeImageWire, ContractWire,
    CoversWire, DeclarationOriginWire, EventWire, ItemFormWire, KernelBuild, KernelCatalogWire,
    KernelEntryWire, LaunchWire, LinearWire, NeedWire, NodeIdWire, OpModeWire, OpPatternWire,
    OperandWire, OriginPlaceWire, OutputWire, ParamIxWire, PartPatternWire, PortWire, StepsWire,
    TargetWire, VarWire, ViewWire, WordKindWire, WordRuleWire, WordWire,
};
use crate::device::Memory;
use crate::pages::{self, PageKernel, PAGE_KERNELS};
use coral::author::kernel::{
    DeclaredKernel, DeclaredOp, KernelDeclarations, PartAsked, RegisteredSpec, RoleData,
    contract_of,
};
use coral::model::{SETTINGS_WORDS, ops};
use coral::author::session::file_digest;

/// The device, as a plan's table of devices spells it.
pub const TARGET: &str = "external:session";

/// The rows of a record: two requests side by side.
pub const ROWS: u64 = 2;

/// The number formats, each with the bytes of a number. A place in this list is the number that a
/// declaration has for the format.
pub const FORMATS: [(&str, u64); 4] = [
    ("coral/f32", F32_BYTES),
    ("coral/i32", 4),
    ("coral/i64", 8),
    ("coral/u32", 4),
];
pub(crate) const F32_BYTES: u64 = 4;
pub(crate) const F32: usize = 0;
const I32: usize = 1;
pub(crate) const I64: usize = 2;
pub(crate) const U32: usize = 3;

/// The work of a kernel: the rows, its arguments and the device's memory. `None`: an address
/// outside the memory.
pub type Work = fn(usize, &[u64], &mut Memory) -> Option<()>;

/// A kernel of the device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    /// Each row's token names a row of the table. It runs for every row of a record.
    Lookup,
    /// Brings together the rows that give a token. A token of a prompt before its last gives none,
    /// so these are some of the record's rows, and a table names them.
    Gather,
    /// The place of the largest number of each row that was brought together.
    Sample,
}

/// All of them.
pub const KERNELS: [Kernel; 3] = [Kernel::Lookup, Kernel::Gather, Kernel::Sample];

/// Whose numbers an input or a result of a kernel has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Of {
    /// Each row its own, one behind the other.
    Row,
    /// Every row the same.
    All,
    /// Each row of the record has its own, and the kernel takes those of the rows that its table
    /// names.
    Named,
}

/// One input or the result of a kernel: its format, how many numbers, and whose.
struct Lies {
    format: usize,
    len: u64,
    of: Of,
}

const fn row(format: usize, len: u64) -> Lies {
    Lies {
        format,
        len,
        of: Of::Row,
    }
}

impl Lies {
    fn width(&self) -> u64 {
        FORMATS[self.format].1
    }

    fn bytes(&self, rows: u64) -> u64 {
        self.width() * self.len * if self.of == Of::All { 1 } else { rows }
    }
}

impl Kernel {
    /// Its name, whose digest names its code.
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Lookup => "external.session/lookup",
            Kernel::Gather => "external.session/gather",
            Kernel::Sample => "external.session/sample",
        }
    }

    /// The digest that a launch names it by.
    pub fn digest(self) -> [u8; 32] {
        file_digest(self.name().as_bytes())
    }

    /// What it does.
    pub fn work(self) -> Work {
        match self {
            Kernel::Lookup => lookup,
            Kernel::Gather => gather,
            Kernel::Sample => sample,
        }
    }

    /// The operator that it is about, with its words. `Gather` computes none: it copies what this
    /// one left.
    fn op(self, vocab: u64) -> (&'static str, Vec<u64>) {
        match self {
            Kernel::Lookup | Kernel::Gather => (ops::LOOKUP, vec![1, vocab, vocab]),
            Kernel::Sample => (ops::SAMPLE, vec![vocab]),
        }
    }

    /// What it does with the operator's value, and for which steps. A plan builder asks by both.
    fn does(self) -> (OpModeWire, StepsWire) {
        match self {
            Kernel::Lookup => (OpModeWire::Compute, StepsWire::All),
            Kernel::Gather => (OpModeWire::Gather, StepsWire::All),
            Kernel::Sample => (OpModeWire::Compute, StepsWire::Emitting),
        }
    }

    /// It runs over the rows that give a token, and not over all of a record.
    fn picks(self) -> bool {
        self != Kernel::Lookup
    }

    /// Its inputs, and last its result.
    fn lies(self, vocab: u64) -> Vec<Lies> {
        match self {
            Kernel::Lookup => {
                vec![
                    row(I32, 1),
                    Lies {
                        format: F32,
                        len: vocab * vocab,
                        of: Of::All,
                    },
                    row(F32, vocab),
                ]
            }
            Kernel::Gather => vec![
                Lies {
                    of: Of::Named,
                    ..row(F32, vocab)
                },
                row(F32, vocab),
            ],
            // The logits, the settings, the position, and the token.
            Kernel::Sample => vec![
                row(F32, vocab),
                row(U32, SETTINGS_WORDS),
                row(I64, 1),
                row(I64, 1),
            ],
        }
    }

    /// The bytes of each of its buffers for `rows` rows. Behind its inputs and its result a kernel
    /// of the rows that give a token has the table that names them.
    fn buffers(self, vocab: u64, rows: u64) -> Vec<u64> {
        let table = self.picks().then_some(4 * rows);
        self.lies(vocab)
            .iter()
            .map(|l| l.bytes(rows))
            .chain(table)
            .collect()
    }
}

/// `args`: the rows' tokens, the table, the result, and the tokens that the table has.
fn lookup(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    (0..rows).try_for_each(|t| copy_row(t, t, args, memory))
}

/// **A planted fault**: each row has the row of the table that its neighbour asks for.
pub fn neighbours_lookup(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    (0..rows).try_for_each(|t| copy_row(t, (t + 1) % rows, args, memory))
}

/// Gives row `to` what the token of row `of` names.
fn copy_row(to: usize, of: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    let [tokens, table, out, vocab] = *args else {
        return None;
    };
    let token = u32::from_le_bytes(memory.read(tokens + 4 * of as u64, 4)?.try_into().ok()?);
    let long = usize::try_from(F32_BYTES * vocab).ok()?;
    // Behind the last request a row holds what a record before it left there.
    let numbers = if u64::from(token) < vocab {
        memory
            .read(table + F32_BYTES * vocab * u64::from(token), long)?
            .to_vec()
    } else {
        vec![0; long]
    };
    memory.write(out + F32_BYTES * vocab * to as u64, &numbers)
}

/// `args`: the rows of the record, the result, the table, and the numbers of a row. The host fills
/// the table to its end, also where fewer rows give a token.
fn gather(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    let [from, out, table, vocab] = *args else {
        return None;
    };
    let long = F32_BYTES * vocab;
    for p in 0..rows as u64 {
        let named = u32::from_le_bytes(memory.read(table + 4 * p, 4)?.try_into().ok()?);
        let numbers = memory
            .read(from + long * u64::from(named), usize::try_from(long).ok()?)?
            .to_vec();
        memory.write(out + long * p, &numbers)?;
    }
    Some(())
}

/// `args`: the logits, the settings, the positions, the result, and how many logits a row has. The
/// first of the largest numbers: what the operator asks for where the settings say the likeliest
/// token, and one that it admits everywhere else. So it reads neither settings nor positions.
fn sample(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    let [logits, _, _, out, vocab] = *args else {
        return None;
    };
    let long = F32_BYTES * vocab;
    for t in 0..rows as u64 {
        let row = memory.read(logits + long * t, usize::try_from(long).ok()?)?;
        let numbers = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let best = numbers
            .enumerate()
            .reduce(|a, b| if b.1 > a.1 { b } else { a })?
            .0;
        memory.write(out + 8 * t, &(best as i64).to_le_bytes())?;
    }
    Some(())
}

/// Which numbers a contract has: the plan's, or the kernel's own.
struct Numbers {
    op: u64,
    formats: [u64; 4],
    /// The parameter that counts the rows that the kernel runs over, and the one that counts the
    /// record's.
    live: ParamIxWire,
    record: ParamIxWire,
    rank: u64,
    device: u64,
}

/// A kernel's own numbers, all from 0. One that runs over every row has one parameter.
const OWN: Numbers = Numbers {
    op: 0,
    formats: [0, 1, 2, 3],
    live: ParamIxWire(0),
    record: ParamIxWire(1),
    rank: 0,
    device: 0,
};

pub(crate) fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

pub(crate) fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

pub(crate) fn whole(n: u64) -> LinearWire {
    linear(n as i64, vec![])
}

pub(crate) fn number(n: u64) -> AffineWire {
    plain(whole(n))
}

/// So many as parameter `p` says.
fn counted(p: ParamIxWire) -> LinearWire {
    linear(0, vec![(1, VarWire::Param(p))])
}

/// Entry `t` of the table `b`: the row of the record that row `t` of the kernel is.
fn named_row(b: BufferIxWire) -> WordWire {
    WordWire {
        buffer: b,
        index: linear(0, vec![(1, VarWire::Dim(0))]),
        kind: WordKindWire::I32,
    }
}

/// That entry `t` names a row of the record: two numbers that are 0 or more.
fn names_a_row(b: BufferIxWire, record: ParamIxWire) -> [AffineWire; 2] {
    let of = |linear, by| AffineWire {
        linear,
        words: vec![(by, named_row(b))],
    };
    [
        of(linear(0, vec![]), 1),
        of(linear(-1, vec![(1, VarWire::Param(record))]), -1),
    ]
}

/// The numbers of buffer `b` for `rows` rows: number `e` of row `t`. `table`: the buffer with the
/// rows' names.
fn view(
    l: &Lies,
    (b, table): (BufferIxWire, BufferIxWire),
    rows: LinearWire,
    n: &Numbers,
) -> ViewWire {
    let (width, row) = (l.width() as i64, (l.width() * l.len) as i64);
    let by_row = (l.of == Of::Row).then_some((row, VarWire::Dim(0)));
    let named = l.of == Of::Named;
    let offset = AffineWire {
        linear: linear(
            0,
            by_row
                .into_iter()
                .chain([(width, VarWire::Dim(2))])
                .collect(),
        ),
        words: named.then(|| (row, named_row(table))).into_iter().collect(),
    };
    let cell = || CellWire {
        buffer: b,
        offset: offset.clone(),
        width: l.width(),
    };
    ViewWire {
        rank: 3,
        bounds: vec![rows, linear(1, vec![]), linear(l.len as i64, vec![])],
        guards: if named {
            names_a_row(table, n.record).into()
        } else {
            vec![]
        },
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: n.formats[l.format],
        lane: linear(0, vec![]),
    }
}

/// **The contract of kernel `k`** for a model of `vocab` tokens and records of `rows` rows, in the
/// numbers `n`: one launch, which reads its inputs and stores its result for each row. The live
/// rows come first; what it computes of the others is nobody's.
fn contract(k: Kernel, vocab: u64, rows: u64, n: &Numbers) -> ContractWire {
    let lies = k.lies(vocab);
    let last = lies.len() - 1;
    let table = BufferIxWire(lies.len() as u64);
    let whole = || linear(rows as i64, vec![]);
    let of = |count: &dyn Fn() -> LinearWire| -> Vec<ViewWire> {
        (0..)
            .zip(&lies)
            .map(|(b, l)| view(l, (BufferIxWire(b), table), count(), n))
            .collect()
    };
    let (mut touched, mut named) = (of(&whole), of(&|| counted(n.live)));
    let (writes, result) = (touched.split_off(last), named.remove(last));
    let mut buffers = lies.len() as u64;
    // What the table has to say: each live entry names a row of the record, and no two the same
    // one.
    let each = |bound: LinearWire, conclusion| AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    };
    let mut int_pre = vec![];
    if k.picks() {
        int_pre.extend(names_a_row(table, n.record).map(|fact| each(counted(n.live), fact)));
        let value = AffineWire {
            linear: linear(0, vec![]),
            words: vec![(1, named_row(table))],
        };
        int_pre.push(AssertWire::Distinct {
            rank: 1,
            bounds: vec![counted(n.live)],
            guards: vec![],
            value,
        });
    }
    if k == Kernel::Gather {
        // It loads the entries behind the live ones too, and the rows that they name.
        int_pre.extend(names_a_row(table, n.record).map(|fact| each(whole(), fact)));
        let tokens = Lies {
            format: U32,
            len: 1,
            of: Of::Row,
        };
        touched.push(view(&tokens, (table, table), whole(), n));
        buffers += 1;
    }
    let pointers = (0..buffers).map(|b| ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: number(0),
    });
    let launch = LaunchWire {
        kernel: 0,
        rank: n.rank,
        device: n.device,
        digest: k.digest().to_vec(),
        grid: vec![number(rows), number(1), number(1)],
        block: vec![number(1); 3],
        peer: None,
        comm: None,
        args: pointers
            .chain([ArgWire::Scalar {
                value: number(vocab),
                width: 8,
            }])
            .collect(),
    };
    let port = |view| PortWire {
        view: ViewWire {
            write_units: vec![],
            ..view
        },
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    // A copy computes nothing: its result is its input.
    let (body, source) = if k == Kernel::Gather {
        (vec![], OperandWire::Input(0))
    } else {
        let args = (0..last as u64).map(OperandWire::Input).collect();
        (
            vec![BodyNodeWire {
                op: n.op,
                args,
                len: number(lies[last].len),
            }],
            OperandWire::Body(0),
        )
    };
    ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads: touched,
            writes,
            int_pre,
            int_post: vec![],
        }],
        items: plain(counted(n.live)),
        inputs: named.into_iter().map(port).collect(),
        body,
        outputs: vec![OutputWire {
            view: result,
            source,
            live: vec![],
            pin: None,
        }],
    }
}

/// The contract of `k` for what a plan needs, and which declaration it is.
fn built(k: Kernel, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let asked = need.ops.first().ok_or("the need has no operator")?;
    let words = &need
        .op_spec(asked)
        .ok_or("an operator that the plan does not list")?
        .attributes;
    // A copy is made for the length of the value, whichever operator the value is of.
    let copies = k == Kernel::Gather;
    let last = *words.last().ok_or("an operator without its words")?;
    let vocab = if copies { asked.len } else { last };
    let lies = k.lies(vocab);
    let inputs = if copies {
        std::slice::from_ref(&asked.node)
    } else {
        &asked.inputs[..]
    };
    if !copies && k.op(vocab).1 != *words
        || inputs.len() + 1 != lies.len()
        || asked.len != lies[lies.len() - 1].len
    {
        return Err("the kernel is not made for these words");
    }
    let rows = need.bucket.tokens;
    if k.picks() && need.max_picked_tokens != rows {
        return Err("the kernel is made for a record in which each row may give a token");
    }
    let mut formats = [0; 4];
    for (at, (id, _)) in formats.iter_mut().zip(FORMATS) {
        *at = need
            .codec(id, &[])
            .ok_or("the plan lacks a number format of the kernel")?;
    }
    let count = |role| {
        need.param(role)
            .ok_or("the plan does not count its rows, or those that give a token")
    };
    let record = count("rows")?;
    let live = if k.picks() { count("picks")? } else { record };
    let n = Numbers {
        op: asked.op,
        formats,
        live,
        record,
        rank: need.rank,
        device: need.device,
    };
    let table = BufferIxWire(lies.len() as u64);
    // Row `t` of the record has the key `(-2, t)`, and a weight, which the load left, `(-1, 0)`.
    // Where a table names the rows, a value has the key of the row that is named.
    let key = |of: Of| {
        let group = |g| plain(linear(g, vec![]));
        if of == Of::All {
            (group(-1), number(0))
        } else if k.picks() {
            (
                group(-2),
                AffineWire {
                    linear: linear(0, vec![]),
                    words: vec![(1, named_row(table))],
                },
            )
        } else {
            (group(-2), plain(linear(0, vec![(1, VarWire::Dim(0))])))
        }
    };
    let target = |(node, l): (&NodeIdWire, &Lies)| {
        let (group, index) = key(l.of);
        let element = plain(linear(0, vec![(1, VarWire::Dim(2))]));
        TargetWire {
            node: node.clone(),
            group,
            index,
            element,
            pin: None,
        }
    };
    let mut targets: Vec<TargetWire> = inputs
        .iter()
        .chain([&asked.node])
        .zip(&lies)
        .map(target)
        .collect();
    let outputs = targets.split_off(lies.len() - 1);
    let (item_group, item_index) = key(Of::Row);
    let body_nodes = if k == Kernel::Gather {
        vec![]
    } else {
        vec![asked.node.clone()]
    };
    let buffers = k.buffers(vocab, rows);
    let place = |b| OriginPlaceWire {
        buffer: BufferIxWire(b),
        offset: linear(0, vec![]),
    };
    let role = |(b, bytes): (u64, &u64)| BufferRoleWire {
        buffer: BufferIxWire(b),
        // The plan builder knows the table by this word. Every kernel that reads it has the one
        // that the host fills.
        role: if b == table.0 {
            "pick_rows".to_string()
        } else {
            format!("buffer {b}")
        },
        bytes: Some(*bytes),
        scratch: false,
        rank: None,
        persistent: false,
    };
    Ok(BuiltWire {
        contract: contract(k, vocab, rows, &n),
        run_first: None,
        binding: BindingWire {
            body_nodes,
            item_group,
            item_index,
            inputs: targets,
            outputs,
        },
        buffers: (0..).zip(&buffers).map(role).collect(),
        origin: Some(DeclarationOriginWire {
            name: k.name().to_string(),
            variant: 0,
            sizes: vec![vocab as i64, rows as i64],
            places: (0..buffers.len() as u64).map(place).collect(),
            params: if k.picks() {
                vec![live, record]
            } else {
                vec![record]
            },
            ops: if copies { vec![] } else { vec![asked.op] },
            codecs: (0..).zip(formats).collect(),
            rank_devices: vec![(need.rank, need.device)],
            states_values: true,
            join: None,
        }),
    })
}

/// What gives a kernel's contract for what a plan needs.
type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

/// The kernels as a plan builder finds them, for records of [`ROWS`] rows.
pub fn catalog() -> KernelCatalogWire {
    let classes = vec![BatchBucketWire {
        requests: ROWS,
        tokens: ROWS,
    }];
    let entry = |k: Kernel, build: Build| {
        let ((op, words), (mode, steps)) = (k.op(1), k.does());
        KernelEntryWire {
            id: k.name().to_string(),
            covers: CoversWire {
                target: TARGET.to_string(),
                ops: vec![OpPatternWire {
                    mode,
                    steps,
                    op: op.to_string(),
                    words: words.iter().map(|_| WordRuleWire::Any).collect(),
                    len: WordRuleWire::Any,
                }],
                buckets: classes.clone(),
                items: vec![ItemFormWire::Row],
                parts: vec![PartPatternWire::Whole],
                followed_by: None,
            },
            build: KernelBuild::Whole(build),
        }
    };
    KernelCatalogWire {
        entries: vec![
            entry(Kernel::Lookup, |n| built(Kernel::Lookup, n)),
            entry(Kernel::Gather, |n| built(Kernel::Gather, n)),
            entry(Kernel::Sample, |n| built(Kernel::Sample, n)),
        ],
        images: KERNELS
            .map(|k| CodeImageWire {
                digest: k.digest(),
                bytes: k.name().as_bytes().to_vec(),
            })
            .into(),
        batch_buckets: vec![BatchBucketListWire {
            devices: 1,
            buckets: classes.clone(),
        }],
        ..Default::default()
    }
}

/// The kernels for the model with pages: these, and the two over pages. The rows that are brought
/// together there are those of the attention.
pub fn catalog_with_pages() -> KernelCatalogWire {
    let mut all = catalog();
    let gather = Kernel::Gather.name();
    for e in all.entries.iter_mut().filter(|e| e.id == gather) {
        let of = &mut e.covers.ops[0];
        of.op = ops::ATTENTION.to_string();
        of.words = vec![WordRuleWire::Any; 8];
    }
    let builds: [Build; 2] = [
        |n| pages::built(PageKernel::Keep, n),
        |n| pages::built(PageKernel::Attend, n),
    ];
    for (k, build) in PAGE_KERNELS.into_iter().zip(builds) {
        let (mode, op, words) = k.covers();
        let mut covers = all.entries[0].covers.clone();
        covers.ops[0] = OpPatternWire {
            mode,
            steps: StepsWire::All,
            op: op.to_string(),
            words: vec![WordRuleWire::Any; words],
            len: WordRuleWire::Any,
        };
        all.entries.push(KernelEntryWire {
            id: k.name().to_string(),
            covers,
            build: KernelBuild::Whole(build),
        });
        all.images.push(CodeImageWire {
            digest: k.digest(),
            bytes: k.name().as_bytes().to_vec(),
        });
    }
    all
}

/// Every kernel of the device: the digest that a launch names it by, and its work.
pub fn works() -> impl Iterator<Item = ([u8; 32], Work)> {
    let first = KERNELS.into_iter().map(|k| (k.digest(), k.work()));
    first.chain(PAGE_KERNELS.into_iter().map(|k| (k.digest(), k.work())))
}

/// **What the kernels are declared to do**, as the start of a session asks for it: by name and
/// sizes, with nothing of any plan.
pub struct Declared;

impl KernelDeclarations for Declared {
    fn target() -> &'static str {
        TARGET
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        if let Some(paged) = crate::pages::declared(name, row, args) {
            return Some(paged);
        }
        let k = KERNELS.into_iter().find(|k| k.name() == name && row == 0)?;
        let [vocab, rows] = *args else { return None };
        let (vocab, rows) = (u64::try_from(vocab).ok()?, u64::try_from(rows).ok()?);
        if !(1..=1 << 12).contains(&vocab) || !(1..=1 << 12).contains(&rows) {
            return None;
        }
        let (id, words) = k.op(vocab);
        let format = |id: &str| RegisteredSpec {
            id: id.to_string(),
            attributes: vec![],
        };
        Some(DeclaredKernel {
            contract: contract_of(contract(k, vocab, rows, &OWN)),
            ops: if k == Kernel::Gather {
                vec![]
            } else {
                vec![DeclaredOp {
                    id: id.to_string(),
                    words: words.into_iter().map(Some).collect(),
                }]
            },
            codecs: (0..).zip(FORMATS.map(|(id, _)| format(id))).collect(),
            // How many rows the kernel runs over, and where a table names them, how many the record
            // has. That is one at least: the last row that the table may name is the one before it,
            // and with none there would be no such place.
            params: if k.picks() {
                vec![(0, rows as i64), (1, rows as i64)]
            } else {
                vec![(0, rows as i64)]
            },
            // The device takes any byte for a beginning.
            roles: k
                .buffers(vocab, rows)
                .into_iter()
                .map(|bytes| RoleData {
                    bytes: Some(bytes),
                    rank: 0,
                    align: 1,
                    scratch: false,
                })
                .collect(),
            places: vec![],
            masked: vec![],
        })
    }

    fn program(_: &[PartAsked], _: &[bool]) -> Option<Vec<u8>> {
        None
    }
}
