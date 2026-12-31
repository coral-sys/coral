//! The contracts of the MI210's catalog as a plan gets them, for the checks of this target: an
//! entry asked at one class of rows, and the paged kernels' entries at every class they cover. What
//! is served, and at which classes, is the catalog's to say.
use coral_kernel_mi210::catalog::TARGET;
use coral_llama31_mi210::kernels::TWO_GPUS_DRAFT_HEAD;
use coral_test_plans::llama::catalog;
use coral_test_plans::contracts::contract_of;
use coral_plan_ir::data::ContractData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::place::{place, Placed};

/// Pages in the pool.
pub const PAGES: i64 = 8193;
// The block table's rows.
pub const SLOTS: i64 = 32;

/// The numbers a plan has for the parameters `pages`, `rows`, `requests` and `slots`. The picks are
/// never more than the requests and no contract here names both, so they share one number.
pub type Params = [u64; 4];
const IN_ORDER: Params = [0, 1, 2, 3];

/// The plan's codecs, each numbered by its place.
pub const CODECS: [&str; 5] = [
    "coral/bf16",
    "coral/i32",
    "coral/f32",
    "coral/i64",
    "coral/u32",
];

/// The values that each covered operation reads, one list for each operation. A value is named by
/// its node's number, plus 100 for its copy 1 and 200 for its copy 2. Operation `n` of the need is
/// node `n`.
type Reads = &'static [&'static [u64]];

/// The answer of the entry `id` that is served at `class` (one name can stand there twice, for
/// steps of a row a request and for others), for rank 0 of a plan with these devices. Operation `n`
/// of the need has number `n`.
pub fn build_entry(
    id: &str,
    class: (u64, u64),
    devices: &[u64],
    params: Params,
    reads: Reads,
) -> BuiltWire {
    let id = format!("coral.mi210/{id}");
    let class = BatchBucketWire {
        requests: class.0,
        tokens: class.1,
    };
    let entry = catalog()
        .entries
        .into_iter()
        .find(|e| e.id == id && e.covers.buckets.contains(&class));
    answer(
        &entry.unwrap_or_else(|| panic!("no entry {id} at {class:?}")),
        class,
        devices,
        params,
        reads,
    )
}

fn answer(
    e: &KernelEntryWire,
    buckets: BatchBucketWire,
    devices: &[u64],
    params: Params,
    reads: Reads,
) -> BuiltWire {
    assert!(
        e.covers.buckets.contains(&buckets),
        "{} is not served at {buckets:?}",
        e.id
    );
    assert_eq!(
        e.covers.ops.len(),
        reads.len(),
        "{}: the operations and what they read",
        e.id
    );
    let codecs = CODECS
        .iter()
        .map(|c| RegisteredSpecWire {
            id: (*c).into(),
            attributes: vec![],
        })
        .collect();
    let policy = PolicyWire {
        ops: vec![],
        codecs,
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let node = |base| NodeIdWire {
        base: NodeIxWire(base),
        sub: 0,
    };
    let op = |((n, of), reads): ((u64, &OpPatternWire), &&[u64])| NeedOpWire {
        node: node(n),
        mode: of.mode,
        steps: of.steps,
        inputs: reads
            .iter()
            .map(|r| NodeIdWire {
                sub: r / 100,
                ..node(r % 100)
            })
            .collect(),
        op: n,
        len: length(e, of),
    };
    let [pages, live, requests, slots] = params.map(ParamIxWire);
    let roles = [
        ("pages", pages),
        ("rows", live),
        ("requests", requests),
        ("picks", requests),
        ("slots", slots),
    ];
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.into(),
        ops: (0..).zip(&e.covers.ops).zip(reads).map(op).collect(),
        bucket: buckets,
        max_picked_tokens: buckets.requests,
        item: ItemFormWire::Row,
        part: match e.covers.parts[..] {
            [PartPatternWire::Whole] => PartNeedWire::Whole,
            [PartPatternWire::Split { axis, count }] => PartNeedWire::Split {
                axis,
                index: 0,
                count,
            },
            [PartPatternWire::Copy { count }] => PartNeedWire::Copy { rank: 0, count },
            _ => panic!("{}: one part an entry", e.id),
        },
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: page_bytes(e),
            cells_per_unit: 16,
            layer: 0,
            max_requests: SLOTS as u64,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: roles.map(|(role, p)| (role.into(), p)).to_vec(),
        rank: 0,
        device: devices[0],
        ranks: devices.to_vec(),
    };
    e.build
        .of(&need)
        .unwrap_or_else(|why| panic!("{} at {buckets:?}: {why}", e.id))
}

/// How long the value of a covered operation is.
fn length(e: &KernelEntryWire, of: &OpPatternWire) -> u64 {
    match of.len {
        WordRuleWire::Is(n) => n,
        _ => panic!("{}: a covered value has one length", e.id),
    }
}

/// Bytes from one page of a layer to the next: 64 KiB on one GPU, and half with half of the heads.
fn page_bytes(e: &KernelEntryWire) -> u64 {
    match e.covers.parts[..] {
        [PartPatternWire::Split { count, .. }] => 65_536 / count,
        _ => 65_536,
    }
}

/// The place of the window among the words of an attention.
const WINDOW: usize = 5;

/// The kernels of Llama with a draft head, which has two GPUs.
fn with_draft_head() -> KernelCatalogWire {
    TWO_GPUS_DRAFT_HEAD.catalog()
}

/// A kind of paged kernel.
pub struct Paged {
    /// The first operation its entries cover.
    mode: OpModeWire,
    op: &'static str,
    /// What each covered operation reads.
    reads: Reads,
    /// The numbers of GPUs whose plans have the kind.
    on: &'static [u64],
    /// How many positions an attention looks steps_read, 0 for the whole text: the plan verifier
    /// has a rule of its own for each.
    window: Option<u64>,
    /// The kernels of which target.
    catalog: fn() -> KernelCatalogWire,
    /// Whether only steps of a row a request have it, as the later passes of a draft head are.
    a_row_a_request: bool,
}
pub const ROTARY: Paged = Paged {
    mode: OpModeWire::Compute,
    op: "coral/rotate",
    reads: &[&[30, 36, 37], &[31, 36, 37]],
    on: &[1, 2],
    window: None,
    catalog,
    a_row_a_request: false,
};
/// The turn of the keys alone, by which a draft head keeps a row that no pass of it asks from.
pub const ROTARY_OF_KEYS: Paged = Paged {
    reads: &[&[30, 36, 37]],
    on: &[2],
    catalog: with_draft_head,
    ..ROTARY
};
pub const KV_WRITE: Paged = Paged {
    mode: OpModeWire::Store(1),
    op: "coral/rotate",
    reads: &[&[31, 36, 37], &[20, 21]],
    on: &[1, 2],
    window: None,
    catalog,
    a_row_a_request: false,
};
/// The stores of the target with a draft head: the model's, and the head's beside them.
pub const KV_WRITE_WITH_DRAFT_HEAD: Paged = Paged {
    on: &[2],
    catalog: with_draft_head,
    ..KV_WRITE
};
/// The model's attention, over the whole text.
pub const ATTENTION: Paged = Paged {
    mode: OpModeWire::Compute,
    op: "coral/attention",
    reads: &[&[30, 31, 32]],
    on: &[1, 2],
    window: Some(0),
    catalog,
    a_row_a_request: false,
};
/// The draft head's, over the last positions.
pub const ATTENTION_LAST: Paged = Paged {
    on: &[2],
    window: Some(2048),
    catalog: with_draft_head,
    a_row_a_request: true,
    ..ATTENTION
};

/// A paged kernel's contract at one class. A pool of [`PAGES`] pages, a table of [`SLOTS`] rows;
/// the parameters are numbered in the order of [`Params`], the device is 0.
pub struct Served {
    /// The entry and the class, for a message.
    pub name: String,
    /// The most requests, and the most rows.
    pub requests: u64,
    pub rows: u64,
    /// The values of one row that the first covered operation gives.
    pub width: u64,
    /// The contract as the checked crates read it, its lists sorted.
    pub contract: ContractData,
    /// The bytes of each buffer; the pool is one layer's region.
    pub bytes: Vec<i64>,
    /// The buffer of the tables that come with each step, where they lie in one ([`in_a_frame`]).
    pub step_tables: Option<BufferIx>,
}

impl Served {
    /// The range of each parameter.
    pub fn params(&self) -> Vec<(i64, i64)> {
        vec![
            (PAGES, PAGES),
            (0, self.rows as i64),
            (0, self.requests as i64),
            (SLOTS, SLOTS),
        ]
    }
}

/// How many GPUs the plans of an entry have.
fn devices(e: &KernelEntryWire) -> u64 {
    match e.covers.parts[..] {
        [PartPatternWire::Split { count, .. } | PartPatternWire::Copy { count }] => count,
        _ => 1,
    }
}

/// The tables that come with each step.
const OF_A_STEP: [&str; 3] = ["lens", "starts", "first_row"];

/// Where a plan lays the buffers `of` an entry, and the bytes of each buffer of the plan: one for
/// each, but for the tables of a step where the first rows are among them. A plan has those in one
/// block, so a launch that is given one of them is given the block. The draft head's attention
/// rests on that: its second_state_layout launch is given the starts, and what it reads is said by
/// all three.
fn in_a_frame(of: &[BufferRoleWire], pool: i64) -> (Vec<Placed>, Vec<i64>, Option<usize>) {
    let together = of.iter().any(|b| b.role == "first_row");
    let (mut places, mut bytes, mut block) = (vec![], Vec::<i64>::new(), None);
    for b in of {
        let size = b.bytes.map_or(pool, |n| n as i64);
        if !(together && OF_A_STEP.contains(&b.role.as_str())) {
            places.push(Placed::whole(BufferIxWire(bytes.len() as u64)));
            bytes.push(size);
            continue;
        }
        let at = *block.get_or_insert(bytes.len());
        if at == bytes.len() {
            bytes.push(0);
        }
        let mut place = Placed::whole(BufferIxWire(at as u64));
        place.offset.constant = bytes[at];
        places.push(place);
        bytes[at] += (size + 63) / 64 * 64;
    }
    (places, bytes, block)
}

/// Every entry of `kind`, at every class it covers: those of the model, and on two GPUs those of
/// its draft head.
pub fn served(kind: &Paged) -> Vec<Served> {
    let Paged {
        mode,
        op,
        reads,
        on,
        window,
        catalog,
        a_row_a_request,
    } = kind;
    let all = catalog().entries;
    let of = |e: &&KernelEntryWire| {
        e.covers.ops.first().is_some_and(|o| {
            (&o.mode, o.op.as_str()) == (mode, *op)
                && window.is_none_or(|w| o.words.get(WINDOW) == Some(&WordRuleWire::Is(w)))
        }) && e.covers.ops.len() == reads.len()
    };
    let at = |e: &KernelEntryWire, class: &BatchBucketWire| {
        let built = answer(e, *class, &[0], IN_ORDER, reads);
        let pool = PAGES * page_bytes(e) as i64;
        assert!(
            built.buffers.iter().zip(0..).all(|(b, n)| b.buffer.0 == n),
            "{}: the buffers in their order",
            e.id
        );
        let (places, bytes, block) = in_a_frame(&built.buffers, pool);
        let (contract, _) = place(built, &places)
            .unwrap_or_else(|why| panic!("{}: its place in a frame: {why:?}", e.id));
        Served {
            name: format!("{} {}x{}", e.id, class.requests, class.tokens),
            requests: class.requests,
            rows: class.tokens,
            width: length(e, &e.covers.ops[0]),
            bytes,
            step_tables: block.map(|b| BufferIx(b as u64)),
            contract: contract_of(contract),
        }
    };
    let entries: Vec<_> = all.iter().filter(of).collect();
    // Each class of the plans has one kernel for the operations of the kind, and no
    // second_state_layout one for the same.
    for l in catalog()
        .batch_buckets
        .iter()
        .filter(|l| on.contains(&l.devices))
    {
        let asked = |c: &&BatchBucketWire| !a_row_a_request || c.requests == c.tokens;
        for class in l.buckets.iter().filter(asked) {
            let there: Vec<_> = entries
                .iter()
                .filter(|e| devices(e) == l.devices && e.covers.buckets.contains(class))
                .collect();
            assert!(
                !there.is_empty(),
                "{op} on {} GPUs: no kernel at {class:?}",
                l.devices
            );
            for (n, e) in there.iter().enumerate() {
                let twice = there[..n].iter().find(|o| o.covers.ops == e.covers.ops);
                assert!(
                    twice.is_none(),
                    "{op} on {} GPUs: two kernels at {class:?}, {} and {}",
                    l.devices,
                    e.id,
                    twice.map_or("", |o| o.id.as_str())
                );
            }
        }
    }
    entries
        .into_iter()
        .flat_map(|e| e.covers.buckets.iter().map(move |c| at(e, c)))
        .collect()
}
