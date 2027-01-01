//! Two rows of a contract that serve one place and cover the same: `lists/8f35ba` and
//! `lists/fa7a79` of the recorded texts, and `parts/two_rows_for_one_place_and_one_operation` of
//! those of the parts. No contract refuses them, for each is built from its own row alone and sees
//! no other. A plan does: it asks the catalog for the kernel of an operation
//! (`KernelCatalogWire::select`), and of two that cover it equally there is no choice.
#![allow(clippy::expect_used, reason = "a test: a broken setup must stop it")]
use coral_plan_contract_builders::*;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_plan_schema::binary::{Binary, BinaryCall, BinaryParam, BinaryParamKind};
use coral_plan_schema::contract_entry::{covers, EntryPlace, EntryVariant};
use coral_plan_schema::data::{NodeIdWire, PolicyWire, RegisteredSpecWire};
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;

const fn pointer(name: &'static str) -> BinaryParam {
    BinaryParam {
        name,
        kind: BinaryParamKind::Ptr,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

/// A build that reads `x` and writes `y`.
pub const ONE: Binary = Binary {
    entry: "one",
    call: BinaryCall::Code,
    block: [1, 1, 1],
    consts: &[],
    tune: &[],
    texts: &[],
    picks: &[],
    masks: &[],
    params: &[pointer("x"), pointer("y")],
    structs: &[],
};

/// The pages of a pool, which no word of the operation names.
#[derive(Clone, Copy)]
pub struct Pool {
    /// The bytes of a page.
    pub page_bytes: usize,
}
/// Small pages.
pub const SMALL: Pool = Pool { page_bytes: 64 };
/// Large ones.
pub const LARGE: Pool = Pool { page_bytes: 128 };

#[part]
pub fn copy<const S: Pool, const W: usize, n: Live<ROWS>>(x: In![f32; n, W], y: Out![f32; n, W]) {
    items![n];
    let [x] = ports![x];
    y = op("o/f", [W, any], [x]);
}

/// The rows of the texts, one behind the other: a text has the first and one of the others.
#[kernel_contract({ binary: ONE, S: SMALL, W: 8, on: [A, B] }, { binary: ONE, S: LARGE, W: 8, on: B }, { binary: ONE, S: SMALL, W: 8, on: B }, { binary: ONE, S: SMALL, W: 16, on: B },)]
pub fn c<const S: Pool, const W: usize, rows: Live<ROWS>>(io: copy::Buffers<S, W, rows>) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            y: &mut io.y,
        },
    );
    copy(io);
    in_ranges![];
}

const A: BatchBucketWire = class(1);
const B: BatchBucketWire = class(2);
const C: BatchBucketWire = class(4);

const fn class(rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: rows,
    }
}

/// The catalog's entry for row `nth` at `place`, as a kernel crate makes it of the contract's
/// answer. What it builds is no matter here: it says that it was chosen.
fn entry(nth: usize, place: BatchBucketWire) -> KernelEntryWire {
    let row = c::variant(nth, ParamIxWire(0), 3).expect("each row by itself is right");
    let beside = EntryVariant {
        ops: row.ops().expect("its operations"),
        buffers: vec![],
        copied: vec![None],
        keyed: None,
        keys: vec![],
        formats: vec![],
        for_value: vec![],
        origin: None,
    };
    let contract = row.contract().expect("its contract");
    let at = EntryPlace {
        buckets: &[],
        part: PartPatternWire::Whole,
    };
    KernelEntryWire {
        id: format!("row {nth} at {}", place.tokens),
        covers: CoversWire {
            buckets: vec![place],
            ..covers(&contract, &beside, "card", &at).expect("what the row covers")
        },
        build: KernelBuild::Whole(|_| Err("chosen")),
    }
}

/// What a plan is told that asks for the operation of width 8 at `place`.
fn asked(entries: Vec<KernelEntryWire>, place: BatchBucketWire) -> SelectError {
    let of = &entries[0].covers.ops[0];
    let word = |w: &WordRuleWire| match w {
        WordRuleWire::Is(w) => *w,
        _ => 0,
    };
    let policy = PolicyWire {
        ops: vec![RegisteredSpecWire {
            id: of.op.clone(),
            attributes: of.words.iter().map(word).collect(),
        }],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: "card".into(),
        ops: vec![NeedOpWire {
            node: NodeIdWire {
                base: NodeIxWire(1),
                sub: 0,
            },
            mode: of.mode,
            steps: of.steps,
            inputs: vec![],
            op: 0,
            len: word(&of.len),
        }],
        bucket: place,
        max_picked_tokens: place.requests,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: None,
        params: vec![],
        rank: 0,
        device: 1,
        ranks: vec![1],
    };
    let catalog = KernelCatalogWire {
        entries: entries.clone(),
        ..Default::default()
    };
    match catalog.select(&need) {
        Err(e) => e,
        Ok(_) => unreachable!("no entry here builds"),
    }
}

#[test]
fn a_plan_refuses_two_rows_that_serve_one_place_and_cover_the_same() {
    let first = || vec![entry(0, A), entry(0, B)];
    let with = |nth: usize, place| [first(), vec![entry(nth, place)]].concat();
    let chosen = |id: &str| SelectError::NotBuilt(id.into(), "chosen");
    let two = |nth: usize| SelectError::Ambiguous {
        ops: 1,
        entries: vec!["row 0 at 2".into(), format!("row {nth} at 2")],
    };
    // lists/8f35ba: another pool at the same place. lists/fa7a79: the very same row there.
    assert_eq!(asked(with(1, B), B), two(1));
    assert_eq!(asked(with(2, B), B), two(2));
    // Their honest twins, one edit away: at a place of its own, or of another operation.
    assert_eq!(asked(with(1, C), B), chosen("row 0 at 2"));
    assert_eq!(asked(with(1, C), C), chosen("row 1 at 4"));
    assert_eq!(asked(with(3, B), B), chosen("row 0 at 2"));
}
