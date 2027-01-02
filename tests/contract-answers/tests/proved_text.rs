//! **The text of `kv_write` that is proved whole is no copy that drifts**: at every row of the
//! H100's contract and at every size that the contract is asked,
//! `coral_plan_contract_builders::proved::kv_write::kv_write` gives the contract that the text of
//! the card's crate gives, or refuses where that refuses. The proof is of the first, a server runs
//! the second.
//!
//! All that a finished contract has is held: its data, its builds, operations, copies, buffers and
//! parameters, and what stands beside them. Each number of the row changed by itself has to be
//! seen, and a fact left out too.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_contract_builders::proved::kv_write::{kv_write as proved, KvFormats, KvSizes, KvText};
use coral_plan_contract_builders::wire::{contract_back, view_back};
use coral_plan_contract_builders::{
    bf16, build,
    buffer::Usage,
    contract::{BuiltContract, OpDoes},
    i32, i64, AskedSizes, ParamIxWire, WhyNot,
};
use coral_kernel_h100::binaries::code::VLLM_KV_WRITE_FLASH_BF16_B512;
use coral_kernel_h100::contracts::paged::kv_write::kv_write as real;
use coral_kernel_h100::pools::{HEADS_16_16, HEADS_16_2, HEADS_16_4, HEADS_32_8};
use coral_kernel_contract_parts::paged::PagedKv;
use coral_plan_ir::ids::ParamIx;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::data::ContractWire;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_test_contract_answers::{contracts, name_of, said};

/// One size that each row takes.
const SIZE: [usize; 3] = [8, 8, 64];

/// The rows of the contract, in its order.
fn rows() -> [KvText; 4] {
    let of = |p: PagedKv, hidden, fused, turned, joined| KvText {
        s: KvSizes {
            kv_heads: p.KV_HEADS,
            head: p.HEAD,
            page: p.PAGE,
            kv: p.KV,
            page_bytes: p.PAGE_BYTES,
            k_at: p.K_AT,
            v_at: p.V_AT,
            table_row: p.TABLE_ROW,
            max_slots: p.MAX_SLOTS,
            max_pages: p.MAX_PAGES,
            fused,
        },
        longest: p.MAX_LEN,
        hidden,
        turned,
        joined,
    };
    [
        of(HEADS_32_8, 4096, 6144, 128, false),
        of(HEADS_16_2, 2048, 9216, 64, true),
        of(HEADS_16_4, 4096, 3072, 128, false),
        of(HEADS_16_16, 2048, 2048, 128, false),
    ]
}

/// All that a finished contract has, each part with its name, printed from all of its fields.
#[derive(Clone)]
struct Told {
    contract: ContractWire,
    beside: Vec<(&'static str, String)>,
}

impl Told {
    /// The parts in which `self` is another than `other`.
    fn unlike(&self, other: &Told) -> Vec<&'static str> {
        let (a, b) = (&self.contract, &other.contract);
        let mut out = vec![];
        let mut held = |name, same: bool| {
            if !same {
                out.push(name);
            }
        };
        held("events", a.events.len() == b.events.len());
        for (x, y) in a.events.iter().zip(&b.events) {
            held("launches", x.launches == y.launches);
            held("reads", x.reads == y.reads);
            held("writes", x.writes == y.writes);
            held("facts", x.int_pre == y.int_pre);
            held("facts after", x.int_post == y.int_post);
            held("events before", x.preds == y.preds);
        }
        held("items", a.items == b.items);
        held("inputs", a.inputs == b.inputs);
        held("body", a.body == b.body);
        held("outputs", a.outputs == b.outputs);
        assert_eq!(a == b, out.is_empty(), "a part of the data is not held");
        assert_eq!(self.beside.len(), other.beside.len());
        for (x, y) in self.beside.iter().zip(&other.beside) {
            assert_eq!(x.0, y.0);
            if x.1 != y.1 {
                out.push(x.0);
            }
        }
        out
    }
}

/// What the macro's text says of `row`, as `finish` gave it. None: it refuses.
fn of_macro(row: usize, [rows, reqs, pages]: [usize; 3]) -> Option<Told> {
    let [tokens, requests, held, slots] = [0, 1, 2, 3].map(ParamIxWire);
    let v = real::variant(row, tokens, rows, requests, reqs, held, pages, slots).ok()?;
    // The names of the numbers are the header's, the same at each size.
    let params: Vec<&str> = {
        let all = real::declared(0, &[8, 8, 64]).expect("the size is taken");
        all.params.iter().map(|p| p.name).collect()
    };
    let keys = v.keys().ok()?;
    assert!(keys.is_empty(), "a port with a key of its own is not held");
    Some(Told {
        contract: v.contract().ok()?,
        beside: vec![
            ("builds", format!("{:?}", v.entries().ok()?)),
            ("ops", format!("{:?}", v.ops().ok()?)),
            ("copies", format!("{:?}", v.copies().ok()?)),
            ("buffers", format!("{:?}", v.buffers().ok()?)),
            ("bytes", format!("{:?}", v.bytes().ok()?)),
            ("params", format!("{params:?}")),
            ("masked", format!("{:?}", v.masked().ok()?)),
            ("places", format!("{:?}", v.places().ok()?)),
            ("once", format!("{:?}", v.once().ok()?)),
            ("keyed", format!("{:?}", v.keyed().ok()?)),
        ],
    })
}

/// What the proved text says of the row `z`, as `finish` gave it, or why it refuses.
fn of_proof(z: KvText, sizes: [usize; 3]) -> Result<BuiltContract, WhyNot> {
    let asked = AskedSizes {
        sizes: sizes.to_vec(),
        params: (0..4).map(ParamIx).collect(),
    };
    let f = KvFormats {
        of: bf16,
        slot: i64,
        word: i32,
    };
    proved(asked, &build(&VLLM_KV_WRITE_FLASH_BF16_B512), z, f)
}

/// `k` in the form in which the macro's own is asked.
fn told(k: BuiltContract) -> Told {
    let ops = k.ops.iter().map(|o| {
        let does = match o.does {
            OpDoes::Compute => OpModeWire::Compute,
            OpDoes::Store(n) => OpModeWire::Store(n),
            OpDoes::Gather => OpModeWire::Gather,
        };
        (does, o.name, o.words.clone(), o.len)
    });
    let ops: Vec<_> = ops.collect();
    let buffers = k.buffers.iter().map(|b| {
        let used = match b.buffer.usage {
            Usage::Read => BinaryUse::Read,
            Usage::Pool => BinaryUse::Pool,
            Usage::Fact => BinaryUse::Fact,
            other => panic!("a buffer of this contract is for {other:?}"),
        };
        assert_eq!((b.buffer.gpu.this, b.buffer.gpu.of), (0, 1));
        let gpu: Option<u64> = None;
        (BufferIxWire(b.buffer.ix.0), b.name, used, gpu)
    });
    let buffers: Vec<_> = buffers.collect();
    let bytes = k.buffers.iter().map(|b| {
        let ix = BufferIxWire(b.buffer.ix.0);
        (ix, b.bytes, b.most)
    });
    let bytes: Vec<_> = bytes.collect();
    assert!(
        k.keys.is_empty() && k.together.is_none() && k.idle.is_empty() && k.own_reads.is_empty()
    );
    let masked: Vec<_> = k.masked.into_iter().map(view_back).collect();
    let keyed = k.keyed.iter().map(|b| BufferIxWire(b.0));
    let keyed: Vec<_> = keyed.collect();
    Told {
        contract: contract_back(k.contract).expect("no fact is about a stored value"),
        beside: vec![
            ("builds", format!("{:?}", k.builds)),
            ("ops", format!("{ops:?}")),
            ("copies", format!("{:?}", k.copies)),
            ("buffers", format!("{buffers:?}")),
            ("bytes", format!("{bytes:?}")),
            ("params", format!("{:?}", k.params)),
            ("masked", format!("{masked:?}")),
            ("places", format!("{:?}", k.places)),
            ("once", format!("{:?}", k.once)),
            ("keyed", format!("{keyed:?}")),
        ],
    }
}

/// What tells the row `z` of the proof from row `row` of the macro at `sizes`. Empty: nothing.
fn unlike(row: usize, z: KvText, sizes: [usize; 3]) -> Vec<&'static str> {
    match (of_macro(row, sizes), of_proof(z, sizes).ok().map(told)) {
        (None, None) => vec![],
        (Some(_), None) => vec!["the proof refuses"],
        (None, Some(_)) => vec!["the macro refuses"],
        (Some(a), Some(b)) => a.unlike(&b),
    }
}

#[test]
fn the_proved_text_is_the_macros_at_every_size() {
    let text = contracts::ALL
        .iter()
        .find(|t| name_of(t) == "H100/kv_write");
    let text = text.expect("the H100 has the contract");
    let rows = rows();
    assert_eq!(usize::try_from(text.3), Ok(rows.len()), "a row has no text");
    let all = said(text).expect("each row has an answer");
    let (mut taken, mut refused, mut past, mut other, mut wrong) = ([0; 4], 0, 0, 0, vec![]);
    for a in &all.asked {
        // A row that is not there, a size too few or too many and one below 0 are no question to a
        // text of one row.
        let sizes: Option<Vec<usize>> = a.args.iter().map(|n| usize::try_from(*n).ok()).collect();
        let sizes = sizes.and_then(|s| <[usize; 3]>::try_from(s).ok());
        let row = usize::try_from(a.row).ok().filter(|r| *r < rows.len());
        let (Some(row), Some(sizes)) = (row, sizes) else {
            assert!(a.answer.is_none());
            other += 1;
            continue;
        };
        // Past the most pages the text is made, with a bound that is false at its sizes, and
        // `declared` refuses it for that. So it does with whichever text.
        match (&a.answer, of_macro(row, sizes)) {
            (Some(_), Some(_)) => taken[row] += 1,
            (None, None) => refused += 1,
            (None, Some(_)) => {
                assert!(sizes[2] > rows[row].s.max_pages, "row {row} at {sizes:?}");
                past += 1;
            }
            (Some(_), None) => panic!("row {row} at {sizes:?}: declared, and not made"),
        }
        let why = unlike(row, rows[row], sizes);
        if !why.is_empty() {
            wrong.push(format!("row {row} at {sizes:?}: {why:?}"));
        }
    }
    println!(
        "kv_write: {} of {} questions alike; taken by row {taken:?}, refused {refused}, made with a bound that is false {past}; {other} are no question to one row",
        all.asked.len() - other - wrong.len(),
        all.asked.len() - other
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(
        taken.iter().all(|n| *n > 0) && refused > 0 && past > 0,
        "{taken:?}, {refused}"
    );
}

/// A change of a row, by name.
type Change = (&'static str, fn(&mut KvText));

#[test]
fn each_number_of_a_row_is_seen() {
    const EACH: [Change; 15] = [
        ("kv_heads", |z| z.s.kv_heads += 1),
        ("head", |z| z.s.head *= 2),
        ("page", |z| z.s.page *= 2),
        ("kv", |z| z.s.kv *= 2),
        ("page_bytes", |z| z.s.page_bytes *= 2),
        ("k_at", |z| z.s.k_at = z.s.v_at),
        ("v_at", |z| z.s.v_at = z.s.k_at),
        ("table_row", |z| z.s.table_row *= 2),
        ("max_slots", |z| z.s.max_slots *= 2),
        ("max_pages", |z| z.s.max_pages -= 1),
        ("fused", |z| z.s.fused *= 2),
        ("longest", |z| z.longest -= 1),
        ("hidden", |z| z.hidden *= 2),
        ("turned", |z| z.turned /= 2),
        ("joined", |z| z.joined = !z.joined),
    ];
    let mut unseen = vec![];
    for (row, z) in rows().into_iter().enumerate() {
        assert_eq!(unlike(row, z, SIZE), Vec::<&str>::new(), "row {row}");
        for (name, change) in EACH {
            let mut z = z;
            change(&mut z);
            let why = unlike(row, z, SIZE);
            println!("row {row}, another {name}: {why:?}");
            // How many values are turned is said only where the keys are joined ones: no other row
            // has a word for it.
            if name == "turned" && !z.joined {
                assert!(why.is_empty(), "row {row}: {why:?}");
            } else if why.is_empty() {
                unseen.push(format!("row {row}, {name}"));
            }
        }
    }
    assert!(unseen.is_empty(), "not seen: {unseen:?}");
}

#[test]
fn another_stride_and_the_values_place_are_seen_where_they_are_said() {
    let row = rows()[0];
    let mut stride = row;
    stride.s.fused = 3072;
    assert!(unlike(0, stride, SIZE).contains(&"launches"));
    // The keys and the values each in the other's place: the text is made, and stores each where
    // the other is read.
    let mut places = row;
    (places.s.k_at, places.s.v_at) = (row.s.v_at, row.s.k_at);
    let why = unlike(0, places, SIZE);
    assert!(
        why.contains(&"launches") && why.contains(&"writes"),
        "{why:?}"
    );
    // The keys in the values' place, and these there too: no text is made (`twice.rs`), for one of
    // the two would be lost.
    let mut place = row;
    place.s.k_at = row.s.v_at;
    let why = of_proof(place, SIZE).err();
    assert_eq!(
        why,
        Some("an output gets a value twice, or nothing says that two outputs lie apart")
    );
}

#[test]
fn a_fact_left_out_is_seen() {
    let whole = of_macro(0, SIZE).expect("the size is taken");
    let facts = whole.contract.events[0].int_pre.len();
    assert!(facts > 0);
    for n in 0..facts {
        let mut k = told(of_proof(rows()[0], SIZE).expect("the size is taken"));
        k.contract.events[0].int_pre.remove(n);
        assert_eq!(whole.unlike(&k), ["facts"], "fact {n} of {facts}");
    }
    println!("{facts} facts, each left out once and seen");
}
