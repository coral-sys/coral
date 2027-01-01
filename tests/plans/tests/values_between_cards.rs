//! **A value of one card is made of another card's words only where a launch of both brings them.**
//! A kernel of one card reads that card alone, so no text may promise it a value of another card's
//! buffer. Every kernel of both cards is asked, as a start is handed it: a start runs none that is
//! not in the table. Each is handed to the plan verifier's check of the cards too, with each buffer
//! on its rank's card: so a text by which an event speaks of another card's buffer is found here,
//! before a plan has it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::unsent;
use coral_plan_kernel_declarations::kernel_of;
use coral_device_h100::H100Kernels;
use coral_device_mi210::Mi210Kernels;
use coral_plan_ir::data::{
    AffineData, AllocData, BindingData, BufferData, ContractData, DeviceData, DeviceKindData,
    EventData, FrameData, LinearData, OperandData, PlanData, UnitData, ViewData,
};
use coral_plan_ir::ids::{ContractIx, StreamIx};
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations};
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::devices::{check_plan_on_devices, fact_off_device, view_off_device};
use coral_plan_schema::declared::DeclaredWire;
use std::collections::{BTreeMap, BTreeSet};

/// The texts that give a card a value of another card's words though nothing sends them, each with
/// why it may.
const EQUAL_BY_ITS_WORD: [(&str, &str); 1] = [(
    "router_on_each",
    "four cards choose from the same numbers; the step compares the lists of every layer before a token goes out, and the server ends where they differ",
)];

type Set = BTreeSet<u64>;

/// The card that `v` lies on.
fn card_of(x: &DeclaredKernel, v: &ViewData) -> u64 {
    x.roles[v.cells[0].buffer.0 as usize].rank
}

/// The buffers that `v` reads: those of its cells, and of the words in their places and in its
/// guards.
fn read_by(v: &ViewData) -> Set {
    let places = v.cells.iter().map(|c| &c.offset);
    let words = places.chain(&v.guards).flat_map(|a| &a.words);
    let cells = v.cells.iter().map(|c| c.buffer.0);
    words.map(|(_, w)| w.buffer.0).chain(cells).collect()
}

fn cards(e: &EventData) -> Set {
    e.launches.iter().map(|l| l.rank).collect()
}

/// The buffers whose words may lie in each buffer after `events`: what an event writes is made of
/// what it reads and of what lay there.
fn brought(events: &[EventData]) -> BTreeMap<u64, Set> {
    let mut held: BTreeMap<u64, Set> = BTreeMap::new();
    for e in events {
        assert!(
            cards(e).len() < 2 || e.launches.iter().all(|l| l.comm.is_some()),
            "one event of several cards is a call of a library"
        );
        let mut from: Set = e.reads.iter().flat_map(read_by).collect();
        let more: Set = from
            .iter()
            .filter_map(|b| held.get(b))
            .flatten()
            .copied()
            .collect();
        from.extend(more);
        for to in e.writes.iter().flat_map(|v| &v.cells) {
            held.entry(to.buffer.0).or_default().extend(&from);
        }
    }
    held
}

/// The ports that the operand `of` is made of.
fn ports(c: &ContractData, of: &OperandData) -> Set {
    let (mut out, mut seen, mut left) = (Set::new(), Set::new(), vec![of]);
    while let Some(o) = left.pop() {
        let node = match o {
            OperandData::Input(p) => {
                out.insert(*p);
                continue;
            }
            OperandData::Body(n) => *n,
            OperandData::Carry { init, body, .. } | OperandData::Extended { init, body, .. } => {
                out.insert(*init);
                *body
            }
        };
        if seen.insert(node) {
            left.extend(&c.body[node as usize].args);
        }
    }
    out
}

/// How many values of `x` are made of another card's port, and those of which nothing brings the
/// words of that port, nor of its mirror on another card: the buffer and card of the value, and of
/// the port.
fn unsent(x: &DeclaredKernel) -> (usize, BTreeSet<[(u64, u64); 2]>) {
    let c = &x.contract;
    let held = brought(&c.events);
    let first = |p: u64| c.inputs[p as usize].mirror.unwrap_or(p);
    let place = |v: &ViewData| (v.cells[0].buffer.0, card_of(x, v));
    let (mut asked, mut out) = (0, BTreeSet::new());
    for o in &c.outputs {
        let cells: Set = o.view.cells.iter().map(|c| c.buffer.0).collect();
        let sent = cells.iter().filter_map(|b| held.get(b)).flatten();
        let there: Set = sent.chain(&cells).copied().collect();
        for p in ports(c, &o.source) {
            let port = &c.inputs[p as usize].view;
            if card_of(x, port) == card_of(x, &o.view) {
                continue;
            }
            asked += 1;
            let mut alike = (0..c.inputs.len() as u64).filter(|q| first(*q) == first(p));
            let comes = |q: u64| {
                let cells = &c.inputs[q as usize].view.cells;
                cells.iter().any(|c| there.contains(&c.buffer.0))
            };
            if !alike.any(comes) {
                out.insert([place(&o.view), place(port)]);
            }
        }
    }
    (asked, out)
}

/// `x` with each launch of several cards cut into one a card, which sends nothing. None if it has
/// no such launch.
fn cut(mut x: DeclaredKernel) -> Option<DeclaredKernel> {
    let events = std::mem::take(&mut x.contract.events);
    let several = events.iter().any(|e| cards(e).len() > 1);
    let one = |(e, card): (&EventData, u64)| {
        let mut e = e.clone();
        e.launches.retain(|l| l.rank == card);
        e.reads.retain(|v| card_of(&x, v) == card);
        e.writes.retain(|v| card_of(&x, v) == card);
        e
    };
    let all = events
        .iter()
        .flat_map(|e| cards(e).into_iter().map(move |r| (e, r)));
    let apart = all.map(one).collect();
    x.contract.events = apart;
    several.then_some(x)
}

/// How the plan verifier's check of the cards says that an event of `x` speaks of a buffer of
/// another card, in a plan of this one call with each rank on the card of its number and each
/// buffer on the card of its rank; none where no event does.
fn off_its_card(x: &DeclaredKernel) -> Option<&'static str> {
    let number = |constant| LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let zero = || AffineData {
        linear: number(0),
        words: vec![],
    };
    // The events alone: a plan has a contract with `once!` in two halves, and of the whole one the
    // check says that it names a buffer that no event reads.
    let mut contract = ContractData {
        events: x.contract.events.clone(),
        items: zero(),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    for l in contract.events.iter_mut().flat_map(|e| &mut e.launches) {
        l.device = l.rank;
    }
    let ranks = contract.events.iter().flat_map(cards);
    let last = ranks
        .chain(x.roles.iter().map(|r| r.rank))
        .max()
        .unwrap_or(0);
    let device = |ordinal| DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: "a card".into(),
        },
        ordinal,
    };
    let plan = PlanData {
        units: vec![UnitData {
            contract: ContractIx(0),
            binding: BindingData {
                body_nodes: vec![],
                item_group: zero(),
                item_index: zero(),
                inputs: vec![],
                outputs: vec![],
            },
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        captured: None,
        hints: vec![],
        frame: FrameData {
            params: vec![],
            allocs: (x.roles.iter())
                .map(|r| AllocData {
                    device: r.rank,
                    tiles: vec![number(1 << 40)],
                })
                .collect(),
            buffers: (0..x.roles.len() as u64)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
    };
    let all: Vec<DeviceData> = (0..=last).map(device).collect();
    match check_plan_on_devices(&all, &plan, 0, &[contract], &mut 0) {
        // Every other refusal is of a question behind this one, about what a launch is given: it is
        // asked of a finished plan.
        Err(Refusal::Failed { cause, .. })
            if [view_off_device(), fact_off_device()].contains(&cause) =>
        {
            Some(cause)
        }
        _ => None,
    }
}

type Declared = fn(&str, u64, &[i64]) -> Option<DeclaredKernel>;
/// A card's name, its kernels with the most of each size, and what a start is handed of one.
type Card = (&'static str, Vec<(&'static str, &'static [i64])>, Declared);

fn both() -> [Card; 2] {
    let h100 = coral_kernel_h100::declared::KERNELS;
    let mi210 = coral_kernel_mi210::declared::KERNELS;
    [
        (
            "H100",
            h100.iter().map(|k| (k.text.name, k.most)).collect(),
            H100Kernels::declared,
        ),
        (
            "MI210",
            mi210.iter().map(|k| (k.text.name, k.most)).collect(),
            Mi210Kernels::declared,
        ),
    ]
}

/// The lists of sizes that a kernel is tried at, small ones first: no size is above its most, and
/// one that may be large is a number of pages.
fn tried(most: &[i64]) -> Vec<Vec<i64>> {
    const ROWS: [i64; 14] = [1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 256, 512, 1_024, 2_048];
    const PAGES: [i64; 4] = [1_024, 2_432, 35_840, 49_152];
    let mut out: Vec<Vec<i64>> = vec![];
    for pages in PAGES {
        for rows in ROWS {
            for few in ROWS.iter().filter(|n| **n <= rows) {
                for large in 0..=most.len() {
                    let size = |i: usize| {
                        if i >= large {
                            pages
                        } else {
                            [rows, *few][i.min(1)]
                        }
                    };
                    let args = (0..most.len()).map(size).collect();
                    if !out.contains(&args) {
                        out.push(args);
                    }
                }
            }
        }
    }
    out
}

/// Each row of `name` that has a contract at a size of `tried`, at the first such.
fn rows(name: &str, declared: Declared, tried: &[Vec<i64>]) -> Vec<DeclaredKernel> {
    // A row that has none may only want another size, so some more are asked behind it.
    const GAP: usize = 6;
    let (mut out, mut without) = (vec![], 0);
    for row in 0.. {
        match tried.iter().find_map(|a| declared(name, row, a)) {
            Some(x) => {
                out.push(x);
                without = 0;
            }
            None if without == GAP => break,
            None => without += 1,
        }
    }
    out
}

#[test]
fn no_value_is_of_a_card_that_sends_nothing() {
    let (mut unlike, mut asked) = (BTreeSet::new(), 0);
    for (card, table, declared) in both() {
        let (mut contracts, mut values, mut joint) = (0, 0, 0);
        for (name, most) in &table {
            let all = rows(name, declared, &tried(most));
            assert!(!all.is_empty(), "{card}, {name}: no contract at any size");
            contracts += all.len();
            for x in all {
                let (n, alone) = unsent(&x);
                values += n;
                assert_eq!(off_its_card(&x), None, "{card}, {name}");
                if !alone.is_empty() {
                    unlike.insert(*name);
                }
                // The control: once nothing is sent, each kernel that sends is found.
                if let Some(x) = cut(x) {
                    joint += 1;
                    assert!(
                        !unsent(&x).1.is_empty(),
                        "{card}, {name}: its launch of several cards is cut, and nothing misses it"
                    );
                }
            }
        }
        println!("{card}: {} kernels, {contracts} contracts, {joint} of them send; {values} values of another card's words", table.len());
        asked += joint;
    }
    assert!(asked > 0, "no kernel sends anything");
    let named: BTreeSet<&str> = EQUAL_BY_ITS_WORD.iter().map(|x| x.0).collect();
    assert_eq!(
        unlike, named,
        "a card is promised a value of another card's words, and no launch of both brings them"
    );
}

#[test]
fn a_launch_of_one_card_gives_another_nothing() {
    let handed = |x: Option<DeclaredWire>| kernel_of(x.expect("a contract")).expect("handed over");
    for (name, x) in [
        ("copied", unsent::copied::declared(0, &[4])),
        ("picked", unsent::picked::declared(0, &[4])),
        ("stored_over", unsent::stored_over::declared(0, &[4])),
    ] {
        let (asked, alone) = unsent(&handed(x));
        assert_eq!((asked, alone.len()), (1, 1), "{name}: {alone:?}");
    }
    assert_eq!(
        unsent(&handed(unsent::sent::declared(0, &[4]))),
        (1, BTreeSet::new())
    );
}

/// Cards that are alike say facts each of its own buffers, and the plan verifier takes it. Were the
/// first launch to ask for the other card as well, it would refuse the text.
#[test]
fn cards_that_are_alike_speak_each_of_its_own_buffers() {
    let mut x = kernel_of(unsent::alike_places::declared(0, &[4]).expect("a contract"))
        .expect("handed over");
    let events = &x.contract.events;
    assert_eq!(events.len(), 4);
    assert!(events.iter().all(|e| e.launches.len() == 1));
    assert!(!events[1].int_pre.is_empty() && !events[1].int_post.is_empty());
    assert_eq!(off_its_card(&x), None);
    let others = events[1].int_pre.clone();
    x.contract.events[0].int_pre.extend(others);
    assert_eq!(off_its_card(&x), Some(fact_off_device()));
}
