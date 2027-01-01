//! Each chip's scores over its part of every text and how many entries that part has, as two nodes
//! of the plan ([`crate::checked::part_scores`]): a hand-made contract for two chips and the text
//! that the emitter writes are held against each other, and another part, other codes, the first
//! rows of another table, a port over other entries and a fact that nobody says are refused by
//! their names.
use super::by_hand::Hand;
use super::closed::{of_entries, BEFORE, LENS, ROWS, STARTS, TABLE, TABLED, UP_TO};
use super::kept_read::entries_port;
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::checked::unit::{refusals, NodeSeen, SeenAs, Unchecked, ValueSeen, WhoHasWhat};
use crate::emit::part_scores::{part_count, part_scores, StepAsked};
use crate::emit::search::SearchIndex;
use crate::ir::Element::{self, Bf16, F8E4M3Fn, F32, I32, U32, U8};
use crate::ir::Val;
use crate::layout::MeshShape;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

const CHIPS: usize = 2;
const HEADS: u64 = 2;
const WIDTH: u64 = 4;
/// Positions of a block, entries of a page, pages of a list and of the index.
const BLOCK: u64 = 2;
const EACH: u64 = 2;
const LISTED: usize = 4;
const STORED: u64 = 6;
/// The entries of a text that one chip has at the most.
const PLACES: u64 = LISTED as u64 / CHIPS as u64 * EACH;
/// Another table as long as that of the first rows.
const OTHER_STARTS: u64 = 4;
/// Each chip's queries, weights, codes, scales and another index's codes.
const OWN: [[u64; 5]; CHIPS] = [[5, 6, 7, 8, 14], [10, 11, 12, 13, 15]];
/// Which of them are the codes.
const CODES: usize = 2;
/// Where the chips' scores go, and their counts.
const LEFT: [[u32; CHIPS]; 2] = [[16, 17], [18, 19]];
/// The chip's node of the count, behind the scores of all chips.
const COUNT: usize = CHIPS;

/// The contract: a node of scores for each chip, over its own copy of the index.
fn contract() -> Hand {
    let (rows, texts) = (ROWS as u64, TABLED);
    let mut h = Hand::new(ROWS, 0);
    h.params[2].1 = STORED as i64;
    h.params.push((1, TABLED as i64));
    let step = |h: &mut Hand, element, shape: &[u64], at: u64| {
        assert_eq!(h.array(element, shape), BufferIxWire(at));
    };
    step(&mut h, I32, &[texts], LENS);
    step(&mut h, I32, &[texts + 1], STARTS);
    step(&mut h, I32, &[rows], UP_TO);
    step(&mut h, I32, &[texts], BEFORE);
    step(&mut h, I32, &[texts + 1], OTHER_STARTS);
    let own: [(Element, Vec<u64>); 4] = [
        (Bf16, vec![rows, HEADS * WIDTH]),
        (Bf16, vec![rows, HEADS]),
        (U8, vec![STORED, EACH, WIDTH]),
        (U32, vec![STORED, EACH]),
    ];
    for (chip, its) in OWN.iter().enumerate() {
        for ((element, shape), at) in own.iter().zip(its) {
            step(&mut h, *element, shape, *at);
            h.on_chip(*at as usize, chip);
        }
        if chip == 0 {
            step(&mut h, I32, &[texts, LISTED as u64], TABLE);
        }
    }
    for (chip, its) in OWN.iter().enumerate() {
        let (element, shape) = &own[CODES];
        step(&mut h, *element, shape, its[4]);
        h.on_chip(its[4] as usize, chip);
    }
    for (slots, long) in LEFT.iter().zip([PLACES, 1]) {
        for (chip, slot) in slots.iter().enumerate() {
            step(&mut h, F32, &[rows, long], u64::from(*slot));
            h.on_chip(*slot as usize, chip);
        }
    }
    let mut counts = vec![];
    for (chip, its) in OWN.iter().enumerate() {
        let mut args = vec![
            h.row(BufferIxWire(its[0]), Bf16, (HEADS * WIDTH) as i64),
            h.row(BufferIxWire(its[1]), Bf16, HEADS as i64),
        ];
        let tables = [TABLE, UP_TO, STARTS].map(BufferIxWire);
        for (array, of, many) in [(its[2], F8E4M3Fn, WIDTH), (its[3], F32, 1)] {
            let pool = (BufferIxWire(array), of);
            let entry = [many as usize * of.bytes() as usize, 0, many as usize];
            args.push(OperandWire::Input(h.contract.inputs.len() as u64));
            let port = entries_port((EACH as usize, LISTED), pool, entry, tables);
            h.contract.inputs.push(port);
        }
        let parts = CHIPS as u64;
        let words = [HEADS, WIDTH, BLOCK, WIDTH, EACH, parts, chip as u64, PLACES];
        h.node("coral/block-scores", &words, &args, PLACES as i64);
        let [.., scales] = &args[..] else {
            panic!("four operands")
        };
        counts.push(scales.clone());
    }
    for (chip, scales) in counts.into_iter().enumerate() {
        let words = [EACH, CHIPS as u64, chip as u64, PLACES];
        h.node("coral/entries-of-part", &words, &[scales], 1);
    }
    h.event().int_pre.extend(of_entries(LISTED));
    h
}

/// Which of the program's values the text reads.
#[derive(Clone, Copy)]
struct Text {
    codes: Val,
    starts: Val,
}

/// The values of the program in their order: the tables of the step, then what each chip has for
/// itself.
const TABLES: [u64; 6] = [LENS, STARTS, UP_TO, BEFORE, OTHER_STARTS, TABLE];
const QUERY: Val = Val(6);
const WEIGHTS: Val = Val(7);
const RIGHT: Text = Text {
    codes: Val(8),
    starts: Val(1),
};
const SCALES: Val = Val(9);
const OTHER_CODES: Val = Val(10);

/// The text and the walk's word of it.
fn text(h: &Hand, of: Text) -> (NotedModule, WhoHasWhat) {
    let of_chips = (0..5).flat_map(|k| OWN.map(|its| its[k]));
    let takes = TABLES.into_iter().chain(of_chips);
    let takes = takes.map(|slot| ProgramTakesWire {
        slot: u32::try_from(slot).expect("a slot"),
        array: h.arrays.arrays[slot as usize].array.clone(),
        donated: false,
    });
    let chips = CHIPS as u64;
    let mut m = ModuleBuilder::new(MeshShape { chips }, takes.collect()).expect("sixteen arrays");
    let index = SearchIndex {
        codes: of.codes,
        scales: SCALES,
        lists: Val(5),
        parts: chips,
    };
    let asked = StepAsked {
        flat: QUERY,
        weights: WEIGHTS,
        starts: of.starts,
        closed: Val(2),
    };
    let before = m.notes_made();
    let scores = part_scores(&mut m, index, asked, (HEADS, BLOCK), 8).expect("scores");
    let of_scores = m.note_of(scores, before).expect("a note of them");
    let count = part_count(&mut m, of_scores).expect("a count of each part");
    let of_count = m.note_of(count, before).expect("a note of it");
    let gives = LEFT.iter().zip([PLACES, 1]).flat_map(|(slots, long)| {
        slots
            .iter()
            .zip(0..)
            .map(move |(slot, chip)| ProgramGivesWire {
                into: ProgramResultWire::Fresh(*slot),
                array: ProgramArrayWire {
                    element: F32,
                    shape: vec![ROWS as u64, long],
                    place: ProgramPlaceWire::OnChip(chip),
                },
            })
    });
    let done = m.finished(vec![scores, count], gives.collect());
    let done = done.expect("of their types");
    let nodes = [(scores, of_scores), (count, of_count)];
    let nodes = nodes.into_iter().flat_map(|(value, note)| {
        (0..chips).map(move |chip| NodeSeen {
            chip,
            at: ValueSeen {
                value,
                bits_of: None,
                of: SeenAs::Itself,
            },
            note,
        })
    });
    let who = WhoHasWhat {
        nodes: nodes.collect(),
        some: vec![],
    };
    (done, who)
}

/// What the check has against the nodes, held against `asked`. Of the results nothing is asked:
/// this contract names no output.
fn said(of: Text, asked: &Hand) -> Vec<Unchecked> {
    let (done, who) = text(&contract(), of);
    let d = asked.deployment();
    let (ops, codecs) = (&d.policy.ops, &d.policy.codecs);
    let all = refusals(&done, &d.contracts[0], ops, codecs, &who);
    let own = |x: &Unchecked| matches!(x, Unchecked::Node(..) | Unchecked::Unit(_));
    all.into_iter().filter(own).collect()
}

/// These nodes are refused in these words.
fn refused(nodes: impl IntoIterator<Item = usize>, why: &'static str) -> Vec<Unchecked> {
    let one = |b| Unchecked::Node(b, why);
    nodes.into_iter().map(one).collect()
}

/// What is said where the contract is another than that of the text.
fn unlike(change: impl FnOnce(&mut Hand)) -> Vec<Unchecked> {
    let mut asked = contract();
    change(&mut asked);
    said(RIGHT, &asked)
}

#[test]
fn each_chips_scores_and_their_count_are_taken() {
    assert_eq!(said(RIGHT, &contract()), []);
}

#[test]
fn a_node_with_other_words_is_refused() {
    let why = "another operator than the node's, or with other words";
    // The parts of the two chips exchanged, which the scores have as another word than the counts.
    for (first, word) in [(0, 6), (COUNT, 2)] {
        let exchanged = unlike(|h| {
            for chip in 0..CHIPS {
                h.ops[first + chip].attributes[word] = 1 - chip as u64;
            }
        });
        assert_eq!(exchanged, refused(first..first + CHIPS, why));
    }
    for (node, words) in [(0, &[0, 1, 2, 3, 4, 5, 7][..]), (COUNT, &[0, 1, 3])] {
        for word in words {
            let other = unlike(|h| h.ops[node].attributes[*word] += 1);
            assert_eq!(other, refused([node], why), "{node}, {word}");
        }
    }
}

#[test]
fn a_text_over_other_arrays_is_refused() {
    let codes = Text {
        codes: OTHER_CODES,
        ..RIGHT
    };
    let another = "a port that reads another array than the entries'";
    // A count reads the list of the scales alone.
    assert_eq!(said(codes, &contract()), refused(0..CHIPS, another));
    let starts = Text {
        starts: Val(4),
        ..RIGHT
    };
    let whose = "a contract that does not say which rows are whose";
    assert_eq!(said(starts, &contract()), refused(0..2 * CHIPS, whose));
}

/// A port over the next entry, over one more than are closed, or over another request's pages.
#[test]
fn a_contract_that_lists_other_entries_is_refused() {
    let elsewhere = "a port whose numbers stand elsewhere in the entries";
    let members = "a port with other members than the row's closed blocks";
    // The codes and the scales of chip 0; the count is of the scales' list.
    for (list, nodes) in [(2, &[0][..]), (3, &[0, COUNT])] {
        let of = |why| refused(nodes.iter().copied(), why);
        let next = unlike(|h| {
            let port = &mut h.contract.inputs[list];
            let long = if list == 2 { WIDTH } else { 4 };
            port.view.cells[0].offset.linear.constant += long as i64;
        });
        assert_eq!(next, of(elsewhere));
        let more = unlike(|h| h.contract.inputs[list].members.linear.constant += 1);
        assert_eq!(more, of(members));
        let of_another = unlike(|h| {
            let page = &mut h.contract.inputs[list].view.cells[0].offset.words[0].1;
            page.index.constant += LISTED as i64;
        });
        assert_eq!(of_another, of(elsewhere));
    }
}

/// Without any one fact of the tables and of the closed blocks all four nodes are refused.
#[test]
fn scores_without_a_fact_are_refused() {
    let mut taken = vec![];
    for (k, gone) in of_entries(LISTED).into_iter().enumerate() {
        let left = unlike(|h| h.event().int_pre.retain(|f| *f != gone));
        if left.len() != 2 * CHIPS {
            taken.push((k, gone, left));
        }
    }
    assert!(taken.is_empty(), "not asked for: {taken:?}");
}
