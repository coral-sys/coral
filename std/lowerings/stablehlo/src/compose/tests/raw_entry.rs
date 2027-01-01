//! The entry of a block out of the raw rows that its request keeps, made for the closing rows
//! alone: a hand-made contract and the text that the emitter's own functions write are held against
//! each other, and each lie of the text, of the walk or of the contract is refused by its name. The
//! step has more rows than an entry sees, and a line has numbers between the values and the gates
//! that no entry reads.
use crate::emit::NormInput;
use super::super::view::{linear, sum, word};
use super::attention::{C, P};
use super::by_hand::{dim, Hand, LIVE, PAGES};
use super::paged_window::{holds, By, BY, OTHER, TABLED, W};
use super::short_window::{of_had, old_in, ROWS};
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::checked::for_some::{ForSome, RunOfLines, SomeOperand, SomeSeen};
use crate::checked::note::LoweringNote;
use crate::checked::unit::{refusals, NodeSeen, SeenAs, Unchecked, ValueSeen, WhoHasWhat};
use crate::emit::dense::proved;
use crate::emit::raw_entry::raw_entry;
use crate::emit::reads::{ReadBy, Requests};
use crate::emit::rows::keep_rows;
use crate::emit::OperatorInput;
use crate::ir::Element::{F32, I32, I64, U32};
use crate::ir::Val;
use crate::layout::MeshShape;
use crate::proofs::operators::ProvedOperator;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

/// Numbers of an entry; of a line: values, others, gates; closing rows of a step.
const MANY: usize = 4;
const LINE: usize = 3 * MANY;
const CLOSING: u64 = 3;
/// Which run of a line the gates are, and where they begin.
const GATES: u64 = 2;
/// A block of as many rows as a window has, none before it, and entries in f32.
const WORDS: [u64; 4] = [W as u64, 0, MANY as u64, 1];
/// A row as it is.
const WHOLE: [u64; 4] = [1, MANY as u64, 0, MANY as u64];
/// The entry among the body's nodes.
const ENTRY: usize = 2;
/// The list of the closing rows, and another one, among the arrays.
const WHICH: Val = Val(8);
const OTHER_LIST: Val = Val(9);

/// The arrays that a second chip has for itself: those of the first at these places, in this order.
const OWN: [usize; 4] = [0, 1, 2, 3];
/// The pool of the second chip, and its result.
const POOL: BufferIxWire = BufferIxWire(14);
const RESULT: [usize; 2] = [10, 15];

/// The contract: raw values and gates, stored as rows of the pool, and the entry of each row's last
/// ones, the step's own among them.
fn contract() -> Hand {
    contract_of(&[BY])
}

/// The same on two chips, each with rows and a pool of its own, by the same tables.
fn on_two() -> Hand {
    contract_of(&[BY, By { pool: POOL, ..BY }])
}

/// The same of the chips that read by these.
fn contract_of(all: &[By]) -> Hand {
    let size = |n: usize| n as u64;
    let rows = size(ROWS);
    let mut h = Hand::new(ROWS as i64, 0);
    h.params.push((1, TABLED as i64));
    let raw = [
        h.array(F32, &[rows, size(MANY)]),
        h.array(F32, &[rows, size(MANY)]),
    ];
    h.array(U32, &[rows, size(MANY)]);
    let own = [
        h.array(U32, &[size(P), size(C), size(LINE)]),
        h.array(I32, &[size(TABLED), size(BY.lists)]),
        h.array(I32, &[size(TABLED)]),
        h.array(I32, &[size(TABLED) + 1]),
        h.array(I64, &[rows]),
    ];
    assert_eq!(own, [BY.pool, BY.table, BY.listed, BY.starts, BY.slots]);
    h.array(I32, &[CLOSING]);
    h.array(I32, &[CLOSING]);
    h.array(F32, &[CLOSING, size(MANY)]);
    let mut raws = vec![raw];
    if all.len() == 2 {
        let copies = OWN.map(|at| {
            let of = h.arrays.arrays[at].array.clone();
            h.array(of.element, &of.shape)
        });
        h.array(F32, &[CLOSING, size(MANY)]);
        for at in OWN.into_iter().chain([RESULT[0]]) {
            h.on_chip(at, 0);
        }
        for at in RESULT[0] + 1..=RESULT[1] {
            h.on_chip(at, 1);
        }
        raws.push([copies[0], copies[1]]);
    }
    for (by, raw) in all.iter().zip(raws) {
        entry_of(&mut h, by, raw);
    }
    h.event().int_pre.extend(facts());
    h
}

/// What one chip does: its rows, their store and the entry.
fn entry_of(h: &mut Hand, by: &By, raw: [BufferIxWire; 2]) {
    let made = raw.map(|x| {
        let row = h.row(x, F32, MANY as i64);
        h.node("coral/slice", &WHOLE, &[row], MANY as i64)
    });
    let mut args = vec![];
    for (half, node) in [0, GATES].into_iter().zip(made) {
        let OperandWire::Body(body) = node else {
            panic!("a node");
        };
        h.contract.inputs.push(old_in(by, (MANY, half), LINE));
        args.push(OperandWire::Extended {
            init: h.contract.inputs.len() as u64 - 1,
            body,
            count: by.count(),
            own: OwnItemsWire::up_to_reader(),
        });
    }
    h.node("coral/block-entry", &WORDS, &args, MANY as i64);
    h.event().writes.push(stored(by.pool));
}

/// Where the store writes: its fourth bound says which number of the launch counts the pages.
fn stored(pool: BufferIxWire) -> ViewWire {
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(1, &[]),
        linear(LINE as i64, &[]),
        linear(0, &[(1, PAGES)]),
        linear(C as i64, &[]),
    ];
    let line = 4 * LINE as i64;
    let place = [(line * C as i64, dim(3)), (line, dim(4)), (4, dim(2))];
    Hand::view(pool, F32, bounds, vec![], sum(0, &place, &[]))
}

/// What the contract says of the tables, of the host's words and of the slots.
fn facts() -> Vec<AssertWire> {
    let slot = |terms: &[(i64, VarWire)]| word(BY.slots, WordKindWire::I64, 0, terms);
    let own = || slot(&[(1, dim(0))]);
    let there = sum(0, &[], &[(1, own())]);
    let live = || vec![linear(0, &[(1, LIVE)])];
    let of_slots = [
        AssertWire::Distinct {
            rank: 1,
            bounds: live(),
            guards: vec![there.clone()],
            value: there.clone(),
        },
        holds(
            live(),
            vec![there],
            sum(-1, &[(C as i64, PAGES)], &[(-1, own())]),
        ),
        holds(
            vec![linear(ROWS as i64, &[(-1, LIVE)])],
            vec![],
            sum(-1, &[], &[(-1, slot(&[(1, dim(0)), (1, LIVE)]))]),
        ),
    ];
    [BY.facts(), of_had(ROWS), of_slots.to_vec()].concat()
}

/// How the text is written.
#[derive(Clone, Copy)]
struct Text {
    /// Where in a line the values and the gates are cut out.
    firsts: (u64, u64),
    /// Which nodes' bits the store is given at the values' and at the gates' place.
    stores: [usize; 2],
    /// The rows that are read for.
    which: Val,
    /// Whether the read is of the pool that the store left, and not of the one before it.
    behind: bool,
}

const RIGHT: Text = Text {
    firsts: (0, GATES * MANY as u64),
    stores: [0, 1],
    which: WHICH,
    behind: true,
};

/// The text and the walk's word of it.
fn text(h: &Hand, of: Text) -> (NotedModule, WhoHasWhat) {
    let array = |at: usize| h.arrays.arrays[at].array.clone();
    // On each chip the arrays come in one order, its own in their places.
    let chips = if h.arrays.arrays.len() > RESULT[1] {
        2
    } else {
        1
    };
    let mut slots: Vec<usize> = vec![];
    for at in 0..RESULT[0] {
        slots.push(at);
        if chips == 2 && OWN.contains(&at) {
            slots.push(RESULT[0] + 1 + at);
        }
    }
    let takes = slots.into_iter().map(|at| ProgramTakesWire {
        slot: at as u32,
        array: array(at),
        donated: false,
    });
    let takes = takes.collect();
    let mut m = ModuleBuilder::new(MeshShape { chips }, takes).expect("ten arrays");
    let rows = ROWS as u64;
    let made = [Val(0), Val(1)].map(|x| {
        let x = OperatorInput::Rows(x);
        proved(
            &mut m,
            NormInput::AsStored,
            ProvedOperator::Slice,
            &WHOLE,
            rows,
            &[x],
        )
        .expect("a run of columns")
    });
    let bits = made.map(|x| m.bits_as(x, U32).expect("as many bits"));
    let parts = [bits[of.stores[0]], Val(2), bits[of.stores[1]]];
    let new = m.concatenate(&parts, 1).expect("side by side");
    let (pool, line) = (Val(3), LINE as u64);
    let left = keep_rows(&mut m, pool, Val(7), new, (line, 0)).expect("a store");
    let tables = Requests {
        starts: Val(6),
        lens: Val(5),
        lists: Val(4),
    };
    let by = ReadBy {
        rows,
        places: W as u64,
        page: C as u64,
        wide: line,
    };
    let read = if of.behind { left } else { pool };
    let entry = raw_entry(
        &mut m,
        &WORDS,
        (tables, Some(of.which)),
        (read, by),
        of.firsts,
    );
    let entry = entry.expect("an entry");
    let gives = RESULT[..chips as usize].iter().map(|at| ProgramGivesWire {
        into: ProgramResultWire::Fresh(*at as u32),
        array: array(*at),
    });
    let done = m.finished(vec![entry], gives.collect());
    let done = done.expect("of its type");
    let note = |is: fn(&LoweringNote) -> bool| {
        let at = done.notes().iter().position(is);
        at.expect("a note of it")
    };
    let note = note(|n| matches!(n, LoweringNote::OfLines(_)));
    let LoweringNote::OfLines(own) = &done.notes()[note] else {
        panic!("a note of read rows");
    };
    let run = |run| {
        SomeOperand::Read(RunOfLines {
            read: own.read,
            run,
        })
    };
    let some = ForSome {
        of: ProvedOperator::BlockEntry,
        words: WORDS.to_vec(),
        which: of.which,
        operands: own.runs.iter().copied().map(run).collect(),
        value: entry,
        note,
        items: rows,
        long: MANY as u64,
    };
    let seen = |chip, value, of, note| NodeSeen {
        chip,
        at: ValueSeen {
            value,
            bits_of: None,
            of,
        },
        note,
    };
    let by = SeenAs::ForSome(SomeSeen {
        by: 0,
        items: rows,
        long: MANY as u64,
    });
    let on = |chip| {
        [
            seen(chip, made[0], SeenAs::Itself, 0),
            seen(chip, made[1], SeenAs::Itself, 1),
            seen(chip, entry, by, usize::MAX),
        ]
    };
    let nodes = (0..chips).flat_map(on).collect();
    (
        done,
        WhoHasWhat {
            nodes,
            some: vec![some],
        },
    )
}

/// What the check has against the nodes and the walk's values, held against `asked`. Of the pool
/// that is left and of the result nothing is asked here: this contract names no output.
fn said(of: Text, asked: &Hand, lie: impl FnOnce(&mut WhoHasWhat)) -> Vec<Unchecked> {
    said_of(&contract(), of, asked, lie)
}

/// The same of the text that stands for `own`.
fn said_of(
    own: &Hand,
    of: Text,
    asked: &Hand,
    lie: impl FnOnce(&mut WhoHasWhat),
) -> Vec<Unchecked> {
    let (done, mut who) = text(own, of);
    lie(&mut who);
    let d = asked.deployment();
    let all = refusals(
        &done,
        &d.contracts[0],
        &d.policy.ops,
        &d.policy.codecs,
        &who,
    );
    let own =
        |x: &Unchecked| format!("{x:?}").starts_with("Node(") || matches!(x, Unchecked::Unit(_));
    all.into_iter().filter(own).collect()
}

/// The entry's node is refused in these words, or the walk's value.
fn refused(said: &[Unchecked], why: &str) {
    let all = format!("{said:?}");
    assert!(all.contains(why), "{why}: {all}");
}

fn unlike(why: &str, change: impl FnOnce(&mut Hand)) {
    let mut asked = contract();
    change(&mut asked);
    refused(&said(RIGHT, &asked, |_| {}), why);
}

#[test]
fn an_entry_of_the_rows_that_a_request_keeps_is_taken() {
    assert_eq!(said(RIGHT, &contract(), |_| {}), []);
}

/// Two chips, each with its own rows and its own pool: two nodes, each through ports of its own.
/// One that reads the other chip's pool, or goes on with the other chip's rows, is refused.
#[test]
fn each_chip_makes_the_entry_of_its_own_pool() {
    let own = on_two();
    assert_eq!(said_of(&own, RIGHT, &own, |_| {}), []);
    let second = ENTRY + own.contract.body.len() / 2;
    let port = |h: &Hand, half: usize| match h.contract.body[second].args[half] {
        OperandWire::Extended { init, .. } => init as usize,
        _ => panic!("old rows and then the step's own"),
    };
    let mut asked = own.clone();
    let of = port(&asked, 1);
    asked.contract.inputs[of] = old_in(&BY, (MANY, GATES), LINE);
    let all = said_of(&own, RIGHT, &asked, |_| {});
    refused(&all, "a port that reads another pool");
    let mut asked = own.clone();
    if let OperandWire::Extended { body, .. } = &mut asked.contract.body[second].args[0] {
        *body = 0;
    }
    refused(&said_of(&own, RIGHT, &asked, |_| {}), "another chip");
    // The same with the walk: the second chip's entry said to be the first's.
    let on_first = said_of(&own, RIGHT, &own, |who| who.nodes[second].chip = 0);
    assert!(!on_first.is_empty(), "a node on another chip");
}

#[test]
fn a_text_that_reads_or_stores_other_rows_is_refused() {
    let place = "a port whose numbers stand elsewhere in the pool";
    let exchanged = Text {
        firsts: (RIGHT.firsts.1, 0),
        ..RIGHT
    };
    refused(&said(exchanged, &contract(), |_| {}), place);
    // The numbers between the two, which are no run of the contract's.
    let beside = Text {
        firsts: (MANY as u64, RIGHT.firsts.1),
        ..RIGHT
    };
    refused(&said(beside, &contract(), |_| {}), place);
    let other = "the store has other rows than those of the node";
    for stores in [[1, 0], [0, 0], [1, 1]] {
        let of = Text { stores, ..RIGHT };
        refused(&said(of, &contract(), |_| {}), other);
    }
    let before = Text {
        behind: false,
        ..RIGHT
    };
    let unstored = "a read of a pool that no store of the step left";
    refused(&said(before, &contract(), |_| {}), unstored);
}

/// The text reads for the rows of one list, and the walk names another.
#[test]
fn a_value_read_by_another_list_is_refused() {
    let other = Text {
        which: OTHER_LIST,
        ..RIGHT
    };
    let said = said(other, &contract(), |who| who.some[0].which = WHICH);
    refused(&said, "rows that are read by another list than the value's");
}

#[test]
fn a_walk_that_says_another_read_is_refused() {
    let other = "a value whose note has other rows than the walk says";
    let lies: [fn(&mut ForSome); 3] = [
        |s| s.operands.swap(0, 1),
        |s| {
            if let SomeOperand::Read(r) = &mut s.operands[0] {
                r.read.places = 1;
            }
        },
        |s| s.words[0] = 1,
    ];
    for lie in lies {
        refused(
            &said(RIGHT, &contract(), |who| lie(&mut who.some[0])),
            other,
        );
    }
}

/// The port over a neighbour's page, a row late, over another pool or by a shorter window, and an
/// operand that goes on with another node or beyond the row.
#[test]
fn a_contract_that_reads_other_rows_is_refused() {
    let place = "a port whose numbers stand elsewhere in the pool";
    unlike(place, |h| {
        h.contract.inputs[2].view.cells[0].offset.words[0]
            .1
            .index
            .constant = 1;
    });
    unlike(place, |h| {
        h.contract.inputs[2].view.cells[0].offset.linear.constant += 4 * LINE as i64;
    });
    unlike("a port that reads another pool", |h| {
        let by = By { pool: OTHER, ..BY };
        h.contract.inputs[2] = old_in(&by, (MANY, 0), LINE);
    });
    let window = "rows that are not read through the window of the text's places";
    unlike(window, |h| {
        h.contract.inputs[2].view.bounds[1].constant -= 1
    });
    unlike("the store has other rows than those of the node", |h| {
        if let OperandWire::Extended { body, .. } = &mut h.contract.body[ENTRY].args[0] {
            *body = 1;
        }
    });
    unlike(
        "an operand that does not end at the row's own position",
        |h| {
            if let OperandWire::Extended { count, .. } = &mut h.contract.body[ENTRY].args[0] {
                count.linear.constant += 1;
            }
        },
    );
}

/// Without any one fact of the tables, of the window or of the host's words the entry is refused.
#[test]
fn an_entry_without_a_fact_is_refused() {
    let all = facts().len();
    let mut taken = vec![];
    for k in 0..all {
        let mut asked = contract();
        let gone = asked.event().int_pre.remove(k);
        asked.event().int_pre.retain(|f| *f != gone);
        if said(RIGHT, &asked, |_| {}).is_empty() {
            taken.push((k, gone));
        }
    }
    assert!(taken.is_empty(), "not asked for: {taken:?}");
}
