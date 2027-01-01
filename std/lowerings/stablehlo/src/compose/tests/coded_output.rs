//! The check of bytes that stand for a node's numbers, the codes and the scales of a rounding: of
//! each row of the step, as the program keeps it, and of the rows that a list names. What is given
//! is taken as it is, and with one word changed it is refused for that word.
use crate::emit::NormInput;
use super::by_hand::{Hand, PLAIN_CODES};
use super::kept_rows::{keep_entries, keep_in_codes, CODES, GROUP, REST};
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::checked::asked::Asked;
use crate::checked::coded::CodedNote;
use crate::checked::for_some::{ForSome, SomeOperand, SomeSeen};
use crate::checked::note::LoweringNote;
use crate::checked::origin::Steps;
use crate::checked::outputs::coded::{check_coded_entries, check_coded_rows};
use crate::checked::unit::{NodeSeen, SeenAs, ValueSeen, WhoHasWhat};
use crate::emit::coded_rows::coded;
use crate::emit::dense::proved;
use crate::emit::OperatorInput;
use crate::ir::Element::{Bf16, I32, U8};
use crate::ir::Val;
use crate::layout::MeshShape;
use crate::proofs::operators::ProvedOperator;
use coral_plan_schema::data::{DeploymentWire, OperandWire};
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

/// The groups of a row.
const POWERS: u64 = (CODES / GROUP) as u64;
const LONG: u64 = CODES as u64;

/// What is asked of one value: of which node, how many rows and numbers of each, by which codec.
#[derive(Clone, Copy)]
struct Question {
    node: u64,
    bytes: Val,
    rows: u64,
    long: u64,
    codec: u64,
}

/// A finished text with its contract and its walk.
struct Case {
    of: DeploymentWire,
    made: NotedModule,
    who: WhoHasWhat,
    /// The node of the codes; that of the scales is the next.
    codes: u64,
    /// The list, where the rows are those of one.
    which: Option<Val>,
}

impl Case {
    fn note(&self) -> CodedNote {
        let coded = |n: &LoweringNote| match n {
            LoweringNote::Coded(n) => Some(*n),
            _ => None,
        };
        self.made.notes().iter().find_map(coded).expect("a packing")
    }

    /// The codes, or the scales, as they are given.
    fn asks(&self, scales: bool, rows: u64) -> Question {
        let note = self.note();
        let codecs = &self.of.policy.codecs;
        let power = codecs.iter().position(|c| c.id == "coral/ue8m0");
        let (node, bytes, long, codec) = if scales {
            let power = power.expect("a format of powers") as u64;
            (self.codes + 1, note.scale_bytes, POWERS, power)
        } else {
            (self.codes, note.code_bytes, LONG, PLAIN_CODES)
        };
        Question {
            node,
            bytes,
            rows,
            long,
            codec,
        }
    }

    fn says(&self, q: Question) -> Result<(), &'static str> {
        let contract = &self.of.contracts[0];
        let event = &contract.events[0];
        let asked = Asked {
            contract,
            launch: &event.launches[0],
            facts: &event.int_pre,
            codecs: &self.of.policy.codecs,
            ops: &self.of.policy.ops,
        };
        let steps = Steps::of(self.made.module(), self.made.types().as_slice());
        let (of, at, sizes) = ((&self.made, &steps), (q.bytes, 0), (q.rows, q.long));
        match self.which {
            None => check_coded_rows(asked, of, &self.who, q.node, at, sizes, q.codec),
            Some(which) => {
                let node = (q.node, which);
                check_coded_entries(asked, of, &self.who, node, at, sizes, q.codec)
            }
        }
    }

    /// The codes and the scales are refused with these words, `rows` of them.
    fn both_refused(&self, rows: u64, words: [&str; 2]) {
        for (scales, word) in [false, true].into_iter().zip(words) {
            let said = self.says(self.asks(scales, rows));
            let said = said.expect_err("a change that matters");
            assert!(said.contains(word), "{said}");
        }
    }
}

/// The step that keeps each row in codes, as the emitter writes it.
fn kept() -> Case {
    written(&keep_in_codes(None), 1)
}

/// The emitter's text of a contract of which node `codes` is the codes.
fn written(h: &Hand, codes: u64) -> Case {
    let (of, calls) = (h.deployment(), crate::calls::plain());
    let mesh = MeshShape { chips: 1 };
    let (made, who) =
        crate::compose::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls).expect("a store");
    Case {
        of,
        made,
        who,
        codes,
        which: None,
    }
}

const ITEMS: u64 = 3;
const LISTED: u64 = 2;

/// The same rounding for the rows of a list, input 1, alone. The row that is cut is a node too, as
/// an entry is: the text makes it for these rows.
fn listed() -> Case {
    let wide = (CODES + REST) as u64;
    let mut h = Hand::new(ITEMS as i64, 0);
    let x = h.array(Bf16, &[ITEMS, wide]);
    h.array(I32, &[LISTED]);
    let row = h.row(x, Bf16, wide as i64);
    let all = [1, wide, 0, wide];
    let front = [1, wide, 0, LONG];
    let words = [LONG, GROUP as u64, 8, 22];
    let whole = h.node("coral/slice", &all, &[row], wide as i64);
    let own = h.node("coral/slice", &front, &[whole], CODES);
    h.node("coral/mx-codes", &words, std::slice::from_ref(&own), CODES);
    h.node("coral/mx-scales", &words, &[own], POWERS as i64);
    let takes = (0..2).map(|slot| ProgramTakesWire {
        slot,
        array: h.arrays.arrays[slot as usize].array.clone(),
        donated: false,
    });
    let mut m = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect()).expect("two arrays");
    let which = Val(1);
    let taken = m.take_rows(Val(0), which).expect("rows by a list");
    let mut one = |of, words: &[u64], x| {
        let made = proved(
            &mut m,
            NormInput::AsStored,
            of,
            words,
            LISTED,
            &[OperatorInput::Rows(x)],
        );
        made.expect("a node of the text")
    };
    let whole = one(ProvedOperator::Slice, &all, taken);
    let cut = one(ProvedOperator::Slice, &front, whole);
    let codes = one(ProvedOperator::MxCodes, &words, cut);
    let scales = one(ProvedOperator::MxScales, &words, cut);
    let bytes = coded(&mut m, codes, scales, whole).expect("the bytes");
    let mut gives = vec![];
    for (slot, long) in [(2, LONG), (3, POWERS)] {
        h.array(U8, &[LISTED, long]);
        gives.push(ProgramGivesWire {
            into: ProgramResultWire::Fresh(slot),
            array: h.arrays.arrays[slot as usize].array.clone(),
        });
    }
    let made = m.finished(vec![bytes.codes, bytes.scales], gives);
    let some = |of, words: &[u64], operand, value, note, long| ForSome {
        of,
        words: words.to_vec(),
        which,
        operands: vec![operand],
        value,
        note,
        items: ITEMS,
        long,
    };
    let same = SomeOperand::Same;
    let some = vec![
        some(
            ProvedOperator::Slice,
            &all,
            SomeOperand::Taken(Val(0)),
            whole,
            0,
            wide,
        ),
        some(ProvedOperator::Slice, &front, same(0), cut, 1, LONG),
        some(ProvedOperator::MxCodes, &words, same(1), codes, 2, LONG),
        some(ProvedOperator::MxScales, &words, same(1), scales, 3, POWERS),
    ];
    let nodes = some.iter().enumerate().map(|(by, s)| NodeSeen {
        chip: 0,
        at: ValueSeen {
            value: s.value,
            bits_of: None,
            of: SeenAs::ForSome(SomeSeen {
                by,
                items: ITEMS,
                long: s.long,
            }),
        },
        note: usize::MAX,
    });
    Case {
        of: h.deployment(),
        made: made.expect("of its type"),
        who: WhoHasWhat {
            nodes: nodes.collect(),
            some,
        },
        codes: 2,
        which: Some(which),
    }
}

#[test]
fn the_codes_and_scales_of_a_row_are_taken() {
    for (case, rows) in [(kept(), 5), (listed(), LISTED)] {
        for scales in [false, true] {
            assert_eq!(case.says(case.asks(scales, rows)), Ok(()));
        }
    }
}

/// Another question than what the bytes answer: the numbers themselves and not their bytes, the
/// other's node, format or length, and more rows than there are.
#[test]
fn bytes_of_something_else_are_refused() {
    for (case, rows) in [(kept(), 5), (listed(), LISTED)] {
        let (note, [codes, scales]) = (case.note(), [false, true].map(|s| case.asks(s, rows)));
        let refused = |q: Question, word: &str| {
            let said = case.says(q).expect_err("another question");
            assert!(said.contains(word), "{said}");
        };
        for bytes in [note.codes, note.scales, note.row] {
            refused(Question { bytes, ..codes }, "no packing of a row made");
        }
        let (node, other) = (codes.node, scales.node);
        refused(Question { node, ..scales }, "a node that gives none");
        refused(
            Question {
                node: other,
                ..codes
            },
            "another",
        );
        refused(
            Question { node: 9, ..codes },
            "a node that the contract has not",
        );
        let codec = scales.codec;
        refused(
            Question { codec, ..codes },
            "in another format than the output's",
        );
        let codec = codes.codec;
        refused(
            Question { codec, ..scales },
            "in another format than the output's",
        );
        refused(
            Question { codec: 99, ..codes },
            "a format that the plan has not",
        );
        for q in [codes, scales] {
            let (more, less) = (rows + 1, q.long - 1);
            refused(Question { rows: more, ..q }, "bytes of other rows");
            refused(Question { long: less, ..q }, "bytes of other rows");
        }
    }
}

/// **The row that the packing looked at has to be the one that is rounded**, for only of a row
/// whose numbers are all known are its bytes the numbers': here the contract rounds another.
#[test]
fn a_packing_of_another_row_is_refused() {
    let mut case = kept();
    case.of.contracts[0].inputs[0].view.cells[0]
        .offset
        .linear
        .constant += 2;
    case.both_refused(5, ["another value than that of the node"; 2]);
    // The list's row is that of the first node, and the walk has another value for it.
    let mut case = listed();
    case.who.some[0].value = case.who.some[1].value;
    case.both_refused(LISTED, ["another length"; 2]);
    let mut case = listed();
    let port = OperandWire::Input(0);
    for node in [1, 2, 3] {
        case.of.contracts[0].body[node].args[0] = port.clone();
    }
    case.both_refused(LISTED, ["rows that are no node's"; 2]);
}

/// Every scale is one that a byte names only by the operator's words: 8 bits a code, and a least
/// power that is not below the byte's. The codes ask nothing of them.
#[test]
fn scales_that_a_byte_may_not_name_are_refused() {
    for (mut case, rows) in [(kept(), 5), (listed(), LISTED)] {
        let op = case.of.contracts[0].body[case.codes as usize + 1].op as usize;
        for (word, other) in [(1, 0), (2, 7), (3, 58)] {
            let own = case.of.policy.ops[op].attributes[word];
            case.of.policy.ops[op].attributes[word] = other;
            let said = case.says(case.asks(true, rows));
            assert_eq!(said, Err("scales that a byte may have no name for"));
            assert_eq!(case.says(case.asks(false, rows)), Ok(()));
            case.of.policy.ops[op].attributes[word] = own;
        }
    }
}

/// The rows of one list are not those of another, nor those of a node that is made for every item.
#[test]
fn entries_of_another_list_are_refused() {
    let mut case = listed();
    case.which = Some(Val(0));
    case.both_refused(LISTED, ["a list of fewer rows"; 2]);
    let mut case = listed();
    for s in &mut case.who.some {
        s.which = Val(0);
    }
    case.both_refused(LISTED, ["another list than the store"; 2]);
    let mut case = listed();
    case.who.nodes[2].at.of = SeenAs::Itself;
    case.who.nodes[3].at.of = SeenAs::Itself;
    case.both_refused(LISTED, ["makes for every row"; 2]);
}

/// Codes that are stored without their scales have a note of their own. Nothing is asked of the row
/// there, for a number that is none has the byte of none; but the value has to be the node's.
#[test]
fn codes_without_scales_are_taken_for_themselves() {
    let mut case = written(&keep_entries(), 0);
    let alone = |n: &LoweringNote| match n {
        LoweringNote::Codes(n) => Some(*n),
        _ => None,
    };
    let note = case.made.notes().iter().find_map(alone);
    let note = note.expect("codes that stand alone");
    let own = Question {
        node: 0,
        bytes: note.code_bytes,
        rows: 5,
        long: LONG,
        codec: PLAIN_CODES,
    };
    assert_eq!(case.says(own), Ok(()));
    let refused = |q: Question, word: &str| {
        let said = case.says(q).expect_err("another question");
        assert!(said.contains(word), "{said}");
    };
    refused(
        Question {
            bytes: note.codes,
            ..own
        },
        "no packing of a row made",
    );
    refused(
        Question { node: 1, ..own },
        "another value than that of the node",
    );
    refused(
        Question { codec: 0, ..own },
        "in another format than the output's",
    );
    refused(Question { rows: 6, ..own }, "bytes of other rows");
    refused(Question { long: 4, ..own }, "bytes of other rows");
    // The row that is rounded may be any: it is the node's numbers that the bytes are held to.
    case.of.contracts[0].inputs[0].view.cells[0]
        .offset
        .linear
        .constant += 2;
    assert_eq!(case.says(own), Ok(()));
}
