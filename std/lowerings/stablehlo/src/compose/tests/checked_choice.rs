//! A token's choice from the logits that the chips have in parts, held against its contract: the
//! join of the parts is a node that no operation makes. A right one is taken, and each planted
//! fault is refused by its name.
use super::by_hand::{plain, Hand};
use super::ranks::{asked, asked_least, head, settings_bounds, ONE};
use crate::cases::shown;
use crate::checked::unit::{SeenAs, Unchecked, WhoHasWhat};
use crate::ir::Element::Bf16;
use coral_plan_schema::data::{ArgWire, OperandWire, OutputWire};

const CHIPS: usize = 4;
/// Numbers of a chip's part of the logits.
const OWN: i64 = 2;

/// The last unit of a step, whose chips share the rows of the choice; with `cold` the launch asks
/// that nobody draws.
fn step(cold: bool) -> Hand {
    let mut h = head(CHIPS, 8, false, true);
    if cold {
        h.event().int_pre.push(asked(0, 0));
    }
    h
}

/// Its last two nodes: the join of the parts, and the choice.
fn last_two(h: &Hand) -> (usize, usize) {
    let n = h.contract.body.len();
    (n - 2, n - 1)
}

/// What the check says of the step's text, where the contract or the walk's word is another.
fn said(
    cold: bool,
    change: impl FnOnce(&mut Hand),
    lie: impl FnOnce(&mut WhoHasWhat),
) -> Vec<Unchecked> {
    let h = step(cold);
    let mut of = h.clone();
    change(&mut of);
    h.checked_as_told(&of, CHIPS as u64, lie)
}

/// It names this node and says this.
fn refused(all: &[Unchecked], node: usize, why: &str) {
    let said = format!("{all:?}");
    let want = format!("Node({node}, \"{why}");
    assert!(said.contains(&want), "{want}: {said}");
}

#[test]
fn a_choice_from_the_parts_of_all_chips_is_taken() {
    for cold in [false, true] {
        assert_eq!(said(cold, |_| {}, |_| {}), vec![], "{cold}");
    }
}

/// The parts exchanged in the contract, a part that is one chip's alone, and other words.
#[test]
fn parts_in_another_order_are_refused() {
    let (join, _) = last_two(&step(true));
    let order = "a join that does not take every chip's part once";
    let swapped = said(true, |h| h.contract.body[join].args.swap(1, 2), |_| {});
    refused(&swapped, join, order);
    let twice =
        |h: &mut Hand| h.contract.body[join].args[1] = h.contract.body[join].args[0].clone();
    refused(&said(true, twice, |_| {}), join, order);
    let op = step(true).contract.body[join].op as usize;
    let longer = said(true, |h| h.ops[op].attributes[2] += 1, |_| {});
    refused(&longer, join, "parts of another length");
    let other = said(true, |h| h.ops[op].id = "coral/add".into(), |_| {});
    refused(&other, join, "all chips' parts, of a node that is no list");
}

/// No value of the module is the joined logits, so an output that stores them finds none.
#[test]
fn an_output_of_the_joined_logits_is_refused() {
    let (join, _) = last_two(&step(true));
    let mut place = 0;
    let all = said(
        true,
        |h| {
            let to = h.array(Bf16, &[8, CHIPS as u64 * OWN as u64]);
            place = h.contract.outputs.len();
            h.store(to, Bf16, CHIPS as i64 * OWN, OperandWire::Body(join as u64));
        },
        |_| {},
    );
    assert!(
        format!("{all:?}").contains(&format!("Output({place},")),
        "{all:?}"
    );
    // And one that has its place from the first chip's tokens: the value there is another.
    let stored = |h: &mut Hand| {
        let last: &mut OutputWire = &mut h.contract.outputs[CHIPS];
        last.source = OperandWire::Body(join as u64);
    };
    let all = said(true, stored, |_| {});
    assert!(
        format!("{all:?}").contains("another value than that of the node which the output names"),
        "{all:?}"
    );
}

/// Another node that reads them finds none either, also where the walk says that its own value is
/// the part.
#[test]
fn a_second_reader_of_the_joined_logits_is_refused() {
    let (join, choice) = last_two(&step(true));
    // The reader is the first chip's part of the whole row, which is what that chip has.
    let reads = |h: &mut Hand| {
        let words = [1, CHIPS as u64 * OWN as u64, 0, OWN as u64];
        let one = h.node(
            "coral/slice",
            &words,
            &[OperandWire::Body(join as u64)],
            OWN,
        );
        assert_eq!(one, OperandWire::Body(choice as u64 + 1));
    };
    let all = said(true, reads, |who| {
        let mut part = who.nodes[0];
        part.at = who.nodes[join].at;
        part.at.of = SeenAs::Itself;
        who.nodes.push(part);
    });
    assert!(
        format!("{all:?}").contains(&format!("Node({},", choice + 1)),
        "{all:?}"
    );
    // The choice itself, said to take the part of one chip for the logits.
    let all = said(true, |_| {}, |who| who.nodes[join].at.of = SeenAs::Itself);
    refused(&all, choice, "a choice among the parts of the logits");
}

/// The walk says that another value is what the chips have in parts.
#[test]
fn a_walk_that_names_another_part_is_refused() {
    let (join, choice) = last_two(&step(true));
    let all = said(
        true,
        |_| {},
        |who| {
            who.nodes[join].at.value = who.nodes[choice].at.value;
        },
    );
    refused(&all, join, "parts of another length");
    refused(&all, choice, "a choice among other logits");
}

/// The text has the largest logit alone, and the contract that it is held against does not say
/// that nobody draws: nothing of the kind, of another setting, or of a warm temperature too.
#[test]
fn a_greedy_text_without_the_contracts_word_is_refused() {
    let (_, choice) = last_two(&step(true));
    let no_word = "the largest logit alone, and no word that nobody draws";
    for (column, most) in [(None, 0), (Some(1), 0), (Some(0), 1)] {
        let without = |h: &mut Hand| {
            h.event().int_pre.pop();
            if let Some(column) = column {
                h.event().int_pre.push(asked(column, most));
            }
        };
        refused(&said(true, without, |_| {}), choice, no_word);
    }
    // The whole sampler reads the settings, and needs no such word.
    assert_eq!(said(false, |_| {}, |_| {}), vec![]);
}

/// The text draws, and the contract that it is held against does not ask of the settings that they
/// leave a token: top-p above 0 and at most 1, and min-p at most 1. Each of the three alone is
/// missed by its name, also where the contract asks it one number too far or of another setting. A
/// step in which nobody draws needs none of them.
#[test]
fn a_drawing_text_without_the_contracts_bounds_is_refused() {
    let (_, choice) = last_two(&step(false));
    let why = [
        "a token is drawn, and the contract does not say that top-p is above 0",
        "a token is drawn, and the contract does not say that top-p is at most 1",
        "a token is drawn, and the contract does not say that min-p is at most 1",
    ];
    let wrong = [
        [asked_least(2, 0), asked_least(3, 1)],
        [asked(2, ONE + 1), asked(1, ONE)],
        [asked(3, ONE + 1), asked(4, ONE)],
    ];
    assert_eq!(step(false).event().int_pre, settings_bounds());
    for (n, (why, others)) in why.iter().zip(wrong).enumerate() {
        let without = |h: &mut Hand| drop(h.event().int_pre.remove(n));
        refused(&said(false, without, |_| {}), choice, why);
        assert_eq!(said(true, without, |_| {}), vec![], "{why}: nobody draws");
        for other in others {
            let instead = |h: &mut Hand| h.event().int_pre[n] = other;
            refused(&said(false, instead, |_| {}), choice, why);
        }
    }
    // A closer bound says what is asked, and more.
    let closer = |h: &mut Hand| h.event().int_pre[0] = asked_least(2, 2);
    assert_eq!(said(false, closer, |_| {}), vec![]);
}

/// The sampler reads the settings and the position of other rows, and settings that are no port.
#[test]
fn a_choice_by_other_settings_is_refused() {
    let (join, choice) = last_two(&step(false));
    let port = |h: &Hand, a: usize| match h.contract.body[choice].args[a] {
        OperandWire::Input(p) => p as usize,
        _ => panic!("a port"),
    };
    for a in [1, 2] {
        let next = |h: &mut Hand| {
            let p = port(h, a);
            let by = if a == 1 { 7 * 4 } else { 8 };
            h.contract.inputs[p].view.cells[0].offset.linear.constant += by;
            if a == 1 {
                // The contract asks of those rows what it asked of the others.
                h.event().int_pre = vec![asked_least(9, 1), asked(9, ONE), asked(10, ONE)];
            }
        };
        refused(&said(false, next, |_| {}), choice, "other numbers");
    }
    let of_node = |h: &mut Hand| h.contract.body[choice].args[1] = OperandWire::Body(join as u64);
    refused(
        &said(false, of_node, |_| {}),
        choice,
        "the settings or the position of a choice, and no port has them",
    );
    let longer = |h: &mut Hand| h.contract.body[choice].len = plain(2, &[]);
    refused(
        &said(false, longer, |_| {}),
        choice,
        "a value of another length",
    );
}

/// The contract reads a chip's tokens one row further on: a drawn token is held to its place as
/// every other value is.
#[test]
fn a_token_at_another_row_is_refused() {
    let stored = |h: &mut Hand| {
        let last = h.contract.outputs.last_mut().expect("the tokens");
        last.view.cells[0].offset.linear.constant += 8;
    };
    let all = said(false, stored, |_| {});
    assert!(format!("{all:?}").contains("Output("), "{all:?}");
}

/// The greedy step whose settings begin so many words into their buffer, behind another table.
fn settings_behind(words: i64) -> Hand {
    let mut h = head(CHIPS, 8, false, true);
    let by = 4 * words;
    h.arrays.arrays[1].offset = by as u64;
    if words > 0 {
        let mut before = h.arrays.arrays[1].clone();
        before.offset = 0;
        before.array.shape = vec![words as u64];
        h.arrays.arrays.push(before);
    }
    for arg in &mut h.launch().args {
        if let ArgWire::Ptr { buffer, offset } = arg {
            if buffer.0 == 1 {
                offset.linear.constant = by;
            }
        }
    }
    let p = settings_port(&h);
    h.contract.inputs[p].view.cells[0].offset.linear.constant = by;
    // The word of each row that has its temperature, as the buffer counts them.
    h.event().int_pre.push(asked(words, 0));
    h
}

/// The port of the settings.
fn settings_port(h: &Hand) -> usize {
    let (_, choice) = last_two(h);
    match h.contract.body[choice].args[1] {
        OperandWire::Input(p) => p as usize,
        _ => panic!("a port"),
    }
}

/// Settings behind other words of one buffer, which are no whole rows of settings: the contract
/// counts the buffer's words, and the check finds each row where the port begins. The steps of 64
/// rows and more have them so.
#[test]
fn settings_that_lie_behind_other_words_are_read_where_they_begin() {
    for words in [0, 7, 8, 100] {
        let h = settings_behind(words);
        let text = shown(&h.on(CHIPS as u64).expect("one text"));
        assert!(
            !text.contains("stablehlo.exponential"),
            "{words}: no sampler"
        );
        assert_eq!(h.checked(&h, CHIPS as u64), vec![], "{words}");
    }
    let h = settings_behind(8);
    let (p, (_, choice)) = (settings_port(&h), last_two(&h));
    let refused_with = |why: &str, change: &dyn Fn(&mut Hand)| {
        let mut of = h.clone();
        change(&mut of);
        refused(&h.checked(&of, CHIPS as u64), choice, why);
    };
    // A port that begins inside a row: its first word is not the one that the fact speaks of.
    refused_with(
        "the largest logit alone, and no word that nobody draws",
        &|h| {
            h.contract.inputs[p].view.cells[0].offset.linear.constant += 4;
        },
    );
    // Rows of seven words, six words apart.
    refused_with("a row that goes on in the next one", &|h| {
        let terms = &mut h.contract.inputs[p].view.cells[0].offset.linear.terms;
        for (step, _) in terms.iter_mut().filter(|(step, _)| *step == 28) {
            *step = 24;
        }
    });
}
