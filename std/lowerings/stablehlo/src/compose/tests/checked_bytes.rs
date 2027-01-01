//! What the check of a finished module says of its bytes: of what the event does not name, of the
//! pool, and of copies. Each wrong case is refused by the name of its own fault.
use super::super::view::linear;
use super::by_hand::{Hand, LIVE};
use super::stores::{keep, Order};
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::cases::{builder, finished, given};
use crate::checked::unit::text::{check_pinned, check_text, TextRefusal};
use crate::checked::unit::{refusals, Unchecked, WhoHasWhat};
use crate::ir::Element::{Bf16, F32, F8E4M3Fn, I32, U16, U32};
use crate::ir::{BinaryOperation, Instruction, Operation, Order as Compared, Val};
use crate::layout::MeshShape;
use crate::meaning::readings::{byte_bounds, is_power_format, is_weight_format, word_bounds};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

/// What the check has against the bytes and the copies of `h`'s module, held against the contract
/// of `h` with one thing changed.
fn against(h: &Hand, change: impl FnOnce(&mut Hand)) -> String {
    let mut asked = h.clone();
    change(&mut asked);
    let all = h.checked(&asked, 1);
    let own = |x: &&Unchecked| match x {
        Unchecked::Rest(..) => true,
        Unchecked::Output(o, _) => {
            matches!(asked.contract.outputs[*o].source, OperandWire::Input(_))
                && asked.contract.outputs[*o].live.is_empty()
        }
        Unchecked::Unit(_) | Unchecked::Node(..) | Unchecked::Fact(..) => false,
    };
    format!("{:?}", all.iter().filter(own).collect::<Vec<_>>())
}

/// It is refused for this.
fn refused(h: &Hand, why: &str, change: impl FnOnce(&mut Hand)) {
    let said = against(h, change);
    assert!(said.contains(why), "{why}: {said}");
}

// ---------------------------------------------------------------- What no view names
/// Columns 1 to 3 of rows 1 to 3 of an array of five rows are new; all else comes back.
fn in_part() -> Hand {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, 3]), h.array(U16, &[5, 5]));
    let value = h.row(x, Bf16, 3);
    h.store_columns(y, Bf16, (5, 5 + 1, 3), value);
    h
}

#[test]
fn what_the_event_does_not_name_comes_back() {
    let h = in_part();
    assert_eq!(against(&h, |_| {}), "[]");
    let other = "neither named by the event nor what was there";
    // The launch says that it writes a row less, a column less, or as many rows as are live.
    refused(&h, other, |h| {
        h.event().writes[0].bounds[0] = linear(2, &[])
    });
    refused(&h, other, |h| {
        h.event().writes[0].bounds[2] = linear(2, &[])
    });
    refused(&h, other, |h| {
        h.event().writes[0].bounds[0] = linear(0, &[(1, LIVE)])
    });
    refused(&h, "a result that no write view names", |h| {
        h.event().writes.clear()
    });
}

/// A write view without write units stores nothing by the core's words, whatever its cells are.
#[test]
fn a_write_view_that_writes_nothing_names_nothing() {
    refused(
        &in_part(),
        "neither named by the event nor what was there",
        |h| h.event().writes[0].write_units.clear(),
    );
}

// ---------------------------------------------------------------- The pool
#[test]
fn a_pool_keeps_what_no_live_slot_names() {
    // The store of a step, whose contract asks all three facts of the slots.
    let h = keep(Order::Runs);
    assert_eq!(against(&h, |_| {}), "[]");
    // Each of the three facts left out, and the last with other pages than the pool has.
    for n in 0..3 {
        refused(&h, "does not ask of the slots what a store needs", |h| {
            h.event().int_pre.remove(n);
        });
    }
    refused(&h, "does not ask of the slots what a store needs", |h| {
        if let AssertWire::AllHold { conclusion, .. } = &mut h.event().int_pre[2] {
            conclusion.linear.terms[0].0 = 5;
        }
    });
    // More pages may be live than the pool has.
    refused(&h, "more rows or pages than the store has", |h| {
        h.params[2] = (1, 5)
    });
    let unsaid = "the launch does not say that it writes the keys and values";
    // The values' store is not said, or is said to be a place further on, or to write nothing.
    refused(&h, unsaid, |h| {
        h.event().writes.pop();
    });
    refused(&h, unsaid, |h| {
        h.event().writes[1].cells[0].offset.linear.constant += 2
    });
    refused(&h, unsaid, |h| h.event().writes[1].write_units.clear());
    // The slots of another table.
    refused(&h, "what a store needs", |h| {
        if let AssertWire::Distinct { value, .. } = &mut h.event().int_pre[1] {
            value.words[0].1.buffer = BufferIxWire(0);
        }
    });
}

// ---------------------------------------------------------------- Copies
/// A row an item, and the row that a word names, copied as bits.
fn copies() -> Hand {
    let mut h = Hand::new(3, 0);
    let (x, table, words) = (
        h.array(U16, &[3, 4]),
        h.array(U16, &[5, 4]),
        h.array(I32, &[3]),
    );
    let (y, z) = (h.array(U16, &[3, 4]), h.array(U16, &[3, 4]));
    let own = h.row(x, Bf16, 4);
    let named = h.picked(table, Bf16, 4, words, 5);
    h.store(y, Bf16, 4, own);
    h.store(z, Bf16, 4, named);
    h
}

#[test]
fn copies_land() {
    let h = copies();
    assert_eq!(against(&h, |_| {}), "[]");
    refused(&h, "Output(0", |h| {
        h.contract.outputs[0].source = OperandWire::Input(1)
    });
    refused(&h, "a copy into another format", |h| {
        h.contract.outputs[0].view.codec = 1
    });
    refused(&h, "Output(1", |h| {
        h.contract.inputs[1].view.cells[0].offset.linear.constant += 2
    });
}

/// A copy that went through floats: a chip gives a denormal back as 0. The emitter does not write
/// one, so the module is made here.
#[test]
fn a_copy_that_goes_through_floats_is_refused() {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, 4]), h.array(U16, &[3, 4]));
    let own = h.row(x, Bf16, 4);
    h.store(y, Bf16, 4, own);
    let array = |at: usize| h.arrays.arrays[at].array.clone();
    let made = |through: bool| {
        let takes = vec![ProgramTakesWire {
            slot: 0,
            array: array(0),
            donated: false,
        }];
        let mut m = ModuleBuilder::new(MeshShape { chips: 1 }, takes).expect("one array");
        let mut v = Val(0);
        if through {
            let floats = m.bits_as(v, Bf16).expect("of one size");
            v = m.bits_as(floats, U16).expect("of one size");
        }
        let gives = ProgramGivesWire {
            into: ProgramResultWire::Fresh(1),
            array: array(1),
        };
        let done = m.finished(vec![v], vec![gives]).expect("of its type");
        let of = h.deployment();
        let who = WhoHasWhat {
            nodes: vec![],
            some: vec![],
        };
        let all = refusals(
            &done,
            &of.contracts[0],
            &of.policy.ops,
            &of.policy.codecs,
            &who,
        );
        format!("{all:?}")
    };
    assert_eq!(made(false), "[]");
    let said = made(true);
    assert!(
        said.contains("Output(0, \"bits that are read as something else"),
        "{said}"
    );
}

// ---------------------------------------------------------------- A pinned text
/// A unit's own text is taken; one with a constant changed is another text, told by its first byte;
/// and a text that is right for the emitter is refused where the contract asks for something else.
#[test]
fn a_pinned_text_is_the_units_own() {
    let h = copies();
    let mesh = MeshShape { chips: 1 };
    let calls = crate::calls::plain();
    let of = h.deployment();
    let asked = |text: &[u8]| check_pinned(&of, (0, 0), &h.arrays, mesh, &calls, text);
    let text = h.module().expect("copies").text();
    assert_eq!(asked(&text), []);
    let from = text.len() / 2;
    let digit = text[from..].iter().position(u8::is_ascii_digit);
    let at = from + digit.expect("a number in the text");
    let mut other = text.clone();
    other[at] = if other[at] == b'1' { b'2' } else { b'1' };
    assert_eq!(asked(&other), [TextRefusal::OtherText(at)]);
    assert_eq!(asked(&text[..at]), [TextRefusal::OtherText(at)]);
    // A second row of one format: no reading of bytes would be the table's.
    let mut twice = of.clone();
    let again = twice.policy.codecs[0].clone();
    twice.policy.codecs.push(again);
    let said = check_pinned(&twice, (0, 0), &h.arrays, mesh, &calls, &text);
    assert!(matches!(said[..], [TextRefusal::Emitted(_)]), "{said:?}");
    let (made, who) = crate::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls).expect("copies");
    let (ops, codecs) = (&twice.policy.ops, &twice.policy.codecs);
    let said = check_text(&text, made, &who, &of.contracts[0], ops, codecs);
    assert_eq!(said, [TextRefusal::TwoRows]);
    // The launch does not say that it writes the second copy, so the module is not shown.
    let mut less = of.clone();
    less.contracts[0].events[0].writes[1].write_units.clear();
    let said = check_pinned(&less, (0, 0), &h.arrays, mesh, &calls, &text);
    assert!(
        matches!(&said[..], [TextRefusal::Checked(all)] if matches!(all[..], [Unchecked::Rest(1, _)])),
        "{said:?}"
    );
}

// ---------------------------------------------------------------- Other lines of an abbreviation
/// A draw from this stream, the key of each logit, and the front of a row by these keys: two rows
/// of four tokens.
fn draws(stream: [Val; 3]) -> NotedModule {
    let word = || given(U32, &[2], []);
    let (position, logits) = (given(I32, &[2, 1], []), given(F32, &[2, 4], []));
    let (each, limit) = (given(I32, &[2, 4], []), given(I32, &[2], []));
    let inputs = [word(), word(), word(), position, logits, each, limit];
    let mut b = builder(1, &inputs);
    let made = (|| {
        let luck = b.luck(stream, Val(3), 4)?;
        let own = b.bits_as(Val(4), U32)?;
        let key = b.rank_key(Val(4), own, false)?;
        let among = b.compare(Compared::Eq, Val(5), Val(5))?;
        let kept = b.front(key, 32, among, Val(5), Val(6))?;
        Ok::<_, crate::why::EmitError>(vec![luck, b.convert(kept, I32)?])
    })();
    finished(b, made.expect("fits"))
}

/// A text that draws needs a row for f32 in the table of codecs: without one nobody could show that
/// an f32 is read as its format is. One that draws nothing needs none.
#[test]
fn a_text_that_draws_without_a_row_for_f32_is_refused() {
    let (h, mesh, calls) = (copies(), MeshShape { chips: 1 }, crate::calls::plain());
    let of = h.deployment();
    let emitted = || crate::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls).expect("copies");
    let mut without = of.policy.codecs.clone();
    without.retain(|row| row.id != "coral/f32");
    let mut with = without.clone();
    with.push(RegisteredSpecWire {
        id: "coral/f32".into(),
        attributes: vec![],
    });
    let said = |made: NotedModule, codecs| {
        let (_, who) = emitted();
        let all = check_text(b"", made, &who, &of.contracts[0], &of.policy.ops, codecs);
        all.contains(&TextRefusal::NoFloats)
    };
    let drawing = || draws([Val(0), Val(1), Val(2)]);
    assert!(said(drawing(), &without));
    assert!(!said(drawing(), &with));
    assert!(!said(emitted().0, &without));
}

/// A text that takes a weight in codes needs a row for the codes and one for f32, the scales:
/// without them nothing says how the two are read. A row of the pair alone is no help, and one that
/// takes no codes needs neither.
#[test]
fn a_text_that_takes_codes_without_their_rows_is_refused() {
    let (h, mesh, calls) = (copies(), MeshShape { chips: 1 }, crate::calls::plain());
    let of = h.deployment();
    let emitted = || crate::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls).expect("copies");
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    let (code, scale) = (row("coral/fp8-e4m3", &[]), row("coral/f32", &[]));
    let both = row("coral/fp8-e4m3-blk", &[0]);
    let said = |made: NotedModule, codecs: Vec<_>| {
        let (_, who) = emitted();
        let all = check_text(b"", made, &who, &of.contracts[0], &of.policy.ops, &codecs);
        all.contains(&TextRefusal::NoCodes)
    };
    let taking = || {
        let mut b = builder(1, &[given(F8E4M3Fn, &[2, 4], [])]);
        let made = b.convert(Val(0), F32).expect("fits");
        finished(b, vec![made])
    };
    assert!(said(taking(), vec![]));
    assert!(said(taking(), vec![code.clone(), both.clone()]));
    assert!(said(taking(), vec![scale.clone(), both.clone()]));
    assert!(!said(taking(), vec![code, scale, both]));
    assert!(!said(emitted().0, vec![]));
}

/// The rows of a weight's numbers are those whose scale is an f32, by the format's one word.
#[test]
fn a_pair_with_another_scale_is_no_weight_row() {
    let is = |id: &str, words: &[u64]| {
        is_weight_format(&RegisteredSpecWire {
            id: id.into(),
            attributes: words.to_vec(),
        })
    };
    assert!(is("coral/fp8-e4m3-blk", &[0]));
    for words in [&[1][..], &[2], &[], &[0, 0]] {
        assert!(!is("coral/fp8-e4m3-blk", words), "{words:?}");
    }
    assert!(!is("coral/fp8-e4m3", &[0]));
}

/// A row with bounds says two, the least first; with one word, with three, or the wrong way round
/// it says none, and one of another width is another format's.
#[test]
fn a_row_with_bounds_says_two_of_them() {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    let (bytes, words) = ("coral/u8-within", "coral/i64-within");
    assert_eq!(byte_bounds(&row(bytes, &[118, 129])), Some((118, 129)));
    assert_eq!(byte_bounds(&row(bytes, &[7, 7])), Some((7, 7)));
    assert_eq!(word_bounds(&row(words, &[0, 255])), Some((0, 255)));
    for said in [&[][..], &[118], &[129, 118], &[0, 1, 2]] {
        assert_eq!(byte_bounds(&row(bytes, said)), None, "{said:?}");
        assert_eq!(word_bounds(&row(words, said)), None, "{said:?}");
    }
    assert_eq!(byte_bounds(&row(words, &[0, 255])), None);
    assert_eq!(word_bounds(&row(bytes, &[0, 255])), None);
    assert!(is_power_format(&row("coral/ue8m0", &[])) && !is_power_format(&row(bytes, &[0, 7])));
}

/// **A line that gives elements of another type than it names is refused**, though its text can be
/// written, and is the module's own to the byte. So is a result that is a chip's own number.
#[test]
fn a_line_of_another_type_than_it_names_is_refused() {
    let (h, mesh, calls) = (copies(), MeshShape { chips: 1 }, crate::calls::plain());
    let of = h.deployment();
    let (ops, codecs) = (&of.policy.ops, &of.policy.codecs);
    let said = |made: NotedModule| {
        let (_, who) = crate::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls).expect("copies");
        let own = made
            .module()
            .clone()
            .checked_text()
            .expect("it can be written");
        // The contract is another unit's, so the check has more to say of the module than this.
        let all = check_text(&own, made, &who, &of.contracts[0], ops, codecs);
        assert!(!all
            .iter()
            .any(|x| matches!(x, TextRefusal::OtherText(_) | TextRefusal::Emitted(_))));
        all.contains(&TextRefusal::NoRun)
    };
    let sums = || {
        let mut b = builder(1, &[given(I32, &[4], [])]);
        let sum = b
            .binary(BinaryOperation::Add, Val(0), Val(0))
            .expect("of one type");
        finished(b, vec![sum])
    };
    assert!(!said(sums()));
    assert!(said(sums().with_step(0, |s| s.results[0].element = U32)));
    // Lines that stand for one step of the module are asked too.
    let drawing = || draws([Val(0), Val(1), Val(2)]);
    assert!(!said(drawing()));
    // The front's result is of truth values, and its last line would name integers.
    let front = |s: &Instruction| matches!(s.op, Operation::Front { .. });
    let at = drawing()
        .module()
        .steps
        .iter()
        .position(front)
        .expect("a front");
    let other = drawing().with_step(at, |s| s.results[0].element = I32);
    assert!(
        other.module().clone().checked_text().is_err(),
        "the row of a front asks for its type"
    );
    let numbers = || {
        let mut b = builder(1, &[given(I32, &[4], [])]);
        let sum = b
            .binary(BinaryOperation::Add, Val(0), Val(0))
            .expect("of one type");
        finished(b, vec![sum]).with_step(0, |s| (s.op, s.operands) = (Operation::ChipIndex, vec![]))
    };
    assert!(said(numbers()));
}

/// Where the check finds the first byte that is not the module's, if it finds one.
fn other_byte(text: &str) -> Option<usize> {
    // The contract is another unit's: of the module the check has something to say each time, and
    // of the bytes only where they differ.
    let (h, mesh, calls) = (copies(), MeshShape { chips: 1 }, crate::calls::plain());
    let of = h.deployment();
    let (_, who) = crate::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls).expect("copies");
    let (ops, codecs) = (&of.policy.ops, &of.policy.codecs);
    let made = draws([Val(0), Val(1), Val(2)]);
    let said = check_text(text.as_bytes(), made, &who, &of.contracts[0], ops, codecs);
    said.iter().find_map(|x| match x {
        TextRefusal::OtherText(at) => Some(*at),
        _ => None,
    })
}

/// The text is refused by its bytes, from the first one on that is not `right`'s.
fn is_another(right: &str, text: &str) {
    let same = right.bytes().zip(text.bytes()).position(|(a, b)| a != b);
    assert!(same.is_some(), "the fault is in the text");
    assert_eq!(other_byte(text), same);
}

/// The lines, with one put in the place of line `n`.
fn with_line(lines: &[&str], n: usize, line: &str) -> String {
    let all = lines.iter().enumerate();
    all.map(|(k, l)| format!("{}\n", if k == n { line } else { l }))
        .collect()
}

/// The first line from `from` on in which `what` stands.
fn line_with(lines: &[&str], from: usize, what: &str) -> usize {
    let at = lines[from..].iter().position(|l| l.contains(what));
    from + at.unwrap_or_else(|| panic!("no {what}"))
}

/// The table of abbreviations says of a draw, a key and a front what their lines compute, and not
/// which lines they are. That a text has the lines of the very module is held by its bytes, also
/// where the others would compute the same: of the last three faults two change no number at all.
#[test]
fn other_lines_of_a_draw_a_key_and_a_front_are_refused() {
    let made = |stream| String::from_utf8(draws(stream).into_module().text()).expect("UTF-8");
    let right = made([Val(0), Val(1), Val(2)]);
    assert_eq!(other_byte(&right), None);

    // The lines of another draw: the halves of the stream's number are exchanged. The row of the
    // table does not see it, for it leaves open which words are drawn; the bytes do.
    is_another(&right, &made([Val(1), Val(0), Val(2)]));

    let lines: Vec<&str> = right.lines().collect();
    let bits = line_with(&lines, 0, "bitcast_convert");
    let key = line_with(&lines, bits, "stablehlo.select");
    let name = |line: &str| line.trim().split(' ').next().expect("a name").to_string();
    let front = &lines[key + 1..];

    // A key without its last line, the choice between its two halves: the upper half is read.
    let (choice, up) = (name(lines[key]), {
        let read = lines[key].split(['(', ')']).nth(1).expect("operands");
        read.rsplit(", ").next().expect("the last").to_string()
    });
    let rest = front.join("\n").replace(&choice, &up);
    is_another(&right, &format!("{}\n{rest}\n", lines[..key].join("\n")));

    // Two operands of the front exchanged, its keys and its measures.
    let turned = front
        .join("\n")
        .replace(&choice, "%x")
        .replace("%arg5", &choice);
    let turned = turned.replace("%x", "%arg5");
    is_another(&right, &format!("{}\n{turned}\n", lines[..=key].join("\n")));

    // One line of each altered. The two forms of a wait are one number for the word in the middle.
    let low = line_with(&lines, 0, "comparison_direction LT");
    assert!(low < bits, "a line of the draw");
    is_another(
        &right,
        &with_line(&lines, low, &lines[low].replace(" LT", " LE")),
    );
    // A zero with a sign has no size, so it stands in the middle either way.
    let sign = line_with(&lines, bits, "comparison_direction GE");
    assert!(sign < key, "a line of the key");
    is_another(
        &right,
        &with_line(&lines, sign, &lines[sign].replace(" GE", " GT")),
    );
    // Under a limit that all measures together do not reach every token stays, equal or not.
    let room = line_with(&lines, key, "comparison_direction LT");
    is_another(
        &right,
        &with_line(&lines, room, &lines[room].replace(" LT", " LE")),
    );
}
