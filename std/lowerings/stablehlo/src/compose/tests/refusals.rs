//! Each refusal, by its reason.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE};
use super::rows::product_of;
use crate::ir::Element::{Bf16, F32, I32, U16, U32, U8};
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::NodeIxWire;

/// A copy of rows of 4 numbers.
fn copy() -> Hand {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, 4]), h.array(U16, &[3, 4]));
    let value = h.row(x, Bf16, 4);
    h.store(y, Bf16, 4, value);
    h
}

/// The reason of a refusal over buffer `buffer`.
fn over(buffer: u64, h: &Hand) -> &'static str {
    match h.module() {
        Err(EmitError::View {
            unit: 0,
            buffer: b,
            why,
        }) if b == buffer => why,
        other => panic!("{other:?}"),
    }
}

/// The reason of a refusal over the unit.
fn of_unit(h: &Hand) -> &'static str {
    match h.module() {
        Err(EmitError::Unit { unit: 0, why }) => why,
        other => panic!("{other:?}"),
    }
}

/// `copy` with one thing changed.
fn changed(change: impl FnOnce(&mut Hand)) -> Hand {
    let mut h = copy();
    assert!(h.module().is_ok());
    change(&mut h);
    h
}

fn view(h: &mut Hand) -> &mut ViewWire {
    &mut h.contract.inputs[0].view
}

#[test]
fn a_port_that_is_no_row_of_its_array_is_refused() {
    let h = changed(|h| view(h).cells[0].offset.linear.terms[0].0 = 6);
    assert!(over(0, &h).contains("goes on in the next one"));
    let h = changed(|h| view(h).cells[0].offset.linear.terms[1].0 = 4);
    assert!(over(0, &h).contains("side by side"));
    let h = changed(|h| view(h).cells[0].offset.linear.constant = 1);
    assert!(over(0, &h).contains("inside a number"));
    let h = changed(|h| view(h).guards.push(plain(1, &[(-1, dim(0))])));
    assert!(over(0, &h).contains("a condition"));
    let h = changed(|h| view(h).bounds[0] = linear(3, &[]));
    assert!(over(0, &h).contains("another number of items"));
    let h = changed(|h| view(h).bounds[1] = linear(2, &[]));
    assert!(over(0, &h).contains("more than one member"));
    let h = changed(|h| h.contract.inputs[0].members = plain(0, &[]));
    assert!(over(0, &h).contains("more than one member"));
    let h = changed(|h| h.contract.inputs[0].mirror = Some(0));
    assert!(of_unit(&h).contains("second copy"));
    let h = changed(|h| view(h).cells[0].offset.linear.terms.push((2, LIVE)));
    assert!(over(0, &h).contains("something other than the item"));
    let h = changed(|h| h.arrays.arrays[0].array.shape = vec![2, 6]);
    assert!(over(0, &h).contains("no dimension of the array"));
    let h = changed(|h| h.arrays.arrays[0].array.shape = vec![3, 3]);
    assert!(over(0, &h).contains("whole number of such rows"));
    let h = changed(|h| h.arrays.arrays[0].array.element = I32);
    assert!(over(0, &h).contains("another format"));
    let h = changed(|h| view(h).lane = linear(1, &[]));
    assert!(over(0, &h).contains("a part of its cell"));
}

/// A list with such a fact holds of no launch, so a statement about launches where it does would
/// say nothing.
#[test]
fn a_launch_that_asks_for_a_stored_value_is_refused() {
    let live = plain(0, &[(1, LIVE)]);
    let range = AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: live.clone(),
    };
    let h = changed(|h| h.contract.events[0].int_pre.push(range));
    assert!(h.module().is_ok());
    let h = changed(|h| {
        let stored = AssertWire::Stores {
            view: view(h).clone(),
            target: TargetWire {
                node: NodeIdWire {
                    base: NodeIxWire(0),
                    sub: 0,
                },
                group: live.clone(),
                index: live.clone(),
                element: live,
                pin: None,
            },
        };
        h.contract.events[0].int_pre.push(stored);
    });
    assert!(of_unit(&h).contains("a stored value as a fact"));
}

#[test]
fn a_copy_into_another_format_is_refused() {
    let copy = |to| {
        let mut h = Hand::new(3, 0);
        let (x, y) = (h.array(I32, &[3, 4]), h.array(to, &[3, 4]));
        let value = h.row(x, I32, 4);
        h.store(y, to, 4, value);
        h
    };
    assert!(copy(I32).module().is_ok());
    assert!(of_unit(&copy(U32)).contains("into another format"));
}

#[test]
fn an_index_word_without_its_range_is_refused() {
    let picked = |below| {
        let mut h = Hand::new(3, 0);
        let (words, x) = (h.array(I32, &[3]), h.array(U16, &[5, 4]));
        let y = h.array(U16, &[3, 4]);
        let found = h.picked(x, Bf16, 4, words, below);
        h.store(y, Bf16, 4, found);
        h
    };
    assert!(picked(5).module().is_ok());
    assert!(over(1, &picked(6)).contains("a row that the array has not"));
    let mut h = picked(5);
    view(&mut h).guards.pop();
    assert!(over(1, &h).contains("whose range"));
}

/// Each thing that makes a view with an index word one of rows, with that thing changed.
#[test]
fn a_view_whose_word_names_no_row_is_refused() {
    let refused = |change: &dyn Fn(&mut ViewWire)| {
        let mut h = Hand::new(3, 0);
        let (words, x) = (h.array(I32, &[3]), h.array(U16, &[5, 4]));
        let y = h.array(U16, &[3, 4]);
        let found = h.picked(x, Bf16, 4, words, 5);
        h.store(y, Bf16, 4, found);
        assert!(h.module().is_ok());
        change(view(&mut h));
        over(1, &h)
    };
    // The word that the conditions speak of is not the offset's, or is not kept from below or
    // above.
    for (guard, of) in [(0, 1), (1, 1), (0, -1), (1, -1)] {
        let another = refused(&|v| v.guards[guard].words[0].1.index.constant += 1);
        assert!(another.contains("whose range"), "{another}");
        let doubled = refused(&|v| v.guards[guard].words[0].0 *= 2 * of);
        assert!(doubled.contains("whose range"), "{doubled}");
    }
    assert!(refused(&|v| v.guards[0].linear.constant = 1).contains("whose range"));
    let offset = |change: fn(&mut AffineWire)| refused(&|v| change(&mut v.cells[0].offset));
    assert!(offset(|o| o.words[0].0 = 7).contains("inside a number"));
    assert!(offset(|o| o.linear.constant = 2).contains("goes on in the next one"));
    assert!(offset(|o| o.linear.constant = 8).contains("another row than the first"));
    assert!(offset(|o| o.linear.terms.push((8, dim(0)))).contains("and by the item"));
    let word =
        |change: fn(&mut LinearWire)| refused(&|v| change(&mut v.cells[0].offset.words[0].1.index));
    assert!(word(|w| w.terms.push((1, dim(2)))).contains("each number of a row"));
    assert!(word(|w| w.constant = 1).contains("another item's row"));
    assert!(word(|w| w.constant = -1).contains("inside a number"));
}

#[test]
fn a_format_of_two_rows_is_refused() {
    let h = copy();
    let mut said = h.deployment();
    let of = |said: &DeploymentWire| {
        let mesh = MeshShape { chips: 1 };
        crate::emit(said, 0, 0, &h.arrays, mesh, &crate::calls::plain()).map(|_| ())
    };
    assert_eq!(of(&said), Ok(()));
    // Two rows that no program has are nothing to it.
    let row = |id: &str| RegisteredSpecWire {
        id: id.into(),
        attributes: vec![],
    };
    said.policy
        .codecs
        .extend([row("coral/other"), row("coral/other")]);
    assert_eq!(of(&said), Ok(()));
    said.policy.codecs.push(row("coral/bf16"));
    let Err(EmitError::Unit { unit: 0, why }) = of(&said) else {
        panic!("a table with two rows of one format was taken");
    };
    assert!(why.contains("of one format"));
}

#[test]
fn a_store_that_is_not_all_rows_is_refused() {
    // A launch that names the live rows alone may not write those behind them, and a program writes
    // whole arrays.
    let h = changed(|h| h.event().writes[0].bounds[0] = linear(0, &[(1, LIVE)]));
    assert!(over(1, &h).contains("also those past the live ones"));
    let h = changed(|h| {
        let value = OperandWire::Input(0);
        h.store(h.arrays.arrays[1].buffer, Bf16, 4, value);
    });
    assert!(over(1, &h).contains("two outputs store into one place"));
    let h = changed(|h| h.contract.outputs[0].live.push(plain(0, &[(1, dim(0))])));
    assert!(over(1, &h).contains("the pool is not"));
}

#[test]
fn a_unit_that_is_not_one_run_of_one_program_is_refused() {
    let h = changed(|h| h.params[0] = (0, 4));
    assert!(of_unit(&h).contains("more items than the arrays have rows"));
    let h = changed(|h| h.params.clear());
    assert!(of_unit(&h).contains("does not say how many items"));
    let scalar = |value| ArgWire::Scalar { value, width: 4 };
    let h = changed(|h| h.launch().args.push(scalar(plain(0, &[(1, LIVE)]))));
    assert!(of_unit(&h).contains("not the same in every step"));
    assert!(changed(|h| h.launch().args.push(scalar(plain(3, &[]))))
        .module()
        .is_ok());
    let h = changed(|h| {
        let again = h.launch().clone();
        h.event().launches.push(again);
    });
    assert!(of_unit(&h).contains("not one launch"));
    let h = changed(|h| h.launch().comm = Some(0));
    assert!(of_unit(&h).contains("collective"));
    let h = changed(|h| {
        if let ArgWire::Ptr { offset, .. } = &mut h.launch().args[0] {
            offset.linear.constant = 8;
        }
    });
    assert!(of_unit(&h).contains("first byte"));
    let h = changed(|h| drop(h.launch().args.remove(0)));
    assert!(over(0, &h).contains("no pointer"));
}

#[test]
fn a_value_that_the_body_does_not_give_is_refused() {
    let h = changed(|h| h.contract.outputs[0].source = OperandWire::Body(0));
    assert!(of_unit(&h).contains("not there yet"));
    let h = changed(|h| {
        h.contract.outputs[0].source = OperandWire::Carry {
            init: 0,
            body: 0,
            cont: plain(0, &[]),
        };
    });
    assert!(of_unit(&h).contains("the item before"));
    // Of an operator, where such an operand stands, and of an output.
    let extended = || OperandWire::Extended {
        init: 0,
        body: 0,
        count: plain(1, &[(1, dim(0))]),
        own: OwnItemsWire::up_to_reader(),
    };
    let h = changed(|h| h.contract.outputs[0].source = extended());
    assert!(of_unit(&h).contains("the items up to its own"));
    let h = changed(|h| {
        let made = h.node("coral/scale", &[4, 2, 1, 0], &[extended()], 4);
        h.contract.outputs[0].source = made;
    });
    assert!(of_unit(&h).contains("the items up to its own"));
    let unknown = |h: &mut Hand| {
        let made = h.node("acme/unheard-of", &[4], &[OperandWire::Input(0)], 4);
        h.contract.outputs[0].source = made;
    };
    let id = "acme/unheard-of".to_string();
    assert_eq!(
        changed(unknown).module().err(),
        Some(EmitError::Operator { unit: 0, id })
    );
    let h = changed(|h| {
        let made = h.node("coral/add", &[4, 1, 0], &[OperandWire::Input(0)], 5);
        h.contract.outputs[0].source = made;
    });
    assert!(of_unit(&h).contains("another length"));
    // A value in f32 does not go into bf16 without an operator that says so.
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(F32, &[3, 4]), h.array(Bf16, &[3, 4]));
    let value = h.row(x, F32, 4);
    h.store(y, Bf16, 4, value.clone());
    let made = h.node("coral/add", &[4, 1, 1], &[value], 4);
    h.contract.outputs[0].source = made;
    assert!(of_unit(&h).contains("a format it was not made in"));
}

#[test]
fn what_is_not_there_is_named() {
    let h = changed(|h| drop(h.arrays.arrays.pop()));
    assert_eq!(h.module().err(), Some(EmitError::NoArray(1)));
    let h = changed(|h| h.arrays.arrays.push(h.arrays.arrays[0].clone()));
    assert_eq!(h.module().err(), Some(EmitError::NoArray(0)));
    let h = changed(|h| view(h).codec = 77);
    assert_eq!(h.module().err(), Some(EmitError::NoSuch("codec", 77)));
    let mut h = Hand::new(3, 0);
    let x = h.array(U8, &[3, 4]);
    h.row(x, U8, 4);
    assert!(over(0, &h).contains("no array has"));
    let h = changed(|h| {
        h.contract.body.push(BodyNodeWire {
            op: 9,
            args: vec![],
            len: plain(1, &[]),
        });
    });
    assert_eq!(h.module().err(), Some(EmitError::NoSuch("operator", 9)));
}

/// A table that a launch makes beside its results, of which only a fact speaks: no output says what
/// stands in it.
#[test]
fn a_table_that_no_output_says_is_refused() {
    let h = changed(|h| {
        let made = h.array(I32, &[3]);
        let items = linear(3, &[]);
        h.event()
            .writes
            .push(Hand::rows_view(made, I32, items.clone(), (1, 0, 1)));
        let own = word(made, WordKindWire::I32, 0, &[(1, dim(0))]);
        h.event().int_post.push(AssertWire::AllHold {
            rank: 1,
            bounds: vec![items],
            guards: vec![],
            conclusion: sum(0, &[], &[(1, own)]),
        });
    });
    assert!(over(2, &h).contains("no output says"));
}

/// The model's graph says that the operator chooses, and no list here knows it: chips that each
/// made their own choice could go on with different ones.
#[test]
fn a_choice_that_nobody_gives_to_all_chips_is_refused() {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(Bf16, &[3, 4]), h.array(Bf16, &[3, 4]));
    let value = h.row(x, Bf16, 4);
    let made = h.node("coral/add", &[4, 1, 0], &[value], 4);
    h.store(y, Bf16, 4, made);
    assert!(h.module().is_ok());
    h.kinds[0] = OpKindWire::Discrete;
    let id = "coral/add".to_string();
    assert_eq!(h.module().err(), Some(EmitError::Operator { unit: 0, id }));
    h.kinds.clear();
    assert_eq!(
        h.module().err(),
        Some(EmitError::NoSuch("operator's kind", 0))
    );
}

/// The planted faults of a result that is shorter than what the launch says it writes: a program
/// would leave the rest of the range as it was, and nothing behind `emit` asks for it.
#[test]
fn a_result_shorter_than_the_launch_says_is_refused() {
    // Rows: the launch names 3 and the array has 2, for steps of 2 rows at the most.
    let h = changed(|h| {
        h.params[0] = (0, 2);
        h.arrays.arrays[1].array.shape = vec![2, 4];
    });
    assert!(over(1, &h).contains("behind the array's last row"));
    // The same where the launch names more than the outputs need.
    let h = changed(|h| h.event().writes[0].bounds[0] = linear(4, &[]));
    assert!(over(1, &h).contains("behind the array's last row"));
    // Columns.
    let h = changed(|h| h.arrays.arrays[1].array.shape = vec![3, 3]);
    assert!(over(1, &h).contains("whole number of such rows"));
    let h = changed(|h| h.arrays.arrays[1].array.shape = vec![4, 3]);
    assert!(over(1, &h).contains("no dimension of the array begins such a row"));
    // One number at the end.
    let h = changed(|h| h.arrays.arrays[1].array.shape = vec![11]);
    assert!(over(1, &h).contains("whole number of such rows"));
}

/// Each chip has a part of the row, of the weight or of the result: the graph has to say so, one
/// array a chip.
#[test]
fn an_array_that_is_cut_inside_the_program_is_refused() {
    for (at, axis) in [(0, 1), (1, 0), (2, 1)] {
        let mut h = product_of(false);
        assert!(h.on(8).is_ok());
        h.cut(at, axis, 2);
        let made = h.on(8);
        assert!(
            matches!(made, Err(EmitError::View { buffer, why, .. }) if buffer == at as u64 && why.contains("cut over the chips inside a program")),
            "{at}: {made:?}"
        );
    }
}
