//! **What the check says of a text**: a tag of an argument is owed by who
//! calls, a tag that is none is refused, and so is a line that the tag does not say the truth of.
#![allow(clippy::unwrap_used, reason = "a test ends where it has no form")]
use coral_tpu_program::lines::{Line, ProgramText, UnaryOp, ProgramValue};
use coral_tpu_validate::check::check;
use coral_tpu_validate::every_run::text_facts;
use coral_tpu_validate::linear::PointMap;
use coral_tpu_validate::own_tags::Tags;
use coral_tpu_validate::tags::Tag;
use coral_tpu_words::shapes::Element::{self, F32};

const ITEMS: u64 = 4;
const WIDE: u64 = 8;

fn text(chips: u64, rows: &[u64]) -> ProgramText {
    let value = |line: Line, element: Element| ProgramValue {
        element,
        shape: rows.to_vec(),
        line,
    };
    ProgramText {
        chips,
        into: vec![None],
        values: vec![
            value(Line::Argument(0), F32),
            value(Line::Unary(UnaryOp::Negate, 0), F32),
        ],
        results: vec![1],
        kernels: Vec::new(),
    }
}

/// The map that gives number `d` of a point.
fn number(d: usize, wide: usize) -> PointMap {
    let mut ks = vec![0; wide];
    ks[d] = 1;
    PointMap { base: 0, ks }
}

/// Row `i` of a value `[items, wide]` is item `i`'s value `node` of the definition, `[wide]`.
fn row_of(node: usize) -> Tag {
    let none = PointMap {
        base: 0,
        ks: vec![0; 3],
    };
    Tag {
        node,
        item: Some(number(1, 3)),
        at: vec![none, number(2, 3)],
        share: false,
        only: None,
        given: false,
        whose_alone: false,
    }
}

fn said(tags: Vec<Option<Tag>>) -> Result<(), usize> {
    let (t, d) = (text(2, &[ITEMS, WIDE]), text(1, &[WIDE]));
    check(&t, &text_facts(&t).unwrap(), &d, &Tags::whole(tags))
}

/// The argument's tag is the caller's word, and a value without a tag is nobody's claim. Of a value
/// that a line makes it is the caller's word too, where the tag says that it is given.
#[test]
fn what_the_caller_owes_is_taken() {
    assert_eq!(said(vec![Some(row_of(0)), None]), Ok(()));
    assert_eq!(said(vec![None, None]), Ok(()));
    let given = Tag {
        given: true,
        ..row_of(1)
    };
    assert_eq!(said(vec![Some(row_of(0)), Some(given)]), Ok(()));
}

/// The sign of an argument changed is not the argument, and the check says so.
#[test]
fn a_line_that_makes_another_number_is_refused() {
    assert_eq!(said(vec![Some(row_of(0)), Some(row_of(0))]), Err(1));
}

/// A share of an argument; a place with a dimension too many; a node that the definition has not;
/// an item read from a point of another length; and as many tags as another text has values.
#[test]
fn a_tag_that_is_none_is_refused() {
    let with = |change: &dyn Fn(&mut Tag)| {
        let mut tag = row_of(0);
        change(&mut tag);
        said(vec![Some(tag), None])
    };
    assert_eq!(with(&|_| {}), Ok(()));
    assert_eq!(with(&|g| g.share = true), Err(0), "a share");
    assert_eq!(
        with(&|g| g.at.push(number(1, 3))),
        Err(0),
        "a dimension more"
    );
    assert_eq!(with(&|g| g.node = 2), Err(0), "no such node");
    assert_eq!(
        with(&|g| g.item = Some(number(1, 2))),
        Err(0),
        "a shorter point"
    );
    assert_eq!(said(vec![Some(row_of(0))]), Err(2), "a tag too few");
}
