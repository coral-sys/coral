//! **Each rule on a small program of its own**: one that the check takes, and the same with a
//! fault, which it refuses at the line that has the fault.
#![allow(
    clippy::unwrap_used,
    reason = "a test ends where its program has no form"
)]
use coral_tpu_program::lines::{
    BinaryOp, ExternalKernel, Line, Number, ProgramText, ProgramValue, UnaryOp,
};
use coral_tpu_validate::check::check;
use coral_tpu_validate::every_run::text_facts;
use coral_tpu_validate::linear::PointMap;
use coral_tpu_validate::own_tags::Tags;
use coral_tpu_validate::tags::Tag;
use coral_tpu_words::shapes::Element::{self, F32};

/// A base, and a factor for each number of the point that has one. Number 0 is the chip's.
type Map<'a> = (i64, &'a [(usize, i64)]);

/// The definition's line.
fn line(shape: &[u64], line: Line) -> ProgramValue {
    of(F32, shape, line)
}

fn of(element: Element, shape: &[u64], line: Line) -> ProgramValue {
    ProgramValue {
        element,
        shape: shape.to_vec(),
        line,
    }
}

/// A line of the chips' program whose points have these places in value `node` of the definition.
fn has(shape: &[u64], it: Line, node: usize, at: &[Map<'_>]) -> (ProgramValue, Option<Tag>) {
    let wide = shape.len() + 1;
    let linear = |m: &Map<'_>| {
        let mut ks = vec![0; wide];
        for (d, k) in m.1 {
            ks[*d] += k;
        }
        PointMap { base: m.0, ks }
    };
    let mut all = vec![linear(&(0, &[]))];
    all.extend(at.iter().map(linear));
    let tag = Tag {
        node,
        item: None,
        at: all,
        share: false,
        only: None,
        given: false,
        whose_alone: false,
    };
    (line(shape, it), Some(tag))
}

fn program(chips: u64, values: Vec<ProgramValue>) -> ProgramText {
    let arguments = values
        .iter()
        .filter(|v| matches!(v.line, Line::Argument(_)))
        .count();
    ProgramText {
        chips,
        into: vec![None; arguments],
        results: vec![values.len() - 1],
        values,
        kernels: vec![ExternalKernel {
            name: "a_part".into(),
            text: vec![],
        }],
    }
}

fn said(chips: Vec<(ProgramValue, Option<Tag>)>, d: Vec<ProgramValue>) -> Result<(), usize> {
    let (values, tags) = chips.into_iter().unzip();
    let t = program(4, values);
    check(
        &t,
        &text_facts(&t).unwrap(),
        &program(1, d),
        &Tags::whole(tags),
    )
}

const ROW: Map<'static> = (0, &[(1, 1)]);
const COLUMN: Map<'static> = (0, &[(2, 1)]);

fn negated(x: usize) -> Line {
    Line::Unary(UnaryOp::Negate, x)
}

#[test]
fn a_line_has_the_node_that_does_the_same_work() {
    let text = |op: UnaryOp, order: (usize, usize)| {
        let d = vec![
            line(&[6], Line::Argument(0)),
            line(&[6], Line::Argument(1)),
            line(&[6], Line::Binary(BinaryOp::Subtract, 0, 1)),
            line(&[6], negated(2)),
        ];
        let c = vec![
            has(&[6], Line::Argument(0), 0, &[ROW]),
            has(&[6], Line::Argument(1), 1, &[ROW]),
            has(
                &[6],
                Line::Binary(BinaryOp::Subtract, order.0, order.1),
                2,
                &[ROW],
            ),
            has(&[6], Line::Unary(op, 2), 3, &[ROW]),
        ];
        said(c, d)
    };
    assert_eq!(text(UnaryOp::Negate, (0, 1)), Ok(()));
    assert_eq!(text(UnaryOp::Exponential, (0, 1)), Err(3), "other work");
    assert_eq!(text(UnaryOp::Negate, (1, 0)), Err(2), "the other way round");
}

#[test]
fn a_transpose_has_its_operands_node() {
    let text = |at: [Map<'_>; 2]| {
        let from = vec![1, 0];
        let c = vec![
            has(&[4, 6], Line::Argument(0), 0, &[ROW, COLUMN]),
            has(&[6, 4], Line::Transpose { x: 0, from }, 0, &at),
        ];
        said(c, vec![line(&[4, 6], Line::Argument(0))])
    };
    assert_eq!(text([COLUMN, ROW]), Ok(()));
    assert_eq!(text([ROW, COLUMN]), Err(1));
}

/// The definition cuts its one dimension, and the chips' program has it cut from the beginning.
#[test]
fn a_reshape_of_the_definition_is_looked_through() {
    let text = |at: [Map<'_>; 2]| {
        let d = vec![
            line(&[24], Line::Argument(0)),
            line(&[6, 4], Line::Reshape(0)),
            line(&[6, 4], negated(1)),
        ];
        let c = vec![
            has(&[6, 4], Line::Argument(0), 0, &[(0, &[(1, 4), (2, 1)])]),
            has(&[6, 4], negated(0), 2, &at),
        ];
        said(c, d)
    };
    assert_eq!(text([ROW, COLUMN]), Ok(()));
    assert_eq!(text([COLUMN, ROW]), Err(1));
}

/// The chips' program works on one piece of what the definition joins first.
#[test]
fn a_join_of_the_definition_is_looked_through() {
    let text = |from: i64| {
        let d = vec![
            line(&[4], Line::Argument(0)),
            line(&[4], Line::Argument(1)),
            line(
                &[8],
                Line::Concatenate {
                    xs: vec![0, 1],
                    dim: 0,
                },
            ),
            line(&[8], negated(2)),
        ];
        let c = vec![
            has(&[4], Line::Argument(0), 0, &[ROW]),
            has(&[4], Line::Argument(1), 1, &[ROW]),
            has(&[4], negated(1), 3, &[(from, &[(1, 1)])]),
        ];
        said(c, d)
    };
    assert_eq!(text(4), Ok(()));
    assert_eq!(text(0), Err(2), "the other piece");
    assert_eq!(text(2), Err(2), "half of each");
}

/// A dimension of length 1 is read at 0 by a broadcast, and the tag may say `1 * place` there. Of
/// two rows that is another element.
#[test]
fn a_dimension_of_length_1_counts_for_nothing() {
    let text = |rows: u64| {
        let (own, starts) = ([ROW, COLUMN], vec![0, 0]);
        let d = vec![line(&[rows, 6], Line::Argument(0))];
        let c = vec![
            has(&[rows, 6], Line::Argument(0), 0, &own),
            has(&[1, 6], Line::Slice { x: 0, starts }, 0, &own),
            has(
                &[rows, 6],
                Line::Broadcast {
                    x: 1,
                    to: vec![0, 1],
                },
                0,
                &own,
            ),
        ];
        said(c, d)
    };
    assert_eq!(text(1), Ok(()));
    assert_eq!(text(2), Err(2), "the first row for both");
}

/// Each chip has a share of the definition's value, which an external kernel gives: the caller
/// answers for that. The program turns the shares and adds them up.
#[test]
fn the_sum_of_the_shares_is_the_value() {
    let text = |share: bool, at: [Map<'_>; 2]| {
        let d = vec![line(&[4, 6], Line::Argument(0)), line(&[4, 6], negated(0))];
        let call = Line::Call {
            kernel: 0,
            xs: vec![0],
            results: 1,
        };
        let mut part = has(&[4, 6], call, 1, &[ROW, COLUMN]);
        let tag = part.1.as_mut().unwrap();
        (tag.given, tag.share) = (true, share);
        let from = vec![1, 0];
        let mut turned = has(&[6, 4], Line::Transpose { x: 1, from }, 1, &at);
        turned.1.as_mut().unwrap().share = share;
        let c = vec![
            has(&[4, 6], Line::Argument(0), 0, &[ROW, COLUMN]),
            part,
            turned,
            has(&[6, 4], Line::AllReduce(2), 1, &[COLUMN, ROW]),
        ];
        said(c, d)
    };
    assert_eq!(text(true, [COLUMN, ROW]), Ok(()));
    assert_eq!(
        text(true, [ROW, COLUMN]),
        Err(2),
        "the share of another place"
    );
    assert_eq!(text(false, [COLUMN, ROW]), Err(3), "whole values added up");
}

/// 0 on each chip adds up to 0, and 1 on each chip does not add up to 1.
#[test]
fn a_constant_is_a_share_of_0_alone() {
    let text = |whole: u64| {
        let number = Number::Decimal {
            minus: false,
            whole,
            part: 0,
            places: 1,
            low: false,
            power: 0,
        };
        let mut share = has(&[6], Line::Constant(number), 0, &[ROW]);
        share.1.as_mut().unwrap().share = true;
        said(vec![share], vec![line(&[6], Line::Constant(number))])
    };
    assert_eq!(text(0), Ok(()));
    assert_eq!(text(1), Err(0));
}
