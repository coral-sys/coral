//! The certificate has one copy for each input of a reader, so two uses of a copy or a part of it
//! that name different ones are refused by name.
use super::*;
use crate::plan::{Copies, CopyUse};

/// The copied node.
const VALUE: u64 = 3;
/// The node that reads it.
const READER: u64 = 5;

fn node(base: u64, sub: u64) -> NodeIdWire {
    NodeIdWire {
        base: NodeIxWire(base),
        sub,
    }
}

/// Input `input` of part `part` of [`READER`] reads the copy that rank `rank` keeps of [`VALUE`].
fn reads(part: u64, input: u64, rank: u64) -> CopyUse {
    CopyUse {
        consumer: node(READER, part),
        consumer_rank: None,
        input,
        source: node(VALUE, 1),
        source_rank: rank,
    }
}

/// The uses of [`VALUE`], of which each rank keeps one copy: reader, input and copy.
fn certified(uses: Vec<CopyUse>) -> Result<Vec<(u64, u64, u64)>, BuildError> {
    let copies = Copies {
        nodes: [(VALUE, 1)].into(),
        uses,
        ..Copies::default()
    };
    let uses = copies.uses_of(VALUE)?;
    let said = |u: &UseWire| (u.consumer.sub, u.input, u.copy);
    Ok(uses.iter().map(said).collect())
}

/// A small step where part 2 reads the copy of rank 2, and a large one where it reads that of
/// rank 1.
#[test]
fn one_input_that_reads_two_copies_is_refused() {
    assert_eq!(
        certified(vec![reads(2, 0, 2), reads(1, 0, 1), reads(2, 0, 1)]),
        Err(BuildError::TwoCopies {
            node: VALUE,
            reader: (READER, 2),
            input: 0,
            copies: (2, 1),
        })
    );
}

/// A reader that is neither a copy nor a part, computed by two cards from a copy each: the first
/// copy stands, and the plan check judges it.
#[test]
fn a_reader_without_a_part_has_the_first_copy() {
    assert_eq!(
        certified(vec![reads(0, 0, 0), reads(0, 0, 1)]),
        Ok(vec![(0, 0, 0)])
    );
}

/// The same copy twice is one entry. Another part and another input have entries of their own, and
/// the reference graph's own edge (part 0) has the first copy that was named, which is no clash
/// with the parts.
#[test]
fn uses_that_agree_are_one_entry() {
    let uses = vec![
        reads(2, 0, 2),
        reads(2, 0, 2),
        reads(1, 0, 1),
        reads(2, 1, 0),
    ];
    assert_eq!(
        certified(uses),
        Ok(vec![(0, 0, 2), (0, 1, 0), (1, 0, 1), (2, 0, 2), (2, 1, 0)])
    );
}
