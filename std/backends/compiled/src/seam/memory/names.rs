//! **What a refusal about a range says, as data**: the range by its allocation, who asked for it,
//! and what lies there with its own range and the program that laid it. The words of it are made
//! where the session is told.
use super::super::programs::Loaded;
use super::super::lies;
pub(super) use super::super::stopped::{RangeAsker, ProgramName};
use super::super::stopped::{LiesThere, OwnPlace, PieceThere, RangePlace, RangeSaid, RefusalSaid};
use super::super::words::CallStopped;
use super::{Laid, RangeContents, Span};
use coral_backend_compiled_ranges::PieceOver;
use vstd::prelude::*;

verus! {

/// The most pieces of a range that a refusal names.
const MOST_NAMED: usize = 6;

/// The name of a program.
pub(super) fn name_of(program: &Loaded) -> ProgramName {
    let text = &program.wire.text_sha256;
    [text[0], text[1], text[2], text[3], text[4], text[5], text[6], text[7]]
}

impl RangeContents {
    /// A refusal for `why` of what `asks` wants of `span`, with what lies there.
    pub(super) fn refusal(&self, why: &'static str, asks: RangeAsker, span: Span) -> (r:
        CallStopped)
        ensures
            r is InFull && !r.lost_it(),
    {
        let pieces = self.map.pieces(span.at, span.len);
        let mut there = Vec::new();
        let mut i: usize = 0;
        while i < pieces.len() && i < MOST_NAMED
            invariant
                i <= pieces@.len(),
            decreases pieces@.len() - i,
        {
            there.push(self.piece(&pieces[i]));
            i += 1;
        }
        CallStopped::InFull(
            Box::new(
                RefusalSaid::Range(
                    RangeSaid { why, asks, range: self.place(span), there, pieces: pieces.len() },
                ),
            ),
        )
    }

    fn piece(&self, piece: &PieceOver) -> PieceThere {
        let (lies, len) = match self.laid.get(&piece.over.id.0) {
            Some(Laid::Host { bytes, .. }) => (LiesThere::HostBytes, bytes.len() as u64),
            Some(Laid::Array(array)) => {
                let lies = LiesThere::Array {
                    element: array.wire.element,
                    shape: array.wire.shape.clone(),
                    by: array.by,
                };
                let mut len = 0;
                if let Some(own) = lies::bytes(&array.wire) {
                    len = own;
                }
                (lies, len)
            },
            None => (LiesThere::Unknown, 0),
        };
        let at = piece.at.saturating_sub(piece.over.offset);
        PieceThere {
            lies,
            over: self.place(Span { at, len }),
            len: piece.len,
            from: piece.over.offset,
        }
    }

    /// A range by its allocation, counted from 0 in the order in which they were asked for.
    fn place(&self, span: Span) -> RangePlace {
        let mut own = None;
        let mut number: usize = 0;
        while number < self.allocations.len() && own.is_none()
            invariant
                number <= self.allocations@.len(),
            decreases self.allocations@.len() - number,
        {
            let of = self.allocations[number];
            let len = if of.len > 1 {
                of.len
            } else {
                1
            };
            if of.at <= span.at && span.at - of.at < len {
                own = Some(OwnPlace { number, len: of.len, from: span.at - of.at });
            }
            number += 1;
        }
        RangePlace { at: span.at, len: span.len, own }
    }
}

} // verus!
