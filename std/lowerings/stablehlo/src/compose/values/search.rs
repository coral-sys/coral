//! DeepSeek-V4's search of its index, one chip's part (`coral/block-scores`): the ports as the
//! scores of [`crate::emit::search`]. Every chip has the whole index and all requests' lists of its
//! pages; its number says which entries of a text are its own to score. The choice among all
//! chips' scores is a node of its own (`coral/choice-by-scores`).
use super::super::kept::{By, Holds, KeptRun};
use super::Program;
use crate::emit::part_scores::{part_count, part_scores, StepAsked};
use crate::emit::search::SearchIndex;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
use crate::why::EmitError;
use coral_plan_schema::data::{AffineWire, OperandWire, OwnItemsWire};

/// So many rows are scored at once, each beside a copy of its text's entries.
const TOGETHER: u64 = 32;

/// What a list of scales reads: the run of the store that its port shows, and behind it the node,
/// the count and the rows of the step's own entries, if it goes on with such.
type ReadsScales = (KeptRun, Option<(u64, AffineWire, OwnItemsWire)>);

/// A part of a search whose entries are scored.
pub(super) struct Part {
    /// The entries' scales.
    scales: ReadsScales,
    /// The entries of a page, the parts of a text, and the places of a part.
    sizes: [u64; 3],
    /// The scores' note, which knows at which places an entry is there.
    note: usize,
}

impl Program<'_> {
    /// The chip's scores, one for each entry of its part, `[rows, places]` in f32. `words` are
    /// chip 0's.
    pub(super) fn block_scores(
        &mut self,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<Val, EmitError> {
        let unit = self.unit;
        let other = || unit.no("a search of an index with other words or operands than it has");
        // How long the blocks are changes nothing in the text: a port has the entries themselves.
        let (&[heads, width, block, group, run, parts, 0, places], [query, weights, codes, scales]) =
            (words, args)
        else {
            return Err(other());
        };
        if group != width || parts != self.mesh.chips {
            return Err(other());
        }
        let read = self.reads_scales(scales)?;
        let ((codes, own), (scales, own_scales)) = (self.kept_run(codes)?, self.kept_run(scales)?);
        // An entry is a line of each of the two pools: its codes, and its one scale.
        let (c, s) = (codes.run, scales.run);
        // The scales lie as numbers of f32 or as the bits of such, and the text reads either.
        let lie = (codes.holds, scales.holds) == (Holds::Codes, Holds::Wide)
            && (c.positions, c.position, c.first, c.count) == (run, width, 0, width)
            && (s.positions, s.position, s.first, s.count) == (run, s.number, 0, 1);
        if codes.by != scales.by || !lie {
            return Err(unit.view(codes.buffer)(
                "an index whose entries lie otherwise than the search's text reads them",
            ));
        }
        let pools = [codes.buffer, scales.buffer];
        let (pages, starts, closed, pools) = match (&codes.by, own, own_scales) {
            (By::Closed(c), None, None) => {
                let pools = [self.input(pools[0])?, self.input(pools[1])?];
                (c.pages, c.starts, c.closed, pools)
            }
            // The step's own entries are stored before any is read.
            (By::Before(b), Some(own), Some(own_scales)) => {
                let (coded, closed) = self.stores_entries(codes, b, own)?;
                let (sized, again) = self.stores_entries(scales, b, own_scales)?;
                if again != closed {
                    return Err(unit.no("the parts of an entry are counted by two tables"));
                }
                let pools = [
                    self.left(pools[0], coded, unit.array(pools[0])?)?,
                    self.left(pools[1], sized, unit.array(pools[1])?)?,
                ];
                (b.pages, b.starts, closed, pools)
            }
            _ => {
                return Err(unit.view(codes.buffer)(
                    "a search of something other than the entries of a request's closed blocks",
                ))
            }
        };
        let listed = unit.array(pages)?.shape[1];
        if parts.checked_mul(places) != listed.checked_mul(run) || places == 0 {
            return Err(unit.view(pages)(
                "lists of another length than the search has places",
            ));
        }
        let rows = self.said.rows;
        let requests = unit.array(starts)?.shape[0] - 1;
        let held = unit.array(codes.buffer)?.shape[0];
        let stored = self.b.reshape(pools[0], &[held, run, width])?;
        let sizes = self.b.reshape(pools[1], &[held, run])?;
        let lists = self.input(pages)?;
        let lists = self.part(lists, 0, 0, requests)?;
        let index = SearchIndex {
            codes: stored,
            scales: sizes,
            lists,
            parts,
        };
        let (OperatorInput::Rows(query), OperatorInput::Rows(weights)) =
            (self.value(query)?, self.value(weights)?)
        else {
            return Err(unit.no("a search with the same queries or weights for every row"));
        };
        if self.b.element(query) != Element::Bf16 || self.b.shape(weights) != [rows, heads] {
            return Err(other());
        }
        let starts = self.input(starts)?;
        let closed = self.input(closed)?;
        let asked = StepAsked {
            flat: query,
            weights,
            starts,
            closed,
        };
        let many = if rows.is_multiple_of(TOGETHER) {
            TOGETHER
        } else {
            rows
        };
        let before = self.b.notes_made();
        let score = part_scores(&mut self.b, index, asked, (heads, block), many)?;
        let note = self.b.note_of(score, before).ok_or_else(other)?;
        self.scored.push(Part {
            scales: read,
            sizes: [run, parts, places],
            note,
        });
        Ok(score)
    }

    /// What the list of scales `o` reads.
    fn reads_scales(&self, o: &OperandWire) -> Result<ReadsScales, EmitError> {
        let (run, own) = self.kept_run(o)?;
        let own = own.map(|own| (own.body, own.count.clone(), own.own.clone()));
        Ok((run.clone(), own))
    }

    /// How many entries the chip's part has at each row, `[rows, 1]` in f32: the places at which
    /// the scores of the same part found one. `words` are chip 0's.
    pub(super) fn entries_of_part(
        &mut self,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<Val, EmitError> {
        let unit = self.unit;
        let (&[run, parts, 0, places], [scales]) = (words, args) else {
            return Err(
                unit.no("a count of a part's entries with other words or operands than it has")
            );
        };
        let scales = self.reads_scales(scales)?;
        let same = |p: &&Part| p.scales == scales && p.sizes == [run, parts, places];
        let Some(part) = self.scored.iter().find(same) else {
            return Err(unit.no("a count of a part's entries without the scores of that part"));
        };
        part_count(&mut self.b, part.note)
    }
}
