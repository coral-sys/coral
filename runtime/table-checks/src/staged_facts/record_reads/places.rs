//! **Where a word lies in the block** (`InboxReadWalk::place_of`). A word of a plugin's table has
//! no place here: that table has its writer, and no table of the engine's is found in it.
use super::super::record_window::in_columns;
use super::{of_any, InboxReadWalk};
use coral_plan_ir::data::{kind_width, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

impl InboxReadWalk<'_> {
    /// The byte of the block where word `w` lies, if its index is a number, its buffer has the
    /// words of one part and of no other, and it is no word of a plugin's table.
    pub(super) fn place_of(&self, w: &WordData) -> (r: Option<usize>) {
        self.place_at(w.buffer, w.index.constant, w.kind)
    }

    /// The same for word `word`, of kind `kind`, in `buffer`.
    pub(super) fn place_at(&self, buffer: BufferIx, word: i64, kind: WordKindData) -> (r: Option<
        usize,
    >) {
        if of_any(self.loose.as_slice(), buffer) || word < 0 {
            return None;
        }
        let mut found: Option<usize> = None;
        let mut k: usize = 0;
        while k < self.same.len()
            decreases self.same@.len() - k,
        {
            let (x, i) = self.same[k];
            if x.0 == buffer.0 {
                if found.is_some() || i >= self.parts.len() {
                    return None;
                }
                found = Some(i);
            }
            k += 1;
        }
        let i = found?;
        if i >= self.parts.len() || self.parts[i].start > self.parts[i].end {
            return None;
        }
        let p = self.parts[i];
        let room = (p.end - p.start) as u64;
        let off = (word as u64).checked_mul(kind_width(&kind))?;
        if off > room || kind_width(&kind) > room - off {
            return None;
        }
        let at = p.start + off as usize;
        if in_columns(self.plugin, at) {
            return None;
        }
        Some(at)
    }
}

} // verus!
