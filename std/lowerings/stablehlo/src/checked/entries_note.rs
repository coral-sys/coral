//! **The note of the attention over the window and over entries** ([`EntriesNote`],
//! `crate::emit::blocks::kept`): a value has, for each row of the step, the mean over its request's
//! last kept rows and over entries of its closed blocks, and over a sink a head. It is
//! [`super::window_note`] with what is read beside the window: the entries in their two pools, the
//! pages of each request's entries, and which of them a row reads ([`EntriesRead`]): all, by a
//! table of how many are closed at each row, or those that a choice has taken.
//!
//! **With a choice the module has no such table**, and its text looks at none. What is promised is
//! then true by every table (`gives`), and whoever uses the note brings the contract's.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::window_note::WindowNote;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_in_order::entry_calls, block_lines::lines_of_codes, entries_told::*};
use vstd::prelude::*;

verus! {

/// Which of a request's entries a row reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntriesRead {
    /// All that are closed at it, so many as this value says: the first of its request.
    All(Val),
    /// Those whose bit is set.
    Taken {
        /// A word of truths for each page of a request's list, `[rows, listed]` in u32.
        words: Val,
        /// So many a row has taken at the most.
        most: u64,
    },
}

/// What a value is that is such an attention.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EntriesNote {
    /// The window's part, with the value. Its words are the node's without those of entries.
    pub near: WindowNote,
    /// The operator's words.
    pub words: Vec<u64>,
    /// Entries of a page.
    pub page: u64,
    /// Pages that the table lists of a request.
    pub listed: u64,
    /// Pages of each pool.
    pub pages: u64,
    /// Codes and scales of the entries.
    pub coded: Val,
    /// Their turned numbers.
    pub turned: Val,
    /// The pages of each request's entries.
    pub lists: Val,
    /// Which of them a row reads.
    pub read: EntriesRead,
}

impl EntriesNote {
    /// What is asked, and of what, where `closed` says how many blocks are closed at each row.
    pub(crate) open spec fn told(self, b: ModuleValues, closed: HloMeaning) -> BlocksAsked {
        let n = self.near;
        BlocksAsked {
            near: n.told(b),
            entries: lines_of_codes(
                ((b.m)(self.coded), (b.m)(self.turned)),
                (n.width, n.codes, n.group),
            ),
            far: entry_calls(
                (self.page as int, self.listed as int, self.pages as int),
                ((b.m)(self.lists), closed),
            ),
            taken: match self.read {
                EntriesRead::All(_) => None,
                EntriesRead::Taken { words, most } => Some(
                    Truths { words: (b.m)(words), many: self.listed as int, most: most as nat },
                ),
            },
        }
    }

    /// The words and the sizes go together: a row of truths has a word for each page that its
    /// request lists, and a page an entry for each bit.
    pub(crate) open spec fn sized(self) -> bool {
        let (w, n) = (self.words@, self.near.words@);
        &&& self.near.sized() && w.len() == 8 && 1 <= w[5] && w[7] == n[7]
        &&& forall|k: int| 0 <= k < 5 ==> #[trigger] w[k] == n[k]
        &&& 0 < self.page && match self.read {
            EntriesRead::All(_) => w[6] == 0,
            EntriesRead::Taken { .. } => 1 <= w[6] && w[6] == self.listed && self.page == 32,
        }
    }

    /// The module has the values, of these types.
    pub(crate) open spec fn typed(self, b: ModuleValues) -> bool {
        let n = self.near;
        &&& n.typed(b) && b.has(self.coded) && b.has(self.turned)
        &&& b.ty(self.coded).element is U8 && b.ty(self.turned).element is U16
        &&& b.ty(self.coded).shape[0] == self.pages && b.ty(self.turned).shape[0] == self.pages
        &&& b.has(self.lists) && b.ty(self.lists) == (Ty {
            element: Element::I32,
            shape: seq![n.requests, self.listed],
        })
        &&& match self.read {
            EntriesRead::All(closed) => b.has(closed) && b.ty(closed) == (Ty {
                element: Element::I32,
                shape: seq![n.rows],
            }),
            EntriesRead::Taken { words, .. } => b.has(words) && b.ty(words) == (Ty {
                element: Element::U32,
                shape: seq![n.rows, self.listed],
            }),
        }
    }

    /// `closed` may be the table: where a row reads all entries it is the module's own value.
    pub(crate) open spec fn may_close(self, b: ModuleValues, closed: HloMeaning) -> bool {
        self.read matches EntriesRead::All(v) ==> closed == (b.m)(v)
    }

    /// By that table the value is the attention.
    #[verifier::opaque]
    pub(crate) open spec fn gives(self, b: ModuleValues, closed: HloMeaning) -> bool {
        self.may_close(b, closed) ==> attends_entries(self.told(b, closed), (b.m)(self.near.value))
    }

    /// The note is true of a module with these values. That the queries by heads are those that
    /// are given it does not say: the text lays them before the entries' calls, and the check reads
    /// it from the module's steps.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        &&& self.sized() && self.typed(b)
        &&& forall|closed: HloMeaning| #[trigger] self.gives(b, closed)
    }

    /// **The attention, by one table that may be it.**
    pub(crate) proof fn lemma_gives(self, b: ModuleValues, closed: HloMeaning)
        requires
            self.holds(b) && self.may_close(b, closed),
        ensures
            self.sized() && self.typed(b),
            attends_entries(self.told(b, closed), (b.m)(self.near.value)),
    {
        reveal(EntriesNote::holds);
        assert(self.gives(b, closed));
        reveal(EntriesNote::gives);
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(EntriesNote::holds);
        reveal(ModuleValues::keep);
        let n = self.near;
        assert(n.step_lines(true).calls(now) =~= n.step_lines(true).calls(was));
        assert(n.told(now) == n.told(was));
        assert forall|closed: HloMeaning| #[trigger] self.gives(now, closed) by {
            assert(self.gives(was, closed));
            reveal(EntriesNote::gives);
            assert(self.told(now, closed) == self.told(was, closed));
        }
    }
}

} // verus!
