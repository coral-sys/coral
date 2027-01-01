//! **The note of a store of rows** (`crate::emit::rows::keep_rows`): which value is which pool with
//! which rows stored, as `crate::proofs::row_store` says it.
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::proofs::{row_store::*, row_store_calls::*};
use vstd::prelude::*;

verus! {

/// `value` is `pool` with a row of `new` at each place that `places_of_rows` names, and everything
/// else as it was, to the bit. A position of the pool has `wide` numbers, of which a row brings
/// `many` from number `first` on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoredRowsNote {
    /// How many rows are given.
    pub rows: u64,
    /// Positions of the pool.
    pub places: u64,
    /// Numbers of a position.
    pub wide: u64,
    /// The first that a row brings.
    pub first: u64,
    /// How many it brings.
    pub many: u64,
    /// The pool before.
    pub pool: Val,
    /// The place of each row; below 0 for a row that is stored nowhere.
    pub slots: Val,
    /// What each row brings.
    pub new: Val,
    /// The pool after.
    pub value: Val,
}

/// A pool of such rows, each of which has its own place.
// verus-lint: allow(no-new-open-spec): the words of a note, which its users unfold
pub open spec fn row_pool(t: Ty, places: int, (wide, first, many): (int, int, int)) -> RowPool {
    RowPool { t, places, wide, first, many, block: 1 }
}

impl StoredRowsNote {
    /// The pool's rows, by the module's types.
    pub(crate) open spec fn pool_in(self, b: ModuleValues) -> RowPool {
        row_pool(
            b.ty(self.pool),
            self.places as int,
            (self.wide as int, self.first as int, self.many as int),
        )
    }

    /// What it reads.
    pub(crate) open spec fn arrays(self, b: ModuleValues) -> RowArrays {
        RowArrays { pool: (b.m)(self.pool), slots: (b.m)(self.slots), new: (b.m)(self.new) }
    }

    /// The note is true of a module with these values.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        let k = self.pool_in(b);
        &&& b.has(self.pool) && b.has(self.slots) && b.has(self.new) && b.has(self.value)
        &&& numbered(k, self.rows) && b.ty(self.value) == b.ty(self.pool)
        &&& b.ty(self.slots).shape == seq![self.rows]
        &&& b.ty(self.new) == numbers_for(k, self.rows, k.many)
        &&& stores_rows(k, self.rows, self.arrays(b), (b.m)(self.value))
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(StoredRowsNote::holds);
        reveal(ModuleValues::keep);
    }
}

} // verus!
