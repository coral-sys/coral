//! **What the packing of a row in codes says of its bytes** ([`CodedNote`]): which value has the
//! bytes of which numbers, for whoever holds a store of bytes against the contract's numbers; and
//! the same of numbers whose scales are kept as they are ([`CodesNote`]). The text is
//! [`crate::emit::coded_rows`], the proof `crate::proofs::coded_rows`.
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::proofs::coded_rows::{are_codes_of, packs, PackedRows};
use vstd::prelude::*;

verus! {

/// `code_bytes` has for each of the step's rows the bytes of its numbers `codes`, and `scale_bytes`
/// those of its scales `scales`, wherever all numbers of `row`, which the row was made of, are
/// known.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodedNote {
    /// The rounded numbers.
    pub codes: Val,
    /// The groups' scales.
    pub scales: Val,
    /// The row before it is turned or rounded.
    pub row: Val,
    /// A byte a code, in u8.
    pub code_bytes: Val,
    /// A byte a scale, in u8.
    pub scale_bytes: Val,
}

impl CodedNote {
    /// What the values mean.
    pub(crate) open spec fn rows(self, b: ModuleValues) -> PackedRows {
        PackedRows {
            codes: (b.m)(self.codes),
            scales: (b.m)(self.scales),
            row: (b.m)(self.row),
            code_bytes: (b.m)(self.code_bytes),
            scale_bytes: (b.m)(self.scale_bytes),
        }
    }

    /// The note is true of a module with these values.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        &&& b.has(self.codes) && b.has(self.scales) && b.has(self.row)
        &&& b.has(self.code_bytes) && b.has(self.scale_bytes)
        &&& b.ty(self.codes).shape.len() == 2 && b.ty(self.scales).shape.len() == 2
        &&& b.ty(self.scales).shape[0] == b.ty(self.codes).shape[0]
        &&& b.ty(self.code_bytes) == (Ty { element: Element::U8, shape: b.ty(self.codes).shape })
        &&& b.ty(self.scale_bytes) == (Ty { element: Element::U8, shape: b.ty(self.scales).shape })
        &&& packs(self.rows(b), b.ty(self.codes).shape[0] as int)
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(CodedNote::holds);
        reveal(ModuleValues::keep);
        assert(self.rows(now) == self.rows(was));
    }
}

/// `code_bytes` has the byte of each of the numbers `codes`, wherever that is known. Nothing marks
/// a row with a number that is none: the code of such a number is the byte of none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodesNote {
    /// The rounded numbers.
    pub codes: Val,
    /// A byte a code, in u8.
    pub code_bytes: Val,
}

impl CodesNote {
    /// The note is true of a module with these values.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        &&& b.has(self.codes) && b.has(self.code_bytes)
        &&& b.ty(self.code_bytes) == (Ty { element: Element::U8, shape: b.ty(self.codes).shape })
        &&& are_codes_of((b.m)(self.code_bytes), (b.m)(self.codes))
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(CodesNote::holds);
        reveal(ModuleValues::keep);
    }
}

} // verus!
