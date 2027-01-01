//! **How a text's entries lie over parts**: runs of them are dealt to the parts in turn, and in the
//! long row the places of one part stand behind those of the part before it. An entry has one place
//! there, and a place one entry.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// How the entries of a text lie: runs of `each`, dealt to `parts` parts in turn, `runs` to each.
/// In the long row the places of one part stand behind those of the part before it.
pub ghost struct Dealt {
    /// The entries of a run.
    pub each: nat,
    /// The parts.
    pub parts: nat,
    /// The runs of one part.
    pub runs: nat,
}

impl Dealt {
    /// There are parts, and a run is not empty.
    // verus-lint: allow(no-new-open-spec): the layout of the long row
    pub open spec fn wf(self) -> bool {
        self.each >= 1 && self.parts >= 1
    }

    /// The places of one part.
    // verus-lint: allow(no-new-open-spec): the layout of the long row
    pub open spec fn wide(self) -> nat {
        self.runs * self.each
    }

    /// The places of the long row.
    // verus-lint: allow(no-new-open-spec): the layout of the long row
    pub open spec fn long(self) -> nat {
        self.parts * self.wide()
    }

    /// The entry of place `j` of part `d`.
    // verus-lint: allow(no-new-open-spec): the layout of the long row
    pub open spec fn entry_of(self, d: int, j: int) -> int {
        (j / self.each as int * self.parts + d) * self.each + j % self.each as int
    }

    /// The entry of place `x` of the long row.
    // verus-lint: allow(no-new-open-spec): the layout of the long row
    pub open spec fn entry(self, x: int) -> int {
        self.entry_of(x / self.wide() as int, x % self.wide() as int)
    }

    /// The part of an entry.
    pub(crate) open spec fn part(self, e: int) -> int {
        (e / self.each as int) % self.parts as int
    }

    /// Its place there.
    pub(crate) open spec fn place(self, e: int) -> int {
        e / self.each as int / self.parts as int * self.each + e % self.each as int
    }

    /// Its place in the long row.
    pub(crate) open spec fn flat(self, e: int) -> int {
        self.part(e) * self.wide() + self.place(e)
    }

    /// An entry has one place in the long row.
    pub(crate) proof fn lemma_flat(self, e: int)
        requires
            self.wf(),
            0 <= e < (self.runs * self.parts) * self.each,
        ensures
            0 <= self.part(e) < self.parts,
            0 <= self.place(e) < self.wide(),
            0 <= self.flat(e) < self.long(),
            self.flat(e) / self.wide() as int == self.part(e),
            self.flat(e) % self.wide() as int == self.place(e),
            self.entry(self.flat(e)) == e,
    {
        let (each, parts) = (self.each, self.parts);
        lemma_cell_of(e, each, self.runs * parts);
        let (b, r) = (e / each as int, e % each as int);
        lemma_cell_of(b, parts, self.runs);
        let (a, d) = (b / parts as int, b % parts as int);
        lemma_cell(a, each, r, self.runs);
        lemma_cell(d, self.wide(), self.place(e), parts);
    }

    /// A place of the long row has one entry.
    pub(crate) proof fn lemma_entry(self, x: int)
        requires
            self.wf(),
            0 <= x < self.long(),
        ensures
            0 <= x / self.wide() as int,
            x / (self.wide() as int) < self.parts,
            0 <= self.entry(x) < (self.runs * self.parts) * self.each,
            self.part(self.entry(x)) == x / self.wide() as int,
            self.flat(self.entry(x)) == x,
    {
        let (each, parts, wide) = (self.each, self.parts, self.wide());
        if wide == 0 {
            lemma_mul_basics(parts as int);
        }
        lemma_cell_of(x, wide, parts);
        let (d, j) = (x / wide as int, x % wide as int);
        lemma_cell_of(j, each, self.runs);
        let (a, r) = (j / each as int, j % each as int);
        lemma_cell(a, parts, d, self.runs);
        lemma_cell(cell(a, parts, d), each, r, self.runs * parts);
    }
}

} // verus!
