//! **The note of an operator of a request's last rows** ([`OfLinesNote`]): which value is which
//! operator of runs of the numbers that a read has of each row, as DeepSeek-V4's entry of a block
//! is of the raw rows' values and gates.
//!
//! Its operands are lists and no values of the module: the text has the rows at places, with a
//! mark for each place, and an operator speaks of the rows alone. That the text's numbers stand as
//! these lists is shown in [`super::read_lines`]; that a contract's operands are them, too.
use super::last_rows::LastRowsNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use vstd::prelude::*;

verus! {

/// `value` is the operator of so many lists of rows of f32: list `a` has of each row that `read`
/// reads the numbers of run `runs[a]`, its first and how many. It has a row for each that `read`
/// reads for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OfLinesNote {
    /// The operator.
    pub of: ProvedOperator,
    /// Its words.
    pub words: Vec<u64>,
    /// The read.
    pub read: LastRowsNote,
    /// Where in a line the numbers of each operand begin, and how many they are.
    pub runs: Vec<(u64, u64)>,
    /// The value.
    pub value: Val,
}

/// The lists to row `k` of the text.
pub(crate) open spec fn asked_runs(
    read: LastRowsNote,
    b: ModuleValues,
    runs: Seq<(u64, u64)>,
) -> Seq<OperandMeaning> {
    Seq::new(
        runs.len(),
        |a: int|
            OperandMeaning::List(
                Element::F32,
                read.asked_run(b, (runs[a].0 as int, runs[a].1 as int), Element::F32),
            ),
    )
}

/// The lists to item `i` of the step.
pub(crate) open spec fn item_runs(
    read: LastRowsNote,
    b: ModuleValues,
    runs: Seq<(u64, u64)>,
) -> Seq<OperandMeaning> {
    Seq::new(
        runs.len(),
        |a: int|
            OperandMeaning::List(
                Element::F32,
                read.run_of(b, (runs[a].0 as int, runs[a].1 as int), Element::F32),
            ),
    )
}

impl OfLinesNote {
    /// The note is true of a module with these values.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        &&& self.read.holds(b) && b.has(self.value)
        &&& self.of.lowers(
            attr_words(self.words@),
            self.read.asked as int,
            asked_runs(self.read, b, self.runs@),
            (b.m)(self.value),
        )
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        let (n, runs) = (self.read, self.runs@);
        reveal(OfLinesNote::holds);
        reveal(ModuleValues::keep);
        assert(n.calls(now) =~= n.calls(was));
        let (x, y) = (asked_runs(n, now, runs), asked_runs(n, was, runs));
        assert forall|a: int| 0 <= a < runs.len() implies #[trigger] x[a] == y[a] by {
            let run = (runs[a].0 as int, runs[a].1 as int);
            assert(n.run_of(now, run, Element::F32) =~= n.run_of(was, run, Element::F32)) by {
                reveal(LastRowsNote::row_known);
            }
            assert(n.asked_run(now, run, Element::F32) =~= n.asked_run(was, run, Element::F32));
        }
        assert(x =~= y);
    }
}

} // verus!
