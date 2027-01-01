//! **No index word is of a buffer** ([`NoWord`]): nowhere in a contract, be it in an argument, a
//! guard, the place of a cell, a fact, a count or a carried operand, does a sum load a word of it.
//! So all that is told of the buffer stands in the cells of the views.
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// What may load index words.
pub(super) trait NoWord: Sized {
    /// No word in it is of buffer `b`.
    spec fn no_word(&self, b: u64) -> bool;

    /// Whether `NoWord::no_word` holds.
    fn check_no_word(&self, b: u64) -> (r: bool)
        ensures
            r ==> self.no_word(b),
    ;
}

impl<T: NoWord> NoWord for Vec<T> {
    closed spec fn no_word(&self, b: u64) -> bool {
        forall|i: int| 0 <= i < self@.len() ==> (#[trigger] self@[i]).no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        let mut i: usize = 0;
        while i < self.len()
            invariant
                i <= self@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self@[j]).no_word(b),
            decreases self@.len() - i,
        {
            if !self[i].check_no_word(b) {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl<T: NoWord> NoWord for Option<T> {
    closed spec fn no_word(&self, b: u64) -> bool {
        self matches Some(x) ==> x.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        match self {
            Some(x) => x.check_no_word(b),
            None => true,
        }
    }
}

impl NoWord for (i64, WordData) {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.1.buffer.0 != b
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.1.buffer.0 != b
    }
}

impl NoWord for AffineData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.words.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.words.check_no_word(b)
    }
}

impl NoWord for CellData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.offset.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.offset.check_no_word(b)
    }
}

impl NoWord for ViewData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.guards.no_word(b) && self.cells.no_word(b) && self.write_units.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.guards.check_no_word(b) && self.cells.check_no_word(b)
            && self.write_units.check_no_word(b)
    }
}

impl NoWord for PinData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.guards.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.guards.check_no_word(b)
    }
}

impl NoWord for TargetData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.group.no_word(b) && self.index.no_word(b) && self.element.no_word(b)
            && self.pin.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.group.check_no_word(b) && self.index.check_no_word(b) && self.element.check_no_word(b)
            && self.pin.check_no_word(b)
    }
}

impl NoWord for FamilyData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.guards.no_word(b) && self.value.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.guards.check_no_word(b) && self.value.check_no_word(b)
    }
}

impl NoWord for AssertData {
    closed spec fn no_word(&self, b: u64) -> bool {
        match self {
            AssertData::Stores { view, target } => view.no_word(b) && target.no_word(b),
            AssertData::AllHold { rank: _, bounds: _, guards, conclusion: value } => guards.no_word(
                b,
            ) && value.no_word(b),
            AssertData::Distinct { rank: _, bounds: _, guards, value } => guards.no_word(b)
                && value.no_word(b),
            AssertData::Apart { left, right } => left.no_word(b) && right.no_word(b),
        }
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        match self {
            AssertData::Stores { view, target } => view.check_no_word(b) && target.check_no_word(b),
            AssertData::AllHold {
                rank: _,
                bounds: _,
                guards,
                conclusion: value,
            } => guards.check_no_word(b) && value.check_no_word(b),
            AssertData::Distinct { rank: _, bounds: _, guards, value } => guards.check_no_word(b)
                && value.check_no_word(b),
            AssertData::Apart { left, right } => left.check_no_word(b) && right.check_no_word(b),
        }
    }
}

impl NoWord for ArgData {
    closed spec fn no_word(&self, b: u64) -> bool {
        match self {
            ArgData::Ptr { buffer: _, offset: value } => value.no_word(b),
            ArgData::Scalar { value, width: _ } => value.no_word(b),
            ArgData::Null => true,
        }
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        match self {
            ArgData::Ptr { buffer: _, offset: value } => value.check_no_word(b),
            ArgData::Scalar { value, width: _ } => value.check_no_word(b),
            ArgData::Null => true,
        }
    }
}

impl NoWord for LaunchData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.grid.no_word(b) && self.block.no_word(b) && self.args.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        NoWord::check_no_word(&self.grid, b) && NoWord::check_no_word(&self.block, b)
            && NoWord::check_no_word(&self.args, b)
    }
}

impl NoWord for EventData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.launches.no_word(b) && self.reads.no_word(b) && self.writes.no_word(b)
            && self.int_pre.no_word(b) && self.int_post.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.launches.check_no_word(b) && self.reads.check_no_word(b) && self.writes.check_no_word(
            b,
        ) && self.int_pre.check_no_word(b) && self.int_post.check_no_word(b)
    }
}

impl NoWord for OperandData {
    closed spec fn no_word(&self, b: u64) -> bool {
        match self {
            OperandData::Carry { init: _, body: _, cont } => cont.no_word(b),
            OperandData::Extended { init: _, body: _, count, own } => count.no_word(b)
                && own.last.no_word(b),
            OperandData::Input(_) => true,
            OperandData::Body(_) => true,
        }
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        match self {
            OperandData::Carry { init: _, body: _, cont } => cont.check_no_word(b),
            OperandData::Extended { init: _, body: _, count, own } => count.check_no_word(b)
                && own.last.check_no_word(b),
            OperandData::Input(_) => true,
            OperandData::Body(_) => true,
        }
    }
}

impl NoWord for PortData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.view.no_word(b) && self.members.no_word(b) && self.zero.no_word(b) && self.pin.no_word(
            b,
        )
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.view.check_no_word(b) && self.members.check_no_word(b) && self.zero.check_no_word(b)
            && self.pin.check_no_word(b)
    }
}

impl NoWord for BodyNodeData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.args.no_word(b) && self.len.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.args.check_no_word(b) && self.len.check_no_word(b)
    }
}

impl NoWord for OutputData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.view.no_word(b) && self.source.no_word(b) && self.live.no_word(b) && self.pin.no_word(
            b,
        )
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.view.check_no_word(b) && self.source.check_no_word(b) && self.live.check_no_word(b)
            && self.pin.check_no_word(b)
    }
}

/// The whole contract.
impl NoWord for ContractData {
    closed spec fn no_word(&self, b: u64) -> bool {
        self.events.no_word(b) && self.items.no_word(b) && self.inputs.no_word(b)
            && self.body.no_word(b) && self.outputs.no_word(b)
    }

    fn check_no_word(&self, b: u64) -> (r: bool) {
        self.events.check_no_word(b) && self.items.check_no_word(b) && self.inputs.check_no_word(b)
            && self.body.check_no_word(b) && self.outputs.check_no_word(b)
    }
}

} // verus!
