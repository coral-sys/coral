//! What the check reads of a contract, that of one launch: the pointers of the launch, and how many
//! items it may have. A contract that says neither in plain terms is refused.
use crate::compose::dense::rows::is_always;
use crate::compose::ranges::most_said;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{unit::launch_of, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::{points_to, ArrayIn};
use coral_plan_schema::data::{
    ArgWire, AssertWire, ContractWire, LaunchWire, LinearWire, RegisteredSpecWire,
};
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{eval_linear, Args, BufferId, Point};
use vstd::prelude::*;

verus! {

/// Why a part of the check says no.
pub type No = &'static str;

/// Why a node is refused whose pinned kernel is not one of which something is believed
/// (`crate::calls::believed::is_listed`): the statements about kernels say nothing of it.
pub(crate) const UNLISTED: No = "a pinned kernel that is not listed";

/// What the check reads of a contract.
#[derive(Clone, Copy)]
pub(crate) struct Asked<'a> {
    /// The contract.
    pub contract: &'a ContractWire,
    /// Its launch.
    pub launch: &'a LaunchWire,
    /// What the launch is asked of whole numbers.
    pub facts: &'a Vec<AssertWire>,
    /// The plan's table of codecs.
    pub codecs: &'a Vec<RegisteredSpecWire>,
    /// Its table of operators.
    pub ops: &'a [RegisteredSpecWire],
}

/// The plan's two tables, of the codecs and of the operators.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) type Tables = (Seq<RegisteredSpecWire>, Seq<RegisteredSpecWire>);

/// The sum is this number, whatever the launch.
pub(crate) fn is_number(l: &LinearWire, n: i64) -> (r: bool)
    ensures
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(*l)) == Some(n as int),
{
    is_always(l, n)
}

/// The array of elements `e` that begins at this byte of this buffer.
pub(crate) open spec fn array_at(buffer: BufferIxWire, first: i64, e: Element) -> ArrayIn {
    ArrayIn { buffer: BufferId(buffer.0 as nat), start: first as int, element: e }
}

impl Asked<'_> {
    /// The plan's tables.
    pub(crate) open spec fn tables(self) -> Tables {
        (self.codecs@, self.ops@)
    }

    /// The launch and the facts are those of the contract's first event.
    pub(crate) open spec fn right(self) -> bool {
        let events = self.contract.events@;
        &&& events.len() > 0 && events[0].launches@.len() > 0
        &&& *self.launch == events[0].launches@[0] && *self.facts == events[0].int_pre
    }

    /// They are what the contract that the data denotes has.
    pub(crate) proof fn lemma_reads(self)
        requires
            self.right(),
        ensures
            ({
                let k = read_contract(*self.contract);
                &&& launch_of(k) == read_launch(*self.launch)
                &&& k.events[0].int_pre == read_asserts(self.facts@)
                &&& k.items == read_affine(self.contract.items)
            }),
    {
        reveal(read_contract);
        reveal(read_event);
    }

    /// The buffer and the byte that pointer `slot` of the launch is to, in every launch.
    pub(crate) fn pointer(&self, slot: u32) -> (r: Result<(BufferIxWire, i64), No>)
        ensures
            r matches Ok(to) ==> forall|e: Element| #[trigger]
                points_to(read_launch(*self.launch), slot as int, array_at(to.0, to.1, e)),
    {
        let other = "an argument that is no pointer to a fixed byte";
        let at = slot as usize;
        if at >= self.launch.args.len() {
            return Err(other);
        }
        match &self.launch.args[at] {
            ArgWire::Ptr { buffer, offset } => {
                let l = &offset.linear;
                if !offset.words.is_empty() || !l.terms.is_empty() || !l.stride_terms.is_empty() {
                    return Err(other);
                }
                proof {
                    reveal(points_to);
                    reveal(read_launch);
                    reveal(read_arg);
                    assert(read_launch(*self.launch).slots[at as int] == read_arg(
                        self.launch.args@[at as int],
                    ));
                }
                Ok((*buffer, l.constant))
            },
            _ => Err(other),
        }
    }

    /// The most items that a launch has.
    pub(crate) fn most_items(&self) -> (r: Result<u64, No>)
        ensures
            r matches Ok(most) ==> self.contract.items.words@.len() == 0 && at_most(
                read_asserts(self.facts@),
                read_linear(self.contract.items.linear),
                most as int,
            ),
    {
        let items = &self.contract.items;
        if !items.words.is_empty() {
            return Err("a number of items that stands in a table");
        }
        match most_said(self.facts, &items.linear) {
            Some(most) if most >= 0 => Ok(most as u64),
            _ => Err("a contract that does not say how many items a launch may have"),
        }
    }
}

} // verus!
