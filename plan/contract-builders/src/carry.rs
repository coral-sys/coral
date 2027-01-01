//! The value that an item goes on from: that of the item before it, or one that stood in memory.
use crate::boxes::*;
use crate::contract::*;
use crate::num::*;
use crate::said::*;
use coral_spec::execution::memory::*;
use coral_plan_analysis::copies::copy_affine;
use coral_plan_ir::data::*;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

/// The item: the first coordinate of a port or an output.
pub fn item() -> (r: Coord)
    ensures
        r.place == 0,
{
    Coord { place: 0 }
}

/// The coordinate that a view pins, behind the item, the member and the element.
pub fn pinned() -> (r: Coord)
    ensures
        r.place == 3,
{
    Coord { place: 3 }
}

impl Builder {
    /// **What an item goes on from: where `cont` is 0 or more, the value of the NEXT node of the
    /// text in the item before; else the port `port`.**
    pub fn carry<N: IntoNum>(&mut self, port: ValueRef, cont: N) -> (r: ValueRef)
        ensures
            final(self).ok() ==> old(self).ok() && r == ValueRef::Carried(
                old(self).said().carries.len() as u64,
            ),
            final(self).ok() ==> exists|init: u64, a: Affine|
                port == ValueRef::Port(init) && #[trigger] stands_for(cont, a) && final(self).said()
                    == #[trigger] with_carried(old(self).said(), init, a),
    {
        let ghost s = self.said();
        let ghost given = cont;
        proof {
            events_counted(self.contract);
        }
        let body = self.contract.body.len() as u64;
        let cont = self.number(num_of(cont));
        match port {
            ValueRef::Port(init) => {
                let at = self.carries.len() as u64;
                let one = OperandData::Carry { init, body, cont };
                self.carries.push(one);
                proof {
                    if self.ok() {
                        assert(operands_den(self.carries@) =~= operands_den(
                            old(self).carries@,
                        ).push(one.den()));
                        assert(stands_for(given, cont.den()));
                        assert(self.said() == with_carried(s, init, cont.den()));
                    }
                }
                ValueRef::Carried(at)
            },
            _ => {
                self.refuse("an item goes on from a port, or from the item before");
                ValueRef::Refused
            },
        }
    }
}

/// Operand `n` of those kept.
pub(crate) fn operand(all: &Vec<OperandData>, n: u64) -> (r: Option<OperandData>)
    ensures
        r matches Some(o) ==> n < all@.len() && o.den() == all@[n as int].den(),
{
    if n as usize as u64 != n || n as usize >= all.len() {
        return None;
    }
    match &all[n as usize] {
        OperandData::Carry { init, body, cont } => Some(
            OperandData::Carry { init: *init, body: *body, cont: copy_affine(cont) },
        ),
        _ => None,
    }
}

/// Every operand that takes a value of another item names a node of the contract.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn carries_end(c: ContractData) -> bool {
    forall|i: int, k: int|
        0 <= i < c.body@.len() && 0 <= k < c.body@[i].args@.len() ==> carried_below(
            #[trigger] c.body@[i].args@[k],
            c.body@.len(),
        )
}

/// A carried or an extended operand names a node below `n`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn carried_below(o: OperandData, n: nat) -> bool {
    match o {
        OperandData::Carry { body, .. } => body < n,
        OperandData::Extended { body, .. } => body < n,
        OperandData::Input(_) | OperandData::Body(_) => true,
    }
}

/// Why an extended operand has no node to take its further members from.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub(crate) const EXTENDS_BY_NONE: &'static str =
    "an operand goes on after its port with a node that is not there";

/// Why a carried or an extended operand has no node to take a value from.
pub(crate) fn refuses(c: &ContractData) -> (r: Option<WhyNot>)
    ensures
        r is None ==> carries_end(*c),
{
    for i in 0..c.body.len()
        invariant
            forall|j: int, k: int|
                0 <= j < i && 0 <= k < c.body@[j].args@.len() ==> carried_below(
                    #[trigger] c.body@[j].args@[k],
                    c.body@.len(),
                ),
    {
        for k in 0..c.body[i].args.len()
            invariant
                i < c.body@.len(),
                forall|l: int|
                    0 <= l < k ==> carried_below(
                        #[trigger] c.body@[i as int].args@[l],
                        c.body@.len(),
                    ),
        {
            if let OperandData::Carry { body, .. } = &c.body[i].args[k] {
                if *body >= c.body.len() as u64 {
                    return Some(
                        "an item goes on from the next node of the text, and there is none",
                    );
                }
            }
            if let OperandData::Extended { body, .. } = &c.body[i].args[k] {
                if *body >= c.body.len() as u64 {
                    return Some(EXTENDS_BY_NONE);
                }
            }
        }
    }
    None
}

} // verus!
#[cfg(test)]
#[path = "carry_tests.rs"]
mod tests;
