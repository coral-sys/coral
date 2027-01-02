//! **A contract whose first launches run once a step, as two** ([`half_declared`]).
//! `coral_plan_schema::once` cuts it, in plain code, and only proposes: of its answer the facts of
//! each event are taken, and nothing else. The halves themselves are made here, by moving the
//! text's own events ([`same`]). Then two questions are asked of the facts: is all asked that the
//! text asks ([`asked`]), and does no half leave what nobody left ([`left`])? A proposal with
//! another answer is refused.
pub mod asked;
pub mod left;
pub mod roles;
pub mod same;
#[cfg(verus_keep_ghost)]
use crate::sorted::in_order;
use crate::sorted::{sorted, EventSwaps};
use crate::wire::contract_with;
#[cfg(verus_keep_ghost)]
use crate::wire::contract_digested;
use asked::asked_ok;
#[cfg(verus_keep_ghost)]
use asked::all_asked;
use coral_plan_ir::data::*;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::contract_data::{ContractWire, ViewWire};
use coral_plan_schema::declared::OwnReadWire;
use coral_plan_verifier::from_wire::contract_of;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::from_wire::same_contract;
use left::left_ok;
#[cfg(verus_keep_ghost)]
use left::leaves_as_said;
use roles::roles_of;
#[cfg(verus_keep_ghost)]
use roles::roles_right;
use same::{builds_of, digests_of, halves_of, masked_of, names_of};
#[cfg(verus_keep_ghost)]
use same::{halved, its_digests, its_names, its_part, keeps};
use vstd::prelude::*;

verus! {

/// What an event of the text asks and leaves.
pub struct EventFacts {
    /// Before its launches.
    pub int_pre: Vec<AssertData>,
    /// Behind them.
    pub int_post: Vec<AssertData>,
}

/// **`first` and `rest` are `whole`, cut behind its first `n` events**: the text's own events
/// (`halved`), all asked that it asks (`all_asked`), and nothing left that nobody left
/// (`leaves_as_said`). `text` has the facts of the whole.
pub closed spec fn is_cut(
    whole: ContractData,
    n: int,
    text: Seq<EventFacts>,
    first: ContractData,
    rest: ContractData,
) -> bool {
    &&& halved(whole, n, text, first, rest)
    &&& all_asked(text, first.events@, rest.events@)
    &&& leaves_as_said(text, first.events@, rest.events@)
}

/// A contract with what stands beside it in a declaration.
pub struct ContractRow {
    /// The contract.
    pub contract: ContractWire,
    /// The build of each launch, in their order.
    pub builds: Vec<&'static str>,
    /// The cells that a launch loads and that count for nothing.
    pub masked: Vec<ViewWire>,
    /// The reads of its own scratch that the text names.
    pub own_reads: Vec<OwnReadWire>,
    /// What each buffer is for, by its number.
    pub uses: Vec<BinaryUse>,
}

/// **`out` is a half of what a card declares of the text `w`**, whose first `n` events run once a
/// step: those alone, or the rest. Its lists are in one order, each launch has the digest that
/// stands for it in `digests`, and its build; a masked view is in a half that reads its buffer, or
/// in the rest; each named read is in the half that has its event, by its number there
/// (`its_names`); and what a first launch writes is no scratch any more (`roles_right`).
pub closed spec fn declares_half(
    w: ContractRow,
    n: int,
    digests: Seq<[u8; 32]>,
    alone: bool,
    out: ContractRow,
) -> bool {
    exists|
        a: ContractData,
        whole: ContractData,
        text: Seq<EventFacts>,
        first: ContractData,
        rest: ContractData,
        own: Seq<[u8; 32]>,
    |
        {
            &&& same_contract(w.contract, a)
            &&& #[trigger] in_order(a, whole)
            &&& #[trigger] is_cut(whole, n, text, first, rest)
            &&& #[trigger] its_digests(first.events@, digests, alone, own)
            &&& contract_digested(out.contract, one_of(alone, first, rest), own)
            &&& out.builds@ == its_part(first.events@, w.builds@, alone)
            &&& forall|v: ViewWire| #[trigger]
                out.masked@.contains(v) <==> w.masked@.contains(v) && keeps(first, rest, alone, v)
            &&& out.own_reads@ == its_names(w.own_reads@, n as u64, alone)
            &&& roles_right(first, rest, w.uses@, alone, out.uses@)
        }
}

/// The half that is asked.
spec fn one_of(alone: bool, first: ContractData, rest: ContractData) -> ContractData {
    if alone {
        first
    } else {
        rest
    }
}

/// The half of the text `w` that is asked: its first `once` events `alone`, or the rest. `first`
/// and `rest` are the proposal, of which the facts are taken.
///
/// # Errors
///
/// A proposal that is no cut of this contract behind its first `once` events, first launches that
/// write something else than scratch, and as [`crate::sorted::declared`].
pub fn half_declared(
    w: ContractRow,
    by: &Vec<EventSwaps>,
    digests: &Vec<[u8; 32]>,
    once: usize,
    proposed: (ContractWire, ContractWire),
    alone: bool,
) -> (r: Result<ContractRow, &'static str>)
    ensures
        r matches Ok(out) ==> declares_half(w, once as int, digests@, alone, out),
{
    let ContractRow { contract, builds, masked, own_reads, uses } = w;
    let a = contract_of(contract);
    let whole = sorted(a, by)?;
    let ghost all = whole;
    let (first, rest) = proposed;
    let (text, first, rest) = match halves_of(whole, once, contract_of(first), contract_of(rest)) {
        Some(made) => made,
        None => return Err("a cut contract has not the events of its text"),
    };
    if !asked_ok(&text, &first.events, &rest.events) {
        return Err("a contract that is cut in two asks less than its text");
    }
    if !left_ok(&text, &first.events, &rest.events) {
        return Err("a half of a contract leaves a fact that its text does not leave");
    }
    let (own, own_builds) = match (
        digests_of(&first.events, digests, alone),
        builds_of(&first.events, &builds, alone),
    ) {
        (Some(own), Some(own_builds)) => (own, own_builds),
        _ => return Err("a contract has one digest and one build for each launch"),
    };
    let own_uses = match roles_of(&first, &rest, uses, alone) {
        Some(own_uses) => own_uses,
        None => return Err("a launch that runs once a step writes scratch of its contract alone"),
    };
    let own_masked = masked_of(masked, &first, &rest, alone);
    let own_names = names_of(own_reads, once as u64, alone);
    let ghost (one, two) = (first, rest);
    let half = if alone {
        first
    } else {
        rest
    };
    match contract_with(half, &own) {
        Some(contract) => {
            assert(is_cut(all, once as int, text@, one, two));
            assert(in_order(a, all) && its_digests(one.events@, digests@, alone, own@));
            Ok(
                ContractRow {
                    contract,
                    builds: own_builds,
                    masked: own_masked,
                    own_reads: own_names,
                    uses: own_uses,
                },
            )
        },
        None => Err(
            "a half of a contract has one digest for each launch, and no fact about a stored value",
        ),
    }
}

} // verus!
