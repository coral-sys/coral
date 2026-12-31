//! **A port of a plan for batch tokens that reads the step before each batch token counts by a
//! store's own words** (`plan_back_ports_use_words`). This is checked once for each plan at open
//! (`check_backs`).
//!
//! Such a port has a key of group -3 and no pin. A layer's recurrent state is the case: a batch
//! token starts from what its request's last step left, if there was one. The kernel reads one word
//! for each batch token, 1 or 0. The names of the record have the step before exactly where the
//! request has one, so that word has to say the same. It does if it is the word `has` of a store
//! that the plan has, since the record check compared that word with what the store gave for the
//! record's own batch. So verified startup checks for each such port:
//!
//! - `Pin`: the port's contract pins no row. Otherwise the same term would be read at another row
//!   than the port's own.
//! - `Table`: its members are counted by the word `has` in a GPU's copy of a store's words, and by
//!   nothing else.
//! - `Upload`: that copy was uploaded before the unit. Until then it has the words of the record
//!   before.
//! - `Starts`: each batched request runs one step, so that batch token `t` belongs to batched
//!   request `t`, whose word the port reads.
//!
//! Which step that is, the batched request itself says (`BatchedRequest::before`), so the edge that
//! it stands on needs no check here.
//!
//! A store has a copy for each GPU that has its cells, and the port may read any of them: after its
//! own upload each has the same words. The plan verifier has checked that it is a copy on the
//! port's own GPU: a contract counts by words that its events read, on their launches' devices.
//!
//! Every port with that key is checked, whatever it counts by, so one that counts by another table
//! is refused and not passed over. A port that is pinned and has a key of group -3 reads the step
//! before a request's whole piece; the session's startup checks its tables
//! (`names::pieces_read_by_tables`).
use super::record_exits::index_form;
use super::record_open::kind_eq;
#[cfg(verus_keep_ghost)]
use super::{record_exits::picked_index, record_picks::PicksAt, record_states::StoreTableSet};
use super::record_states::{StoreCopies, StoreCopy, StoreTables};
use coral_plan_ir::data::{BindingData, ContractData, DeploymentData};
use coral_plan_units::key_forms::check_is_constant;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_units::key_forms::is_const,
};

verus! {

/// Why a port that reads the step before each batch token is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PreviousStepFault {
    /// The port's contract pins a row to count at, and its key does not.
    Pin,
    /// The port does not count its members by the word `has` of a store that the plan has.
    Table,
    /// The store's words are uploaded by the unit itself or after it.
    Upload,
    /// A batched request may run more than one step, and the port counts by batch tokens.
    Starts,
}

/// The refusal: which port, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RefusedPreviousStep {
    /// The unit.
    pub unit: usize,
    /// The port.
    pub port: usize,
    /// Why.
    pub why: PreviousStepFault,
}

/// The word `has` as `record_exits::picked_index` reads a table: entry `t` for batch token `t`.
/// That form does not read `entries`.
// verus-lint: allow(no-new-open-spec): three fields, which the names proof hands to `lemma_picked_word`
pub open spec fn has_word_as_picks(t: StoreTableSet) -> PicksAt {
    PicksAt { at: t.has, kind: t.has_kind, entries: 0 }
}

/// **Port `p` of unit `u`, whose contract is `k`, counts by the word `has` in the copy `c` of store
/// `t`'s words**, at its own row. That copy was uploaded before the unit, and each batched request
/// runs one step.
#[verifier::opaque]
pub open spec fn port_uses_has_word(
    k: ContractData,
    t: StoreTables,
    c: StoreCopy,
    u: int,
    p: int,
) -> bool {
    &&& p < k.inputs@.len() && k.inputs@[p].pin is None && k.inputs@[p].members.den()
        == picked_index(has_word_as_picks(c.at))
    &&& c.upload.0 < u && t.starts is None
}

/// A store that a plan has: its tables, and the copies of them.
pub ghost struct StoreNamed {
    /// The tables in the inbox.
    pub tables: StoreTables,
    /// The copies.
    pub copies: Seq<StoreCopy>,
}

/// The stores of a list, `None` where the plan does not have the store.
pub type StoresAt = Seq<Option<StoreNamed>>;

/// The two lists of a plan's places, joined into one.
// verus-lint: allow(no-new-open-spec): two lists side by side
pub open spec fn stores_at(
    recurrent_states: Seq<Option<StoreTables>>,
    copies: StoreCopies,
) -> StoresAt {
    Seq::new(
        recurrent_states.len(),
        |g: int|
            if recurrent_states[g] is Some {
                Some(StoreNamed { tables: recurrent_states[g]->0, copies: copies@[g] })
            } else {
                None
            },
    )
}

/// The plan has store `g`, and the store has a copy `c`.
// verus-lint: allow(no-new-open-spec): the bounds of two indices
pub open spec fn copy_named(s: StoresAt, g: int, c: int) -> bool {
    0 <= g < s.len() && s[g] is Some && 0 <= c < s[g]->0.copies.len()
}

/// Some copy of one of the plan's stores has the word that the port counts by.
#[verifier::opaque]
pub open spec fn some_copy_has_word(k: ContractData, s: StoresAt, u: int, p: int) -> bool {
    exists|g: int, c: int|
        copy_named(s, g, c) && #[trigger] port_uses_has_word(
            k,
            s[g]->0.tables,
            s[g]->0.copies[c],
            u,
            p,
        )
}

/// Every port of unit `u`, with contract `k` and binding `b`, that reads the step before a batch
/// token (a key of group -3 without a pin) counts by the words of a store that the plan has.
#[verifier::opaque]
pub open spec fn unit_back_ports_use_words(
    k: ContractData,
    b: BindingData,
    s: StoresAt,
    u: int,
) -> bool {
    forall|p: int|
        0 <= p < b.inputs@.len() && is_const((#[trigger] b.inputs@[p]).group.den(), -3)
            && b.inputs@[p].pin is None ==> some_copy_has_word(k, s, u, p)
}

/// **Every port of plan `q` that reads the step before a batch token counts by a store's words**
/// (`unit_back_ports_use_words`).
#[verifier::opaque]
pub open spec fn plan_back_ports_use_words(d: DeploymentData, q: int, s: StoresAt) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> unit_back_ports_use_words(
            d.contracts@[(#[trigger] d.plans@[q].units@[u]).contract.0 as int],
            d.plans@[q].units@[u].binding,
            s,
            u,
        )
}

/// Checks port `p` of unit `u` against the plan's stores. A refusal gives the cause found at the
/// copy whose word the port counts by, or `Table` where there is no such copy.
fn check_port(
    k: &ContractData,
    recurrent_states: &[Option<StoreTables>],
    copies: &StoreCopies,
    u: usize,
    p: usize,
) -> (r: Result<(), PreviousStepFault>)
    requires
        copies@.len() == recurrent_states@.len(),
    ensures
        r is Ok ==> some_copy_has_word(
            *k,
            stores_at(recurrent_states@, *copies),
            u as int,
            p as int,
        ),
{
    if p >= k.inputs.len() {
        return Err(PreviousStepFault::Table);
    }
    if k.inputs[p].pin.is_some() {
        return Err(PreviousStepFault::Pin);
    }
    let w = match index_form(&k.inputs[p].members, Some(0)) {
        Some(Some(w)) => w,
        _ => return Err(PreviousStepFault::Table),
    };
    let mut g: usize = 0;
    while g < recurrent_states.len()
        invariant
            g <= recurrent_states@.len() && copies@.len() == recurrent_states@.len(),
            p < k.inputs@.len() && k.inputs@[p as int].pin is None
                && k.inputs@[p as int].members.den() == picked_index(w),
        decreases recurrent_states@.len() - g,
    {
        if let Some(t) = &recurrent_states[g] {
            let ys = copies.row(g);
            let mut y: usize = 0;
            while y < ys.len()
                invariant
                    g < recurrent_states@.len() && copies@.len() == recurrent_states@.len()
                        && recurrent_states@[g as int] == Some(*t) && ys@ == copies@[g as int] && y
                        <= ys@.len(),
                    p < k.inputs@.len() && k.inputs@[p as int].pin is None
                        && k.inputs@[p as int].members.den() == picked_index(w),
                decreases ys@.len() - y,
            {
                let c = &ys[y].at;
                if w.at.buf == c.has.buf && w.at.at == c.has.at && kind_eq(w.kind, c.has_kind) {
                    if ys[y].upload.0 as usize >= u {
                        return Err(PreviousStepFault::Upload);
                    }
                    if t.starts.is_some() {
                        return Err(PreviousStepFault::Starts);
                    }
                    proof {
                        let s = stores_at(recurrent_states@, *copies);
                        assert(picked_index(w) == picked_index(has_word_as_picks(*c)));
                        reveal(some_copy_has_word);
                        assert(port_uses_has_word(
                            *k,
                            s[g as int]->0.tables,
                            s[g as int]->0.copies[y as int],
                            u as int,
                            p as int,
                        )) by {
                            reveal(port_uses_has_word);
                        }
                        assert(copy_named(s, g as int, y as int));
                    }
                    return Ok(());
                }
                y += 1;
            }
        }
        g += 1;
    }
    Err(PreviousStepFault::Table)
}

/// Decides `unit_back_ports_use_words`. A refusal names the first port at fault.
fn check_unit(
    k: &ContractData,
    b: &BindingData,
    recurrent_states: &[Option<StoreTables>],
    copies: &StoreCopies,
    u: usize,
) -> (r: Result<(), RefusedPreviousStep>)
    requires
        copies@.len() == recurrent_states@.len(),
    ensures
        r is Ok ==> unit_back_ports_use_words(
            *k,
            *b,
            stores_at(recurrent_states@, *copies),
            u as int,
        ),
{
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len() && copies@.len() == recurrent_states@.len(),
            forall|y: int|
                0 <= y < p && is_const((#[trigger] b.inputs@[y]).group.den(), -3)
                    && b.inputs@[y].pin is None ==> some_copy_has_word(
                    *k,
                    stores_at(recurrent_states@, *copies),
                    u as int,
                    y,
                ),
        decreases b.inputs@.len() - p,
    {
        if check_is_constant(&b.inputs[p].group, -3) && b.inputs[p].pin.is_none() {
            if let Err(why) = check_port(k, recurrent_states, copies, u, p) {
                return Err(RefusedPreviousStep { unit: u, port: p, why });
            }
        }
        p += 1;
    }
    proof {
        reveal(unit_back_ports_use_words);
    }
    Ok(())
}

/// Decides `plan_back_ports_use_words`. A refusal names the first port that reads the step before a
/// batch token in another way.
pub fn check_backs(
    d: &DeploymentData,
    q: usize,
    recurrent_states: &[Option<StoreTables>],
    copies: &StoreCopies,
) -> (r: Result<(), RefusedPreviousStep>)
    requires
        copies@.len() == recurrent_states@.len(),
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_back_ports_use_words(*d, q as int, stores_at(recurrent_states@, *copies)),
{
    let us = &d.plans[q].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *us == d.plans@[q as int].units,
            u <= us@.len() && copies@.len() == recurrent_states@.len(),
            forall|v: int|
                0 <= v < u ==> unit_back_ports_use_words(
                    d.contracts@[(#[trigger] us@[v]).contract.0 as int],
                    us@[v].binding,
                    stores_at(recurrent_states@, *copies),
                    v,
                ),
        decreases us@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let c = us[u].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        check_unit(&d.contracts[c as usize], &us[u].binding, recurrent_states, copies, u)?;
        u += 1;
    }
    proof {
        reveal(plan_back_ports_use_words);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "record_open_backs_tests.rs"]
mod tests;
