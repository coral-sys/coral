//! **What a catalog puts into the launches of a contract**: the digest of each ([`digested`]), and
//! the rank and device that the plan has for it (`put_on`). A proposal: a start holds the contract
//! that comes out, whole, against the one that its card declares, and refuses another. A
//! declaration's own digests are put in by a proved function (`declared`,
//! `plan/contract-builders/src/sorted.rs`), and rule `declaration-asks-no-proposer` keeps a
//! declaration from this file.
use crate::contract_data::*;

/// Puts `launch` on the rank and the device that `card` has for its rank; `None` if that has none.
pub(crate) fn put_on(
    launch: &mut LaunchWire,
    card: impl FnOnce(u64) -> Option<(u64, u64)>,
) -> Option<()> {
    (launch.rank, launch.device) = card(launch.rank)?;
    Some(())
}

/// `contract` with the launch digest of each of `builds` put in and every other number its own.
/// `builds` names the build of each launch, in the order of the events and of the launches in each.
/// `None` where a build has no digest, or where there is not one build a launch.
pub fn digested(
    mut contract: ContractWire,
    builds: &[&str],
    digest_of: fn(&str) -> Option<[u8; 32]>,
) -> Option<ContractWire> {
    let mut builds = builds.iter();
    for launch in contract.events.iter_mut().flat_map(|e| &mut e.launches) {
        launch.digest = digest_of(builds.next()?)?.to_vec();
    }
    builds.next().is_none().then_some(contract)
}
