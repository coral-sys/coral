//! **What a catalog puts into the launches of a contract**: the digest of each ([`digested`]), and
//! the rank and device that the plan has for it (`put_on`). A proposal: a start holds the contract
//! that comes out, whole, against the one that its card declares, and refuses another. A
//! declaration's own digests are put in by a proved function (`declared`,
//! `plan/contract-builders/src/sorted.rs`), and rule `declaration-asks-no-proposer` keeps a
//! declaration from this file.
use crate::contract_data::*;
use crate::ids::BufferIxWire;
use std::collections::BTreeSet;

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

/// The launches `all` of the parts of a merged unit as one call of one program: the arguments of
/// all, one behind the other, each pointer once, where it stands first, and none into the buffers
/// `inside`, which only the program has. All else is the first one's, but that it has no digest:
/// that is the program's ([`digested`]). `None` where there is no launch.
pub fn as_one_launch(all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>) -> Option<LaunchWire> {
    let mut args: Vec<ArgWire> = vec![];
    for a in all.iter().flat_map(|l| &l.args) {
        let leaves = match a {
            ArgWire::Ptr { buffer, .. } => inside.contains(buffer) || args.contains(a),
            _ => false,
        };
        if !leaves {
            args.push(a.clone());
        }
    }
    Some(LaunchWire {
        digest: vec![],
        args,
        ..all.first()?.clone()
    })
}

/// Lets every pointer that a launch of `contract` moves by a parameter begin where it does with
/// that at 0. Gives the parameters that are gone: for a store of one place, whose kernel has the
/// place in its views and not in its launch.
pub fn at_the_first_place(contract: &mut ContractWire) -> BTreeSet<VarWire> {
    let launches = contract.events.iter_mut().flat_map(|e| &mut e.launches);
    let mut by = BTreeSet::new();
    for arg in launches.flat_map(|l| &mut l.args) {
        if let ArgWire::Ptr { offset, .. } = arg {
            by.extend(offset.linear.terms.drain(..).map(|t| t.1));
        }
    }
    by
}

/// Each launch of `contract` runs the code with this digest: of a merged unit, whose one launch had
/// none.
pub fn with_digest(contract: &mut ContractWire, digest: &[u8; 32]) {
    for launch in contract.events.iter_mut().flat_map(|e| &mut e.launches) {
        launch.digest = digest.to_vec();
    }
}
