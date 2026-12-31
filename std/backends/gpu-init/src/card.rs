//! **A card as the judge of its tables reads it** ([`KernelCard`]): the builds that its contracts
//! name, as their texts name them, and what is trusted of them because no file states it. The
//! builds are the constants of the generated tables themselves, which the contracts read too, so
//! nothing stands between what a contract was made of and what is judged.
use coral_plan_schema::binary::NamedBuilds;
use vstd::prelude::*;

verus! {

/// A build and the digest of its launch: its code, and all that a launch of it is made with but the
/// grid and the block.
pub type CardCode = (&'static str, [u8; 32]);

/// A constant of a build that no file of it states: the build, the constant and its value. A person
/// read it in the kernel's source, and it is trusted.
pub type TypedConst = (&'static str, &'static str, usize);

/// A build in a list that is not named after it: the list and the build. A person says that the one
/// belongs to the other, and it is trusted.
pub type ListedBuild = (&'static str, &'static str);

/// **A card**, as far as a start judges it.
#[derive(Clone, Copy)]
pub struct KernelCard {
    /// Of each kernel that a plan may run, the builds that its rows name.
    pub builds: &'static [&'static [NamedBuilds]],
    /// The digest that a launch of each build has in a contract.
    pub codes: &'static [CardCode],
    /// See [`TypedConst`]. Trusted.
    pub typed: &'static [TypedConst],
    /// The collectives, whose builds are no files of ours. Trusted.
    pub collectives: &'static [CardCode],
    /// See [`ListedBuild`]. Trusted.
    pub listed: &'static [ListedBuild],
}

} // verus!
