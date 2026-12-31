//! **What a served target gives the generic startup** ([`ServedTarget`]): which files it opens,
//! pinned, and its devices, each ready to open. It names no model, operator or decode rule: the
//! root picks those beside it.
use super::backend::Backend;
use super::open::BackendOpener;
use super::pinned::NamedBytes;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use vstd::prelude::*;

pub use refused::TargetRefused;

/// Why a target refused, in a module of its own for its accessors' missing docs.
mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::plugin::open::UnclosedDevice;
    use vstd::prelude::*;

    verus! {

/// Why a target refused. Words are the target's own.
#[derive(Debug)]
pub enum TargetRefused {
    /// A group of files is missing, unknown, given twice, or not the pinned one.
    Files {
        /// Its name.
        group: String,
        /// What is wrong.
        why: String,
        /// The first device that was open and did not come to rest. `None`: none was open, as
        /// when files are checked before any device is asked for, or each was closed.
        held: Option<UnclosedDevice>,
    },
    /// A device or its library did not open.
    Device {
        /// The device's words.
        why: String,
        /// The first device that was open and did not come to rest. `None`: none was open, or each
        /// was closed.
        held: Option<UnclosedDevice>,
    },
}

} // verus!
}

verus! {

/// The files of one name: a group with one pin, or files that a pinned group names.
pub type NamedGroup = (String, Vec<NamedBytes>);

/// A group's name and its digest.
pub type NamedDigest = (String, [u8; 32]);

/// **One kind of device with the files it opens.** The value holds the pins, so checked code that
/// builds it says which.
pub trait ServedTarget: Sized {
    /// The handle.
    type B: Backend<Comm = Self::Comm> + Send + 'static;

    /// The token of a joined communicator.
    type Comm: Send + 'static;

    /// One device, ready to open.
    type Opener: BackendOpener<B = Self::B, Join = Self::Join> + Send + 'static;

    /// What its join needs.
    type Join: Send + 'static;

    /// The files, as `check` took them.
    type Files;

    /// The pin of the group named `name`, for a deployment on `devices` devices. The target decides
    /// it, and which groups have one: several devices may need a group that a single one has no use
    /// for.
    spec fn pin(&self, name: Seq<char>, devices: nat) -> Option<[u8; 32]>;

    /// `f` are files that this target's pins for `devices` devices name, none left out. The meaning
    /// is the target's own definition, as for [`ServedTarget::opens`], [`ServedTarget::holds`] and
    /// the opener's [`BackendOpener::files_in`]: a definition that is always `true` promises
    /// nothing.
    spec fn checked(&self, f: &Self::Files, devices: nat) -> bool;

    /// `o` opens a device with those of `f` that this definition names. The target documents which
    /// files it leaves out.
    spec fn opens(&self, f: &Self::Files, o: &Self::Opener) -> bool;

    /// Plan `d` suits the files `f`: what the target itself asks of a plan beyond what the plan
    /// verifier shows, such as a limit of its kernels that no contract states. It is the target's
    /// own definition, as [`ServedTarget::checked`] is: one that is always `true` promises nothing.
    spec fn suits(&self, f: &Self::Files, d: &DeploymentData) -> bool;

    /// `b` holds the code that launch `l` names. This is the target's word: nothing here ties it to
    /// the handle's view.
    spec fn holds(b: &Self::B, l: LaunchData) -> bool;

    /// Checks that it opens the devices of ordinals `at`, then every file against the pins for as
    /// many devices. Startup calls it first, before it reads a weight. A group that these devices
    /// have no use for is refused, as an unknown one is. The returned digests are the pins, one for
    /// each pinned group; that the files have them is what `checked` says.
    fn check(&self, given: Vec<NamedGroup>, at: &[u32]) -> (r: Result<
        (Self::Files, Vec<NamedDigest>),
        TargetRefused,
    >)
        ensures
            r matches Ok(x) ==> self.checked(&x.0, at@.len()),
            r matches Ok(x) ==> forall|i: int|
                0 <= i < x.1@.len() ==> self.pin((#[trigger] x.1@[i]).0@, at@.len()) == Some(
                    x.1@[i].1,
                ),
            r matches Ok(x) ==> forall|name: Seq<char>| #[trigger]
                self.pin(name, at@.len()) is Some ==> exists|i: int|
                    0 <= i < x.1@.len() && (#[trigger] x.1@[i]).0@ == name,
    ;

    /// The devices of ordinals `at`, one for each entry and in its order, each ready to open with
    /// those of `f` that `opens` names. Device `i` is rank `i` of their one group, with the
    /// collectives that `d` launches.
    ///
    /// Refused: an empty `at`, a device named twice, a `d` that does not suit `f`, or a step limit
    /// outside 1 to 600 seconds. A refusal closes what was open, since no work runs on a device yet
    /// and none has joined. Whatever the reason, it names the first device that did not come to
    /// rest.
    ///
    /// That device `i` is the one of ordinal `at[i]`, and its rank and collectives, are the
    /// target's word and not stated here.
    fn openers(&self, f: Self::Files, d: &DeploymentData, at: &[u32], step_limit_secs: u32) -> (r:
        Result<Vec<Self::Opener>, TargetRefused>)
        requires
            self.checked(&f, at@.len()),
        ensures
            r matches Ok(x) ==> x@.len() == at@.len() && forall|i: int|
                0 <= i < x@.len() ==> self.opens(&f, #[trigger] &x@[i]),
            r is Ok ==> self.suits(&f, d),
    ;

    /// Whether `b` holds the code that launch `l` names.
    fn has_code(b: &Self::B, l: &LaunchData) -> (r: bool)
        ensures
            r ==> Self::holds(b, *l),
    ;
}

} // verus!
