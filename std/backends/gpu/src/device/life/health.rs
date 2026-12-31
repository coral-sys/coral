//! **Whether one device may go on** ([`DeviceHealth`]), and what the flags of the aborts said. It
//! names no vendor and no GPU.
use vstd::prelude::*;

use super::AbortFlags;

verus! {

/// **What the flags said when they were read after the driver had said that work is done.**
/// Evidence rests on this and never on a [`AbortFlags`], which has no way to become one: an abort
/// completes an event whose work did not run, so a flag that was read before says nothing.
pub struct AbortFlagsAfter {
    seen: AbortFlags,
}

impl AbortFlagsAfter {
    /// What was read.
    pub closed spec fn down(&self) -> bool {
        self.seen.down()
    }

    /// The caller read `seen` behind a fence that follows the driver's answer. Only
    /// `device/leaf.rs` calls it.
    pub(in crate::device) fn behind_the_answer(seen: AbortFlags) -> (r: AbortFlagsAfter)
        ensures
            r.down() == seen.down(),
    {
        AbortFlagsAfter { seen }
    }
}

/// Why a device lets no call through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotLetThrough {
    /// It answers nothing more: work of its was lost, or it was given up.
    GivenUp,
    /// An abort began.
    Aborted,
}

/// What failed on a device. It only ever gets worse.
enum Health {
    Fine,
    /// Work that has tickets did not reach the driver.
    Lost,
    /// It was given up: its work may still run.
    GivenUp,
    /// Both.
    LostAndGivenUp,
}

/// **Whether one device may go on.** One word says it, so that a call on a device that is fine asks
/// once.
pub struct DeviceHealth {
    health: Health,
}

impl DeviceHealth {
    /// Work that has tickets did not reach the driver.
    pub closed spec fn lost(&self) -> bool {
        self.health is Lost || self.health is LostAndGivenUp
    }

    /// The device was given up.
    pub closed spec fn given_up(&self) -> bool {
        self.health is GivenUp || self.health is LostAndGivenUp
    }

    /// A device on which nothing failed.
    pub fn new() -> (r: DeviceHealth)
        ensures
            !r.lost() && !r.given_up(),
    {
        DeviceHealth { health: Health::Fine }
    }

    /// Whether the device was given up.
    pub fn is_given_up(&self) -> (r: bool)
        ensures
            r == self.given_up(),
    {
        matches!(self.health, Health::GivenUp | Health::LostAndGivenUp)
    }

    /// Whether its work was lost.
    pub fn is_lost(&self) -> (r: bool)
        ensures
            r == self.lost(),
    {
        matches!(self.health, Health::Lost | Health::LostAndGivenUp)
    }

    /// **Whether the device lets a call through**, with the flags as `seen`. Lost work is said
    /// before an abort, and an abort before giving up, which raises its session's flag first.
    pub fn may_go_on(&self, seen: &AbortFlags) -> (r: Result<(), NotLetThrough>)
        ensures
            r is Ok <==> !self.lost() && !self.given_up() && seen.down(),
            r matches Err(why) ==> (why is Aborted <==> !self.lost() && !seen.down()),
    {
        let up = seen.session || seen.group;
        match self.health {
            Health::Fine if !up => Ok(()),
            Health::Lost | Health::LostAndGivenUp => Err(NotLetThrough::GivenUp),
            _ => {
                if up {
                    Err(NotLetThrough::Aborted)
                } else {
                    Err(NotLetThrough::GivenUp)
                }
            },
        }
    }

    /// **Whether what the driver said is done may be believed**, with the flags as `seen` after its
    /// answer.
    pub fn may_believe(&self, seen: &AbortFlagsAfter) -> (r: Result<(), NotLetThrough>)
        ensures
            r is Ok <==> !self.lost() && !self.given_up() && seen.down(),
            r matches Err(why) ==> (why is Aborted <==> !self.lost() && !seen.down()),
    {
        self.may_go_on(&seen.seen)
    }

    /// Work that has tickets did not reach the driver.
    pub fn lose(&mut self)
        ensures
            final(self).lost() && final(self).given_up() == old(self).given_up(),
        no_unwind
    {
        self.health = match self.health {
            Health::Fine | Health::Lost => Health::Lost,
            Health::GivenUp | Health::LostAndGivenUp => Health::LostAndGivenUp,
        };
    }

    /// The device is given up.
    pub fn give_up(&mut self)
        ensures
            final(self).given_up() && final(self).lost() == old(self).lost(),
        no_unwind
    {
        self.health = match self.health {
            Health::Fine | Health::GivenUp => Health::GivenUp,
            Health::Lost | Health::LostAndGivenUp => Health::LostAndGivenUp,
        };
    }
}

} // verus!
