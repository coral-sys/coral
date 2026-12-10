//! Composable verified runtime building blocks for Coral LLM serving engines.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::num::NonZeroU32;

/// A device execution stream identifier.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StreamId(u64);

impl StreamId {
    /// Construct a stream identifier.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw stream identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// A collective communicator identifier.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CommId(u64);

impl CommId {
    /// Construct a communicator identifier.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw communicator identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Active token rows in a single serving step (distinct from `MaxSlots`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ActiveRows(NonZeroU32);

/// Maximum batch slot capacity of a deployment (distinct from `ActiveRows`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MaxSlots(NonZeroU32);

impl ActiveRows {
    /// Construct a non-zero active row count.
    pub const fn new(n: NonZeroU32) -> Self {
        Self(n)
    }

    /// Return the active row count.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl MaxSlots {
    /// Construct a non-zero maximum slot capacity.
    pub const fn new(n: NonZeroU32) -> Self {
        Self(n)
    }

    /// Return the maximum slot count.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}
