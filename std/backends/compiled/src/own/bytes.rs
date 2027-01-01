//! **Host bytes that several holders share** ([`SharedBytes`]). A table of many megabytes that
//! every chip gets whole lies once on the host. This file alone says how that is done.
use std::sync::Arc;

use super::words::OwnerEnd;
use vstd::prelude::*;

verus! {

/// `n` bytes of zero.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what an array of zeros holds
pub open spec fn all_zero(n: nat) -> Seq<u8> {
    Seq::new(n, |i: int| 0u8)
}

/// Bytes on the host that nobody changes. Another holder costs no copy.
#[derive(Debug)]
pub struct SharedBytes {
    bytes: Arc<Vec<u8>>,
}

impl SharedBytes {
    /// They themselves.
    // verus-lint: allow(bytes): these are the host's bytes
    pub closed spec fn view(&self) -> Seq<u8> {
        self.bytes@
    }

    /// These.
    pub fn of(bytes: Arc<Vec<u8>>) -> (r: SharedBytes)
        ensures
            r@ == bytes@,
    {
        SharedBytes { bytes }
    }

    /// `n` bytes of zero.
    pub fn zeros(n: u64) -> (r: Result<SharedBytes, OwnerEnd>)
        ensures
            r matches Ok(z) ==> z@ == all_zero(n as nat),
    {
        match usize::try_from(n) {
            Ok(n) => {
                let zeros: Vec<u8> = vec![0u8; n];
                assert(zeros@ =~= all_zero(n as nat));
                Ok(SharedBytes { bytes: Arc::new(zeros) })
            },
            Err(_) => Err(OwnerEnd::StateWrong("a value is too large")),
        }
    }

    /// How many there are.
    pub fn len(&self) -> (r: usize)
        ensures
            r == self@.len(),
    {
        self.bytes.len()
    }

    /// The same bytes for one more holder.
    pub fn again(&self) -> (r: SharedBytes)
        ensures
            r@ == self@,
    {
        SharedBytes { bytes: Arc::clone(&self.bytes) }
    }

    /// The same bytes as the driver takes them.
    pub fn handed(self) -> (r: Arc<Vec<u8>>)
        ensures
            r@ == self@,
    {
        self.bytes
    }
}

/// A whole value's bytes on the host.
#[derive(Debug)]
pub enum ValueBytes {
    /// All zero. They are made when they are sent.
    Zeros,
    /// These.
    These(SharedBytes),
}

impl ValueBytes {
    /// The bytes themselves, of a value that has `n`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    // verus-lint: allow(bytes): these are the host's bytes
    pub open spec fn bytes_of(&self, n: nat) -> Seq<u8> {
        match self {
            ValueBytes::Zeros => all_zero(n),
            ValueBytes::These(bytes) => bytes@,
        }
    }

    /// The same bytes for one more holder.
    pub fn again(&self) -> (r: ValueBytes)
        ensures
            forall|n: nat| #[trigger] r.bytes_of(n) == self.bytes_of(n),
    {
        match self {
            ValueBytes::Zeros => ValueBytes::Zeros,
            ValueBytes::These(bytes) => ValueBytes::These(bytes.again()),
        }
    }
}

} // verus!
