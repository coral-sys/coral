//! **The attentions whose text sees through a window, or scales by a number of its own**
//! ([`crate::proofs::attention_windowed`]), those that only read and those that also store: each
//! digest with what its text does and no type shows.
//!
//! What a call says of its window and its scale ([`PinnedCall::constants`]) is the
//! word of whoever wrote the call, and a kernel is named by its role and its digest alone. So a
//! call with the right digest and another window would be believed to see what it does not.
//! Therefore what is believed takes both numbers from this list, and never from the call.
//!
//! These are the texts that Gemma 3 27B calls on v6e, four query heads over two key heads of 128:
//! its steps of 32 and 64 rows read, and those of 128 to 1,024 rows store and read.
//! In each the pool has the keys of all heads before the values of all heads.
#[cfg(verus_keep_ghost)]
use super::super::PinnedKernel;
use super::{
    super::{CallRole, PinnedCall},
    search::found_in,
};
use vstd::prelude::*;

verus! {

/// A text by its digest, and what it computes that no type shows.
#[derive(Clone, Copy, Debug)]
pub struct Sighted {
    /// The SHA-256 of the text.
    pub sha256: [u8; 32],
    /// How many positions a row sees at the most, its own among them; 0: all up to its own.
    pub window: u64,
    /// A score is divided by the root of this number.
    pub divisor: u64,
}

/// Those that only read the pages.
pub const WINDOWED_READINGS: [Sighted; 4] = [
// v6e: 32 rows, 32 requests, the whole text

    Sighted {
        sha256: [
            0xd5,
            0x59,
            0x7a,
            0x7b,
            0x04,
            0x50,
            0xa7,
            0x00,
            0x90,
            0xd5,
            0xd0,
            0xc0,
            0x0d,
            0x51,
            0x66,
            0xbb,
            0x68,
            0x7d,
            0xc4,
            0xc9,
            0xa5,
            0x69,
            0x1d,
            0x64,
            0x34,
            0x88,
            0x9d,
            0x97,
            0x27,
            0xbb,
            0xb0,
            0x3b,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 64 rows, 64 requests, the whole text
    Sighted {
        sha256: [
            0x93,
            0x45,
            0x38,
            0x34,
            0xca,
            0x31,
            0x33,
            0x4e,
            0x59,
            0x59,
            0x6c,
            0x99,
            0x84,
            0xa8,
            0xb3,
            0xd6,
            0x0d,
            0x13,
            0x8f,
            0xa6,
            0xf4,
            0x06,
            0x12,
            0xb8,
            0x1f,
            0x51,
            0xe7,
            0xd5,
            0xc0,
            0x31,
            0x18,
            0x1e,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 32 rows, 32 requests, a window of 1024
    Sighted {
        sha256: [
            0xba,
            0x12,
            0xae,
            0x4d,
            0x1c,
            0x9b,
            0x56,
            0x26,
            0x51,
            0xac,
            0x81,
            0xe6,
            0x3d,
            0x84,
            0xb4,
            0x16,
            0x1a,
            0x59,
            0xe5,
            0x28,
            0xde,
            0xc9,
            0x3c,
            0xd1,
            0xa1,
            0xa7,
            0x63,
            0x05,
            0xc2,
            0x15,
            0xca,
            0x46,
        ],
        window: 1024,
        divisor: 168,
    },
    // v6e: 64 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0xc7,
            0xfd,
            0x7b,
            0xee,
            0x40,
            0x69,
            0x7c,
            0xe2,
            0x51,
            0xbd,
            0x9e,
            0x19,
            0xde,
            0xd7,
            0x61,
            0xbf,
            0xdb,
            0x9e,
            0x3c,
            0x51,
            0x50,
            0xae,
            0x90,
            0x3e,
            0x07,
            0x98,
            0x40,
            0xb1,
            0x74,
            0x07,
            0xc7,
            0xfd,
        ],
        window: 1024,
        divisor: 168,
    },
];

/// Those that also store the step's rows ([`crate::proofs::attention_windowed_stores`]).
pub const WINDOWED_STORINGS: [Sighted; 8] = [
// v6e: 128 rows, 64 requests, the whole text

    Sighted {
        sha256: [
            0x5f,
            0x8d,
            0x85,
            0x1f,
            0x3b,
            0x67,
            0x53,
            0xbd,
            0x22,
            0xd5,
            0xe4,
            0x85,
            0x3a,
            0x2d,
            0x14,
            0xc7,
            0x26,
            0xf9,
            0xba,
            0x5f,
            0x97,
            0x6e,
            0x53,
            0x55,
            0x62,
            0xeb,
            0xdd,
            0x8b,
            0x2f,
            0x62,
            0xa4,
            0x6d,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 256 rows, 64 requests, the whole text
    Sighted {
        sha256: [
            0xfb,
            0x93,
            0xfd,
            0x25,
            0x7f,
            0xc4,
            0x2e,
            0xa2,
            0x3d,
            0x49,
            0x60,
            0x94,
            0xb5,
            0x98,
            0x30,
            0x68,
            0xa5,
            0x30,
            0xb5,
            0x9d,
            0xb5,
            0xf2,
            0xf1,
            0x60,
            0xa0,
            0xdf,
            0x23,
            0x4f,
            0x41,
            0xdb,
            0x22,
            0xce,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 512 rows, 64 requests, the whole text
    Sighted {
        sha256: [
            0x73,
            0x0c,
            0x5f,
            0x63,
            0x8e,
            0x6b,
            0xb3,
            0x47,
            0xe1,
            0x28,
            0x03,
            0x54,
            0x74,
            0xc8,
            0x51,
            0xfd,
            0x05,
            0xde,
            0x4b,
            0xdc,
            0x97,
            0xcb,
            0xa1,
            0x74,
            0xe9,
            0xe7,
            0xd9,
            0xca,
            0x77,
            0x8f,
            0x3a,
            0x7e,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 1024 rows, 64 requests, the whole text
    Sighted {
        sha256: [
            0x98,
            0xcc,
            0x4b,
            0x62,
            0x0e,
            0x65,
            0xe0,
            0x15,
            0xf1,
            0x9e,
            0xf1,
            0x67,
            0xff,
            0x64,
            0x80,
            0x6d,
            0xa9,
            0xea,
            0x10,
            0xa9,
            0x14,
            0xfd,
            0x27,
            0x35,
            0x40,
            0x73,
            0xaa,
            0x8e,
            0xf1,
            0x4d,
            0x6a,
            0x82,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 128 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0x83,
            0x70,
            0x3f,
            0x16,
            0xea,
            0x3d,
            0x3a,
            0x9f,
            0xc5,
            0xe3,
            0x86,
            0xe4,
            0x99,
            0x8f,
            0x80,
            0x76,
            0x14,
            0xc0,
            0x35,
            0xe7,
            0x03,
            0xfb,
            0x77,
            0x68,
            0xbb,
            0xdb,
            0xaf,
            0x0b,
            0xec,
            0x92,
            0x97,
            0xd9,
        ],
        window: 1024,
        divisor: 168,
    },
    // v6e: 256 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0xa0,
            0x41,
            0xdb,
            0x3d,
            0x98,
            0xe4,
            0xa7,
            0x6b,
            0x0c,
            0x7a,
            0x0a,
            0x9e,
            0x0c,
            0xfc,
            0x54,
            0xac,
            0xad,
            0x9b,
            0xf9,
            0x92,
            0x39,
            0x63,
            0x83,
            0x9a,
            0x27,
            0x7c,
            0xae,
            0x8c,
            0xee,
            0x07,
            0xd7,
            0xdf,
        ],
        window: 1024,
        divisor: 168,
    },
    // v6e: 512 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0x63,
            0x22,
            0xb8,
            0x36,
            0x9e,
            0x80,
            0x76,
            0x9f,
            0xae,
            0xcf,
            0x9f,
            0xfe,
            0xe5,
            0x70,
            0xc8,
            0xe0,
            0xdb,
            0x0a,
            0xb7,
            0xd3,
            0x26,
            0xe2,
            0x3f,
            0x0b,
            0x4b,
            0xed,
            0x4b,
            0x79,
            0x40,
            0xdd,
            0x0b,
            0x0f,
        ],
        window: 1024,
        divisor: 168,
    },
    // v6e: 1024 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0x00,
            0x16,
            0xaf,
            0x88,
            0x83,
            0x0d,
            0x37,
            0x63,
            0x25,
            0x58,
            0x2c,
            0x4a,
            0xe0,
            0x16,
            0x36,
            0xd0,
            0x03,
            0x46,
            0xec,
            0xd9,
            0xe6,
            0xda,
            0xf2,
            0x42,
            0x4c,
            0x55,
            0xb5,
            0x3e,
            0xdd,
            0x5a,
            0xd7,
            0x3b,
        ],
        window: 1024,
        divisor: 168,
    },
];

/// The first entry of `list` with this digest.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
// verus-lint: allow(bytes): a digest is bytes, and names its text by them
pub open spec fn sight_in(digest: Seq<u8>, list: Seq<Sighted>) -> Option<Sighted>
    decreases list.len(),
{
    if list.len() == 0 {
        None
    } else if list[0].sha256@ == digest {
        Some(list[0])
    } else {
        sight_in(digest, list.subrange(1, list.len() as int))
    }
}

/// **What the kernel sees and by what it scales**, if it is one of the list: by its role and by the
/// digest of its text. Of each other one nothing is believed.
#[verifier::opaque]
pub open spec fn sight_of(k: PinnedKernel) -> Option<Sighted> {
    match k.role {
        CallRole::AttendPagedRead => sight_in(k.sha256, WINDOWED_READINGS@),
        CallRole::AttendPaged => sight_in(k.sha256, WINDOWED_STORINGS@),
        CallRole::RecurrentStep
        | CallRole::AttendRunsRead
        | CallRole::ExpertsTiled
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => None,
    }
}

/// The same of a call, as a check asks it. It reads the call's role and its digest, and nothing
/// else.
#[must_use]
pub fn sight(call: &PinnedCall) -> (r: Option<Sighted>)
    ensures
        r == sight_of(call.kernel()),
{
    proof {
        reveal(sight_of);
    }
    match call.role {
        CallRole::AttendPagedRead => found_in(&call.sha256, WINDOWED_READINGS.as_slice()),
        CallRole::AttendPaged => found_in(&call.sha256, WINDOWED_STORINGS.as_slice()),
        CallRole::RecurrentStep
        | CallRole::AttendRunsRead
        | CallRole::ExpertsTiled
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => None,
    }
}

} // verus!
