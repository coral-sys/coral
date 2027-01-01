//! **The attentions for steps that hold whole pictures** ([`crate::proofs::attention_grouped`]):
//! each digest with what its text does and no type shows, as [`super::sighted`] has it of the
//! others.
//!
//! These are the four texts that Gemma 3 27B with pictures calls on v6e in its steps of 512 and
//! 1,024 rows. Each only reads the pages.
#[cfg(verus_keep_ghost)]
use super::super::PinnedKernel;
use super::{
    super::{CallRole, PinnedCall},
    search::found_in,
    sighted::Sighted,
};
#[cfg(verus_keep_ghost)]
use super::sighted::sight_in;
use vstd::prelude::*;

verus! {

/// How many rows of a step a picture has.
pub const GROUP: u64 = 256;

/// **How many runs of rows each text has places for, beside one a request.** A picture cuts its
/// request's rows into two runs more at the most. A text that has too few places leaves rows
/// without an answer, and says nothing.
pub const RUNS_MORE: u64 = 8;

/// The texts.
pub const GROUPED_READINGS: [Sighted; 4] = [
// v6e: 512 rows, 64 requests, the whole text

    Sighted {
        sha256: [
            0xf0,
            0x54,
            0xec,
            0x1a,
            0x2d,
            0xc0,
            0x94,
            0xf3,
            0x5c,
            0xd6,
            0xdc,
            0xe3,
            0x37,
            0x92,
            0x20,
            0xc9,
            0x4f,
            0x99,
            0x88,
            0x35,
            0xcf,
            0x70,
            0xa0,
            0x7e,
            0xdc,
            0x5d,
            0x31,
            0xd1,
            0xb3,
            0x29,
            0x2c,
            0x6a,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 1024 rows, 64 requests, the whole text
    Sighted {
        sha256: [
            0x4d,
            0x6b,
            0xc6,
            0xc0,
            0xa3,
            0x22,
            0x62,
            0xd7,
            0x4a,
            0x94,
            0x20,
            0x5e,
            0xdf,
            0xdf,
            0x15,
            0xf7,
            0x99,
            0x02,
            0xc5,
            0xeb,
            0x22,
            0x22,
            0xc1,
            0xbe,
            0x47,
            0xcd,
            0xd1,
            0x56,
            0x60,
            0x42,
            0xc1,
            0xa7,
        ],
        window: 0,
        divisor: 168,
    },
    // v6e: 512 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0xae,
            0xf1,
            0x58,
            0x26,
            0x46,
            0x30,
            0xa9,
            0xd3,
            0x78,
            0x45,
            0xbe,
            0x6b,
            0xd7,
            0x16,
            0xd5,
            0x64,
            0x75,
            0xa4,
            0xb8,
            0xcd,
            0x24,
            0x1a,
            0x7e,
            0x10,
            0x76,
            0x76,
            0xc0,
            0x5e,
            0x0a,
            0xe4,
            0x6f,
            0xfa,
        ],
        window: 1024,
        divisor: 168,
    },
    // v6e: 1024 rows, 64 requests, a window of 1024
    Sighted {
        sha256: [
            0x05,
            0x68,
            0x50,
            0x45,
            0x02,
            0x31,
            0xd0,
            0x02,
            0xcd,
            0x97,
            0xd9,
            0x69,
            0xfe,
            0xc6,
            0xf6,
            0xc5,
            0xeb,
            0x4a,
            0x60,
            0xe5,
            0x67,
            0x40,
            0xe8,
            0xce,
            0x3e,
            0x87,
            0xfb,
            0xae,
            0x1f,
            0xe2,
            0x33,
            0xc0,
        ],
        window: 1024,
        divisor: 168,
    },
];

/// **What the kernel sees and by what it scales**, if it is one of the list: by its role and by the
/// digest of its text. Of each other one nothing is believed.
#[verifier::opaque]
pub open spec fn group_sight_of(k: PinnedKernel) -> Option<Sighted> {
    if k.role is AttendRunsRead {
        sight_in(k.sha256, GROUPED_READINGS@)
    } else {
        None
    }
}

/// The same of a call, as a check asks it.
#[must_use]
pub fn group_sight(call: &PinnedCall) -> (r: Option<Sighted>)
    ensures
        r == group_sight_of(call.kernel()),
{
    proof {
        reveal(group_sight_of);
    }
    match call.role {
        CallRole::AttendRunsRead => found_in(&call.sha256, GROUPED_READINGS.as_slice()),
        _ => None,
    }
}

} // verus!
