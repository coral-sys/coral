//! **The pinned kernels of which anything is believed** (`is_listed`), by their roles and the
//! digests of their texts: the attentions that only read ([`READINGS`],
//! [`crate::proofs::attention`]), those that also store the step's rows ([`STORINGS`],
//! [`crate::proofs::attention_stores`]) and those of a recurrent layer's step ([`BELIEVED`]), of
//! which none is listed: this tree has no text of one.
//! Nothing is believed of a kernel that is not here, and the check of a unit refuses it.
//!
//! A kernel is named by its text and not by its role and its types, which another text may have
//! too. The attentions here are those that the texts of two models call: Llama 3.1 8B and Gemma 3
//! 27B ([`sighted`]). That a kernel is listed does not
//! say that a target serves it.
//!
//! **A line is added for the texts of a model that call the kernel, and never so that a check
//! goes green.** Each needs what those of the attentions had: the text was read, and run on a
//! chip against a plain attention. The attentions of DeepSeek, and those of Qwen, are
//! not listed for that reason, though some are pinned: a unit that calls one is refused. So it is
//! with the experts of DeepSeek-V4-Flash: what is believed of them is stated
//! (`kernel_adds_the_experts`), and no text is listed before it has run on a chip.
//!
//! The scale of an attention is asked twice: it is the one that stands beside the digest, and 1
//! over the length of a head, which the types say.
//!
//! What ties a digest to its text is no proof: the test
//! `each_served_text_is_the_one_that_its_hash_pins` takes the SHA-256 of each served text anew, and
//! which kernels are listed is in `no_recurrent_kernel_is_believed` and
//! `the_listed_attentions_are_the_ones_that_llama_calls`, with Gemma's in
//! `the_windowed_attentions_that_are_listed_are_gemmas`.
#[cfg(verus_keep_ghost)]
use super::PinnedKernel;
use super::{CallRole, PinnedCall};
use search::{among, found_in};
#[cfg(verus_keep_ghost)]
use sighted::sight_in;
use sighted::Sighted;
use vstd::prelude::*;

mod search;
pub mod grouped;
pub mod sighted;

verus! {

/// What each of these texts adds under the root of a length, as a quotient. No type shows it, and a
/// digest is of a text that has this one in it: a call that says another number names no listed
/// kernel (`is_recurrent`).
pub const BELIEVED_EPSILON: (u64, u64) = (1, 1_000_000);

/// The digests of their texts: none, so nothing is believed of any kernel for such a step.
pub const BELIEVED: [[u8; 32]; 0] = [];

// ---------------------------------------------------------------- Of every role
/// The attentions that only read the pages ([`crate::proofs::attention`]): the nine that the
/// texts of Llama 3.1 8B call. Each has its digest, and what no type shows of it, as [`sighted`]
/// has it: it sees all of a request (window 0), and divides a score by the root of its head's
/// length.
pub const READINGS: [Sighted; 9] = [
// v6e: 32 rows, 32 requests

    Sighted {
        sha256: [
            0x84,
            0x4e,
            0x73,
            0x03,
            0xcc,
            0x83,
            0x5f,
            0xd2,
            0x91,
            0x7f,
            0x99,
            0x95,
            0xee,
            0xc1,
            0x99,
            0x83,
            0x69,
            0xaa,
            0x26,
            0x9e,
            0x58,
            0x2b,
            0xf5,
            0x91,
            0x96,
            0x2b,
            0x2c,
            0x8f,
            0xda,
            0x7c,
            0xa6,
            0xc7,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 64 rows, 64 requests
    Sighted {
        sha256: [
            0x8e,
            0x94,
            0x13,
            0x34,
            0x20,
            0x53,
            0xb9,
            0x18,
            0x35,
            0xa5,
            0xd9,
            0x5d,
            0x74,
            0xee,
            0x0e,
            0xe6,
            0x4a,
            0x07,
            0x80,
            0xe8,
            0x4a,
            0xf0,
            0x5c,
            0xca,
            0x26,
            0xfc,
            0xeb,
            0x57,
            0x33,
            0xb3,
            0x85,
            0x6b,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 128 rows, 128 requests
    Sighted {
        sha256: [
            0xa7,
            0xb2,
            0xe3,
            0x2d,
            0x43,
            0xc1,
            0xee,
            0x3c,
            0xad,
            0x1e,
            0x6d,
            0xc6,
            0x80,
            0xc1,
            0x7e,
            0xc6,
            0x62,
            0x36,
            0x78,
            0x9e,
            0x43,
            0x4e,
            0x54,
            0x07,
            0x6a,
            0xf7,
            0x17,
            0x1d,
            0x7c,
            0x8c,
            0x98,
            0xe8,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 256 rows, 256 requests
    Sighted {
        sha256: [
            0x8e,
            0xfd,
            0x16,
            0x2a,
            0x95,
            0x04,
            0x56,
            0xed,
            0xfd,
            0x40,
            0x7f,
            0x47,
            0xc4,
            0x96,
            0xb4,
            0xad,
            0xa3,
            0xc0,
            0x3d,
            0xd0,
            0xdb,
            0x10,
            0x4d,
            0xf7,
            0xcb,
            0x66,
            0x20,
            0x6b,
            0x1a,
            0x01,
            0x24,
            0x17,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 512 rows, 256 requests
    Sighted {
        sha256: [
            0x2e,
            0xf9,
            0xc2,
            0xa2,
            0x6a,
            0xee,
            0x45,
            0x18,
            0x13,
            0x9f,
            0x36,
            0xaf,
            0xdd,
            0x2f,
            0x04,
            0x60,
            0x44,
            0x96,
            0x95,
            0x79,
            0x5b,
            0xa1,
            0x09,
            0xf8,
            0x08,
            0x7e,
            0xdc,
            0x28,
            0x0e,
            0x1a,
            0xb6,
            0x1f,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 1024 rows, 256 requests
    Sighted {
        sha256: [
            0x15,
            0x48,
            0x3b,
            0x1b,
            0x6b,
            0x34,
            0x7e,
            0xa7,
            0x44,
            0xca,
            0xba,
            0x8d,
            0x98,
            0x90,
            0xc3,
            0xf3,
            0x56,
            0x79,
            0x55,
            0xd1,
            0xb8,
            0x03,
            0x10,
            0xb9,
            0xbd,
            0xdb,
            0xf7,
            0xbe,
            0xfc,
            0x6f,
            0x75,
            0x92,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 2048 rows, 256 requests
    Sighted {
        sha256: [
            0x0f,
            0x22,
            0xee,
            0x60,
            0x46,
            0x09,
            0x40,
            0x36,
            0x33,
            0x0d,
            0x79,
            0x9c,
            0x6e,
            0xfe,
            0xaa,
            0xe0,
            0x99,
            0xbc,
            0x89,
            0xee,
            0x14,
            0xdf,
            0x67,
            0x3a,
            0x11,
            0xd5,
            0xd0,
            0x4e,
            0xd0,
            0x29,
            0x38,
            0x00,
        ],
        window: 0,
        divisor: 128,
    },
    // v5e: 32 rows, 32 requests
    Sighted {
        sha256: [
            0x8b,
            0xf9,
            0x88,
            0xc1,
            0x84,
            0xce,
            0x0f,
            0x36,
            0x2b,
            0x27,
            0xca,
            0xd9,
            0x2f,
            0x14,
            0x85,
            0x73,
            0xb7,
            0xa3,
            0x3e,
            0x3e,
            0xda,
            0xb4,
            0x21,
            0x9e,
            0x6d,
            0x19,
            0x8d,
            0xca,
            0xce,
            0xac,
            0xa7,
            0xac,
        ],
        window: 0,
        divisor: 128,
    },
    // v5e: 512 rows, 32 requests
    Sighted {
        sha256: [
            0x87,
            0x53,
            0x08,
            0xd0,
            0xf3,
            0x00,
            0x6e,
            0x58,
            0x96,
            0xd8,
            0x9a,
            0x01,
            0x15,
            0x6f,
            0x71,
            0x47,
            0x6a,
            0x8b,
            0x9e,
            0x4e,
            0x01,
            0x12,
            0x86,
            0xb7,
            0xe1,
            0xda,
            0x65,
            0x91,
            0x10,
            0x80,
            0xf5,
            0x79,
        ],
        window: 0,
        divisor: 128,
    },
];

/// The attentions that also store the step's rows ([`crate::proofs::attention_stores`]), as
/// [`READINGS`] has the others.
pub const STORINGS: [Sighted; 3] = [
// v6e: 512 rows, 32 requests

    Sighted {
        sha256: [
            0x7b,
            0xea,
            0x10,
            0xd5,
            0x20,
            0xe1,
            0x1d,
            0x32,
            0xaa,
            0x1c,
            0xa2,
            0x20,
            0xb4,
            0x77,
            0x42,
            0x24,
            0x37,
            0xbb,
            0x6f,
            0x00,
            0xcf,
            0xd3,
            0x4f,
            0x84,
            0x45,
            0x5b,
            0x97,
            0x69,
            0xc2,
            0x4c,
            0x0a,
            0x7a,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 1024 rows, 32 requests
    Sighted {
        sha256: [
            0x64,
            0x9f,
            0xf6,
            0x23,
            0x2d,
            0x13,
            0xf4,
            0xb5,
            0x28,
            0x94,
            0x74,
            0xf0,
            0xc8,
            0x00,
            0x3c,
            0x59,
            0xf0,
            0x32,
            0x21,
            0x79,
            0xe6,
            0x4f,
            0xb4,
            0x1a,
            0xf7,
            0xe0,
            0x8e,
            0xa2,
            0x73,
            0x5e,
            0xb6,
            0xb6,
        ],
        window: 0,
        divisor: 128,
    },
    // v6e: 2048 rows, 32 requests
    Sighted {
        sha256: [
            0xd0,
            0x97,
            0xad,
            0x21,
            0x94,
            0xcc,
            0x65,
            0x0f,
            0xe6,
            0xeb,
            0x0c,
            0x2a,
            0x75,
            0x60,
            0xf1,
            0x83,
            0x8b,
            0xd2,
            0x5f,
            0x2c,
            0xb7,
            0x73,
            0xf5,
            0x6c,
            0x91,
            0x35,
            0x8e,
            0x3e,
            0xa1,
            0xbc,
            0x3c,
            0xf5,
        ],
        window: 0,
        divisor: 128,
    },
];

// ---------------------------------------------------------------- Who is listed
/// The digest is one of `list`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
// verus-lint: allow(bytes): a digest is bytes, and names its text by them
#[verifier::opaque]
pub open spec fn is_among(digest: Seq<u8>, list: Seq<[u8; 32]>) -> bool {
    exists|j: int| 0 <= j < list.len() && digest == #[trigger] list[j]@
}

/// The recurrent kernel with this digest is one of them.
// verus-lint: allow(bytes): a digest is bytes, and names its text by them
#[verifier::opaque]
pub open spec fn is_believed(digest: Seq<u8>) -> bool {
    is_among(digest, BELIEVED@)
}

/// What stands beside the digest of an attention with one key head, by its role: none for a kernel
/// that is not on these two lists.
#[verifier::opaque]
pub open spec fn listing_of(k: PinnedKernel) -> Option<Sighted> {
    match k.role {
        CallRole::AttendPagedRead => sight_in(k.sha256, READINGS@),
        CallRole::AttendPaged => sight_in(k.sha256, STORINGS@),
        CallRole::RecurrentStep
        | CallRole::AttendRunsRead
        | CallRole::ExpertsTiled
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => None,
    }
}

/// The same of a call. It reads the call's role and its digest, and nothing else.
fn listing(call: &PinnedCall) -> (r: Option<Sighted>)
    ensures
        r == listing_of(call.kernel()),
{
    proof {
        reveal(listing_of);
    }
    match call.role {
        CallRole::AttendPagedRead => found_in(&call.sha256, READINGS.as_slice()),
        CallRole::AttendPaged => found_in(&call.sha256, STORINGS.as_slice()),
        CallRole::RecurrentStep
        | CallRole::AttendRunsRead
        | CallRole::ExpertsTiled
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => None,
    }
}

/// **The kernel is one of those of which something is believed**, by its role and by the digest of
/// its text. Of each other kernel nothing is believed, whatever its types are: every statement
/// about a pinned kernel asks this first, and the check of a unit refuses a kernel that is not
/// listed.
///
/// It asks the role too, since a digest is listed for what its text does: that of an attention that
/// only reads must not pass for one that stores.
#[verifier::opaque]
pub open spec fn is_listed(k: PinnedKernel) -> bool {
    match k.role {
        CallRole::AttendPagedRead | CallRole::AttendPaged => listing_of(k) is Some,
        CallRole::RecurrentStep => is_believed(k.sha256),
        CallRole::AttendRunsRead => false,
        // None is listed: no chip has run a text of this form.
        CallRole::ExpertsTiled => false,
        CallRole::AttendLatentRead | CallRole::AttendLatentPart => false,
    }
}

/// Whether it is.
#[must_use]
pub fn listed(call: &PinnedCall) -> (r: bool)
    ensures
        r == is_listed(call.kernel()),
{
    proof {
        reveal(is_listed);
        reveal(is_believed);
    }
    match call.role {
        CallRole::AttendPagedRead | CallRole::AttendPaged => listing(call).is_some(),
        CallRole::RecurrentStep => among(&call.sha256, BELIEVED.as_slice()),
        CallRole::AttendRunsRead => false,
        CallRole::ExpertsTiled => false,
        CallRole::AttendLatentRead | CallRole::AttendLatentPart => false,
    }
}

/// **The attention is a listed one that sees all of a request, and is called with heads of the
/// listed length.** The scale is so asked twice: it is the listed one, and 1 over the length of a
/// head, which the types say. A digest names one text, and no such text takes other heads; without
/// this the words would believe something of a call with its digest, other heads and the scale that
/// goes with them.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn is_listed_with(k: PinnedKernel, head: int) -> bool {
    listing_of(k) matches Some(own) && own.window == 0 && own.divisor == head
}

/// So it is listed.
pub(crate) proof fn lemma_listed_with(k: PinnedKernel, head: int)
    requires
        is_listed_with(k, head),
    ensures
        is_listed(k),
{
    reveal(is_listed);
    reveal(listing_of);
}

/// Whether it is, by the call's own type of the queries, `[rows, heads, head]`.
#[must_use]
pub fn listed_attention(call: &PinnedCall) -> (r: bool)
    ensures
        r ==> call.inputs@.len() > 0 && call.inputs@[0].spec().shape.len() == 3 && is_listed_with(
            call.kernel(),
            call.inputs@[0].spec().shape[2] as int,
        ),
{
    if call.inputs.is_empty() || call.inputs[0].shape.len() != 3 {
        return false;
    }
    match listing(call) {
        Some(own) => own.window == 0 && own.divisor == call.inputs[0].shape[2],
        None => false,
    }
}

/// **A module may call the kernel**: it is on the list above, or it is an attention with several
/// key heads, a window or a scale of its own, which only reads or also stores, and its text is on
/// the list of its role ([`sighted`]).
///
/// The two lists stay two. [`is_listed`] is what the statements about an attention with one key
/// head ask, which sees all of a request, so no text with a window may stand there: with other
/// types in its call it would be believed to see what it does not.
#[verifier::opaque]
pub open spec fn is_signed(k: PinnedKernel) -> bool {
    is_listed(k) || sighted::sight_of(k) is Some
}

/// Whether a module may call it.
#[must_use]
pub fn signed(call: &PinnedCall) -> (r: bool)
    ensures
        r == is_signed(call.kernel()),
{
    proof {
        reveal(is_signed);
    }
    listed(call) || sighted::sight(call).is_some()
}

} // verus!
