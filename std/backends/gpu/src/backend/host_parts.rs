//! **The parts of a host buffer, filled by the host's threads** (trust assumption `side-by-side`):
//! one trusted function over the standard library. It names and calls no device; `vendor.rs` holds
//! the device calls.
use coral_collections::parts::FillPart;
#[cfg(verus_keep_ghost)]
use coral_collections::parts::{parts_filled, parts_taken};
use vstd::prelude::*;

verus! {

/// **Fills every part of `out`, of `size` bytes each, by a thread of its own.** All parts are done
/// when this returns. The last part may be shorter. A single part is filled on the caller's thread.
// Trust assumption `side-by-side`.
#[verifier::external_body]
pub(super) fn fill_by_threads<W: FillPart>(work: &W, size: usize, out: &mut [u8])
    requires
        parts_taken(work, size as int, old(out)@.len() as int),
    ensures
        final(out)@.len() == old(out)@.len(),
        parts_filled(work, size as int, final(out)@),
{
    if out.len() <= size {
        if !out.is_empty() {
            work.fill(0, out);
        }
        return;
    }
    // A thread that panics makes the scope panic, so no caller goes on with a part that was not
    // filled.

    std::thread::scope(
        |threads|
            {
                for (part, bytes) in out.chunks_mut(size).enumerate() {
                    threads.spawn(move || work.fill(part, bytes));
                }
            },
    );
}

} // verus!
#[cfg(test)]
mod tests;
