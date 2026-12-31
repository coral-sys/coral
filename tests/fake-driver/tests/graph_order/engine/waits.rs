//! **How the engine waits for a GPU**: by an event of its own after all that it sent. The backend's
//! own wait for its end looks once and then sleeps a millisecond before it looks again: nothing for
//! a session that ends, and the most of the time of a pass over a table, which waits five times for
//! each of its 131,072 launches.
use coral_backend_gpu::device::{Gpu, Ticket};
use coral_backend_gpu::backend::VendorDriver;
use std::time::{Duration, Instant};

/// How long the event is asked again at once. A launch that takes longer is asked for less often,
/// so that no core of a shared host is held for it.
const AT_ONCE: Duration = Duration::from_millis(1);

/// **Waits until the GPU has done all that stream 0 was given**, for as long as the backend's own
/// wait would ([`coral_backend_gpu::device::WaitLimits`]): the engine uses no other stream.
///
/// # Errors
/// Each begins with `what`, which names what was sent: the GPU's fault, that it is not done in
/// time, or that a collective was given up, whose result is not there then.
pub fn waited<V: VendorDriver>(dev: &mut Gpu<V>, what: &str) -> Result<(), String> {
    let end = dev
        .copy(0, &[], true)
        .map_err(|e| format!("{what}: {:?}", e.err))?;
    ended(dev, end.ok_or_else(|| format!("{what}: no event"))?, what)
}

/// [`waited`], for what stands before the event `end` alone: what was sent after it may still be on
/// its way.
///
/// # Errors
/// As there.
pub fn ended<V: VendorDriver>(dev: &mut Gpu<V>, end: Ticket, what: &str) -> Result<(), String> {
    let (from, most) = (Instant::now(), dev.limits().drain);
    while !dev.query(&end).map_err(|e| format!("{what}: {e:?}"))? {
        match from.elapsed() {
            t if t > most => return Err(format!("{what}: not done after {most:?}")),
            t if t > AT_ONCE => std::thread::sleep(AT_ONCE / 20),
            _ => std::hint::spin_loop(),
        }
    }
    // It is done, so this ends at once: the vendor's own word whether it ended well.
    dev.wait(&end).map_err(|e| format!("{what}: {e:?}"))?;
    dev.recycle(end)
        .map_err(|_| format!("{what}: its event is not this GPU's"))
}
