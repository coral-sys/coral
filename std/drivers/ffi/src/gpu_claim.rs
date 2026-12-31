//! **One claim for each physical GPU**, held by the [`DriverRuntime`](crate::DriverRuntime) open on
//! it: an abstract Unix socket named by the GPU's PCI address. The kernel gives one abstract name
//! to one datagram socket of a network namespace, so a second open of the GPU is refused, in this
//! process or in another one, and it frees the name when the process ends, however it ends. There
//! is no file and nothing to clean up. A child program does not inherit the socket (it is
//! close-on-exec); a child this process is just starting holds a copy until its program begins, so
//! an open right after a close can be refused.
//!
//! **Kernel testers may share a GPU, a server never does** ([`share_gpus`]). At most [`TESTERS`] of
//! them are on one GPU, each in a process of its own, and each says beforehand how much of the
//! GPU's memory it takes: it holds a name for each [`PIECE`] of it, of as many as the GPU has, so
//! that together they never ask for more than there is. Nothing here counts what a tester then
//! takes. A session alone holds the GPU's own name and finds no tester; a tester takes that name
//! for the moment in which it takes its place. So neither comes beside the other.
//!
//! **What it does not see**: a Coral process in another network namespace (another container), and
//! any program that is not Coral. A Coral build that does not ask for the testers' names sees no
//! tester. A killed process frees the name as it ends; nothing here shows that the driver has
//! stopped its work by then.
//!
//! **The name** is the address's domain, bus and device in one form ([`gpu_of`]), so two versions
//! of a vendor library that write one address differently name one GPU, and two partitions of a
//! GPU, which differ in the function alone, are one.

use std::ffi::{c_char, c_int, CStr};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::{FfiErr, VendorError};

/// `cudaDeviceGetPCIBusId` / `hipDeviceGetPCIBusId(text, len, device)`: at most `len` bytes of
/// text, its NUL included.
pub type PciBusIdFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;

/// How many kernel testers may be on one GPU at a time.
pub const TESTERS: usize = 5;
/// The memory that one name stands for: a tester asks for whole pieces.
pub const PIECE: u64 = 1 << 30;
/// How long a tester waits for the others to take their places.
const TURN: Duration = Duration::from_secs(2);

/// The bytes that this process said it takes of each GPU; 0: its sessions are alone on theirs.
static SHARED: AtomicU64 = AtomicU64::new(0);

/// **From here on this process shares each GPU that it opens with other kernel testers, and takes
/// at most `bytes` of its memory.** For the kernel tester alone: no option of a server reaches it,
/// and `clippy.toml` refuses the call elsewhere. A stray write of one tester cannot reach another's
/// memory, since each is a process of its own; but a fault that ends the GPU's work ends it for
/// all.
pub fn share_gpus(bytes: std::num::NonZeroU64) {
    SHARED.store(bytes.get(), Ordering::SeqCst);
}

/// Why a GPU was not claimed ([`FfiErr::GpuNotClaimed`]).
#[derive(Debug)]
pub enum GpuClaimRefusal {
    /// The driver's read of the GPU's PCI address returned this status.
    AddressRead(u32),
    /// The driver gave no PCI address: a text that is not one (`gpu_of`), or that does not end in
    /// the buffer.
    NoAddress,
    /// Another process, or another session of this one, holds the claim.
    Held,
    /// A session that has to be alone found a kernel tester on the GPU.
    HasTesters,
    /// [`TESTERS`] kernel testers are on the GPU.
    Full,
    /// The testers on the GPU leave less of its `total` bytes than this one asks for.
    Memory { asked: u64, total: u64 },
    /// The socket could not be made for another reason.
    Socket(std::io::Error),
}

/// The name `name`, held by this process until it is dropped.
fn hold(name: &str) -> Result<UnixDatagram, GpuClaimRefusal> {
    SocketAddr::from_abstract_name(name)
        .and_then(|name| UnixDatagram::bind_addr(&name))
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::AddrInUse {
                GpuClaimRefusal::Held
            } else {
                GpuClaimRefusal::Socket(e)
            }
        })
}

/// The name `name`, or `None` if somebody holds it.
fn hold_if_free(name: &str) -> Result<Option<UnixDatagram>, GpuClaimRefusal> {
    match hold(name) {
        Ok(held) => Ok(Some(held)),
        Err(GpuClaimRefusal::Held) => Ok(None),
        Err(why) => Err(why),
    }
}

/// **A GPU held by this process**, from [`GpuClaim::take`] until it is dropped or the process ends.
pub(crate) struct GpuClaim {
    /// The names that say so.
    names: Vec<UnixDatagram>,
    /// A tester's: the GPU's name, and the bytes that it asks for.
    shared: Option<(String, u64)>,
}

impl GpuClaim {
    /// Ask the driver for `device`'s PCI address and claim the GPU at it: alone, or beside other
    /// testers in a process that said so ([`share_gpus`]). Refused, naming `device` and never the
    /// address, when the address cannot be read or the GPU is not free for that.
    ///
    /// # Safety
    /// `pci_bus_id` is the vendor entry point its type names, and its library stays loaded for the
    /// call.
    pub(crate) unsafe fn take(pci_bus_id: PciBusIdFn, device: c_int) -> Result<Self, FfiErr> {
        let refused = |why| FfiErr::GpuNotClaimed { device, why };
        // Filled with a byte that ends no text, so a text the driver did not end is seen.
        let mut text = [0xffu8; 32];
        // SAFETY: the vendor writes at most the 32 bytes of `text`.
        VendorError::check(unsafe { pci_bus_id(text.as_mut_ptr().cast(), 32, device) })
            .map_err(|e| refused(GpuClaimRefusal::AddressRead(e.code())))?;
        let gpu = CStr::from_bytes_until_nul(&text)
            .ok()
            .and_then(|t| gpu_of(t.to_bytes()));
        let gpu = gpu.ok_or_else(|| refused(GpuClaimRefusal::NoAddress))?;
        let gpu = format!("coral-gpu-{gpu}");
        match SHARED.load(Ordering::SeqCst) {
            0 => Self::alone(&gpu),
            bytes => Self::beside_testers(gpu, bytes),
        }
        .map_err(refused)
    }

    /// The GPU for this session alone. No tester takes a place while the GPU's own name is held, so
    /// those that are on it are seen.
    fn alone(gpu: &str) -> Result<Self, GpuClaimRefusal> {
        let own = hold(gpu)?;
        for place in 0..TESTERS {
            if hold_if_free(&format!("{gpu}-tester-{place}"))?.is_none() {
                return Err(GpuClaimRefusal::HasTesters);
            }
        }
        Ok(GpuClaim {
            names: vec![own],
            shared: None,
        })
    }

    /// A place among the GPU's testers, one a process. Its memory is still to be claimed
    /// ([`GpuClaim::take_memory`]).
    fn beside_testers(gpu: String, bytes: u64) -> Result<Self, GpuClaimRefusal> {
        let end = Instant::now() + TURN;
        let turn = loop {
            match hold_if_free(&gpu)? {
                Some(turn) => break turn,
                None if Instant::now() >= end => return Err(GpuClaimRefusal::Held),
                None => std::thread::sleep(Duration::from_millis(2)),
            }
        };
        let process = hold(&format!("{gpu}-process-{}", std::process::id()))?;
        for place in 0..TESTERS {
            if let Some(place) = hold_if_free(&format!("{gpu}-tester-{place}"))? {
                drop(turn);
                return Ok(GpuClaim {
                    names: vec![process, place],
                    shared: Some((gpu, bytes)),
                });
            }
        }
        Err(GpuClaimRefusal::Full)
    }

    /// Whether this session is one of the GPU's testers.
    pub(crate) fn is_shared(&self) -> bool {
        self.shared.is_some()
    }

    /// **A tester's memory of a GPU that has `total` bytes**: as many free pieces of it as hold
    /// what the tester asks for. Refused if there are not so many. A session alone claims none.
    pub(crate) fn take_memory(&mut self, total: u64) -> Result<(), GpuClaimRefusal> {
        let Some((gpu, asked)) = &self.shared else {
            return Ok(());
        };
        let mut left = asked.div_ceil(PIECE);
        for piece in 0..total / PIECE {
            if left == 0 {
                break;
            }
            if let Some(held) = hold_if_free(&format!("{gpu}-piece-{piece}"))? {
                self.names.push(held);
                left -= 1;
            }
        }
        match left {
            0 => Ok(()),
            _ => Err(GpuClaimRefusal::Memory {
                asked: *asked,
                total,
            }),
        }
    }

    /// Hold the GPU until the process ends.
    pub(crate) fn keep(self) {
        std::mem::forget(self);
    }
}

/// **The GPU at PCI address `text`** (`domain:bus:device.function`, all hexadecimal: 4 to 8 digits,
/// 2, 2 and 1), as its domain in 8 digits, its bus and its device, in lower case; the function is
/// not part of it. `None` for any other text.
fn gpu_of(text: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(text).ok()?.to_ascii_lowercase();
    let (address, function) = text.split_once('.')?;
    let parts: Vec<&str> = address.split(':').collect();
    let &[domain, bus, device] = parts.as_slice() else {
        return None;
    };
    let hex = |s: &str, digits: std::ops::RangeInclusive<usize>| {
        digits.contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
    };
    let is_address =
        hex(domain, 4..=8) && hex(bus, 2..=2) && hex(device, 2..=2) && hex(function, 1..=1);
    is_address.then(|| format!("{domain:0>8}:{bus}:{device}"))
}

impl std::fmt::Display for GpuClaimRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuClaimRefusal::AddressRead(code) => {
                write!(f, "the driver's read of its PCI address returned {code}")
            }
            GpuClaimRefusal::NoAddress => write!(f, "the driver gave no PCI address for it"),
            GpuClaimRefusal::Held => {
                write!(
                    f,
                    "another process, or another session of this one, holds the claim on it: stop that one first, or use another GPU"
                )
            }
            GpuClaimRefusal::HasTesters => write!(f, "kernel testers are on it"),
            GpuClaimRefusal::Full => write!(f, "{TESTERS} kernel testers are on it"),
            GpuClaimRefusal::Memory { asked, total } => write!(
                f,
                "a kernel tester asks for {asked} of its {total} bytes, and the others on it leave less"
            ),
            GpuClaimRefusal::Socket(e) => write!(f, "its claim could not be made: {e}"),
        }
    }
}
