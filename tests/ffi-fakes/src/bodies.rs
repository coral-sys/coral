//! **What a fake kernel does** ([`give_body`]): the fake runs no kernel, except one that a test
//! gave a body, a Rust function that gets the launch's arguments as the vendor got them and reads
//! and writes the fake device's memory through [`read()`] and [`write()`]. It runs at each launch,
//! and at each replay of a graph that captured one. A body says nothing about the kernel whose name
//! it has: it lets a test see where the words go that a launch leaves.
use crate::recorder::allocation_of;
use crate::test_support::current_device;
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::Mutex;

/// One launch, as its kernel sees it.
pub struct Launched<'a> {
    /// The GPU it runs on.
    pub device: c_int,
    /// The launch grid.
    pub grid: [u32; 3],
    /// The bytes of each argument, at the sizes registered for the symbol
    /// ([`crate::graph::register_params`]).
    pub args: &'a [Box<[u8]>],
}

impl Launched<'_> {
    /// Argument `i`, one of 8 bytes.
    pub fn word(&self, i: usize) -> Option<u64> {
        let bytes: &[u8] = self.args.get(i)?;
        bytes.try_into().ok().map(u64::from_le_bytes)
    }
}

/// A kernel's body. An error is printed, and the launch fails.
pub type Body = fn(&Launched<'_>) -> Result<(), String>;

static BODIES: Mutex<BTreeMap<String, Body>> = Mutex::new(BTreeMap::new());
/// The symbol of each function handle.
static NAMES: Mutex<BTreeMap<u64, String>> = Mutex::new(BTreeMap::new());

/// What a launch returns whose body refused it (`hipErrorInvalidValue`).
pub const REFUSED: c_int = 1;

/// **Every later launch of `symbol` runs `body`**, on every GPU.
pub fn give_body(symbol: &str, body: Body) {
    if let Ok(mut b) = BODIES.lock() {
        b.insert(symbol.to_string(), body);
    }
}

/// Function handle `func` is a load of `symbol`.
pub(crate) fn name(func: u64, symbol: &str) {
    if let Ok(mut n) = NAMES.lock() {
        n.insert(func, symbol.to_string());
    }
}

/// Runs the body of `func`, when it has one: what the launch returns.
pub(crate) fn run(func: u64, grid: [u32; 3], args: &[Box<[u8]>]) -> c_int {
    let symbol = NAMES.lock().ok().and_then(|n| n.get(&func).cloned());
    let body = symbol
        .as_ref()
        .and_then(|s| BODIES.lock().ok()?.get(s).copied());
    let Some(body) = body else { return 0 };
    match body(&Launched {
        device: current_device(),
        grid,
        args,
    }) {
        Ok(()) => 0,
        Err(why) => {
            eprintln!("fake kernel {}: {why}", symbol.unwrap_or_default());
            REFUSED
        }
    }
}

/// **The `len` bytes at `addr`** of GPU `device`, as a kernel on it would read them.
///
/// # Errors
/// They do not lie in one live allocation of that GPU.
pub fn read(device: c_int, addr: u64, len: usize) -> Result<Vec<u8>, String> {
    match allocation_of(addr) {
        Some((base, held, on)) if on == device && addr - base + len as u64 <= held as u64 => {
            let mut out = vec![0; len];
            // SAFETY: the range lies in a live allocation, which is host memory here.
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), len) };
            Ok(out)
        }
        _ => Err(format!(
            "{len} bytes at {addr:#x} on GPU {device}: in no one live allocation there"
        )),
    }
}

/// **Writes `bytes` at `addr`**, as a kernel on GPU `device` would.
///
/// # Errors
/// They do not lie in one live allocation of that GPU.
pub fn write(device: c_int, addr: u64, bytes: &[u8]) -> Result<(), String> {
    match allocation_of(addr) {
        Some((base, len, on)) if on == device && addr - base + bytes.len() as u64 <= len as u64 => {
            // SAFETY: the range lies in a live allocation, which is host memory here.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len()) };
            Ok(())
        }
        Some((base, len, on)) => Err(format!(
            "{} bytes at {addr:#x} on GPU {device}: the allocation there is {len} bytes at {base:#x} on GPU {on}",
            bytes.len()
        )),
        None => Err(format!("{} bytes at {addr:#x}: in no live device allocation", bytes.len())),
    }
}
