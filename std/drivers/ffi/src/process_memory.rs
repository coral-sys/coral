//! **Requests to Linux about the process's host memory**: keep all of it resident (trust assumption
//! `host-lock`), and drop a file's cached pages. This crate locks each block of host memory that it
//! maps for a GPU (`mem::blocks`), but the vendor's libraries map memory of their own for the GPUs,
//! which none of our code sees. When Linux swaps a page of that out, ROCm stops all of the
//! process's work on the GPUs until the page is back.

/// `MCL_CURRENT | MCL_ONFAULT` of `<sys/mman.h>`: lock what is mapped at the call, each page once
/// it is resident. `MCL_FUTURE` is left out, so a later mapping is not locked, and none can fail
/// because of the lock.
const ALL_AS_IT_COMES: std::ffi::c_int = 1 | 4;

/// **Asks Linux to keep in memory all that this process has mapped at the call.** A server asks
/// once, when it is ready: by then the vendor's libraries have mapped their memory, and the weight
/// files are no longer mapped. A hint to the machine: nothing proved rests on it.
///
/// # Errors
/// Why Linux refused, most often that the process may not lock that much memory (`ulimit -l`).
/// Nothing has changed then.
pub fn keep_in_memory() -> Result<(), String> {
    extern "C" {
        // `<sys/mman.h>`.
        fn mlockall(flags: std::ffi::c_int) -> std::ffi::c_int;
    }
    // SAFETY: the call reads and writes no memory of the process and moves none.
    match unsafe { mlockall(ALL_AS_IT_COMES) } {
        0 => Ok(()),
        _ => Err(format!(
            "mlockall: {} (ulimit -l says how much it may lock)",
            std::io::Error::last_os_error()
        )),
    }
}

/// `POSIX_FADV_DONTNEED` of `<fcntl.h>`.
const DONT_NEED: std::ffi::c_int = 4;

/// **Asks Linux to drop the pages of `file` from its page cache.** After a file has been read
/// whole, its bytes are in the host's memory twice, and when a memory node is full, Linux takes new
/// memory from the other node before it drops such pages. A hint to the machine, and never an
/// error: no byte of the file or of the process changes, and a later read of the file goes to the
/// disk.
pub fn drop_page_cache(file: &std::fs::File) {
    extern "C" {
        // `<fcntl.h>`: `off_t` has 64 bits on every host that a server runs on.
        fn posix_fadvise(
            file: std::ffi::c_int,
            from: i64,
            len: i64,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    // SAFETY: an open file's own number, for this call alone; the call reads and writes no memory of the process.
    let _hint = unsafe { posix_fadvise(std::os::fd::AsRawFd::as_raw_fd(file), 0, 0, DONT_NEED) };
}
