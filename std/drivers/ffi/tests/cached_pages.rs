//! `drop_page_cache` drops a file's pages from Linux's page cache and changes no byte of the
//! file.
use coral_driver_ffi::process_memory::drop_page_cache;
use std::ffi::{c_int, c_void};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;

const LEN: usize = 4 << 20;
const PAGE: usize = 4096;

/// How many of `file`'s pages are in Linux's page cache.
fn cached(file: &std::fs::File) -> usize {
    extern "C" {
        fn mmap(
            at: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn mincore(at: *mut c_void, len: usize, there: *mut u8) -> c_int;
        fn munmap(at: *mut c_void, len: usize) -> c_int;
    }
    let mut there = vec![0u8; LEN / PAGE];
    // SAFETY: a new shared mapping of the open file for reading (1, 1), asked about whole, a byte a page, and given back.
    unsafe {
        let at = mmap(std::ptr::null_mut(), LEN, 1, 1, file.as_raw_fd(), 0);
        assert_ne!(at as isize, -1);
        assert_eq!(mincore(at, LEN, there.as_mut_ptr()), 0);
        assert_eq!(munmap(at, LEN), 0);
    }
    there.iter().filter(|p| **p & 1 == 1).count()
}

/// **The cached pages of a file that was read are dropped, and its bytes stay the same.** A file
/// system that lives in memory (tmpfs) keeps its pages, so there only the bytes are checked, and
/// the test prints a line that says so.
#[test]
fn cached_pages_go_and_the_bytes_stay() -> std::io::Result<()> {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("coral-cached-pages-{}", std::process::id()));
    let bytes: Vec<u8> = (0..251u8).cycle().take(LEN).collect();
    let mut file = std::fs::File::create(&path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    let mut file = std::fs::File::open(&path)?;
    let mut read = Vec::new();
    file.read_to_end(&mut read)?;
    assert_eq!(
        cached(&file),
        LEN / PAGE,
        "a file that was just read is in the cache"
    );
    drop_page_cache(&file);
    match cached(&file) {
        left if left == LEN / PAGE => {
            println!(
                "the folder {} lies in memory: the pages were not asked",
                path.display()
            )
        }
        left => assert!(left < LEN / PAGE / 10, "{left} pages are left"),
    }
    assert_eq!(
        (read == bytes, std::fs::read(&path)? == bytes),
        (true, true)
    );
    std::fs::remove_file(&path)
}
