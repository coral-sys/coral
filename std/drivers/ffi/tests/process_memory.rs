//! `keep_in_memory`, which asks Linux to keep the whole process in the host's memory. It has a test
//! binary of its own, since the lock covers everything that the process has mapped.
use coral_driver_ffi::process_memory::keep_in_memory;
use std::ffi::{c_int, c_void};

const PAGE: usize = 4096;

/// The first of two new pages. It has been written, so it is in memory; the second is not. An
/// inaccessible page lies on each side, so that Linux merges the two with no other mapping.
fn page() -> *mut u8 {
    extern "C" {
        fn mmap(
            at: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn mprotect(at: *mut c_void, len: usize, prot: c_int) -> c_int;
    }
    // SAFETY: a new private mapping of four pages without a file (2 | 0x20), which nobody may touch.
    let all = unsafe { mmap(std::ptr::null_mut(), 4 * PAGE, 0, 0x22, -1, 0) };
    assert_ne!(all as isize, -1);
    // SAFETY: the two pages in its middle, which are this test's own, may be read and written (1 | 2) before the first is.
    unsafe {
        let page = all.cast::<u8>().add(PAGE);
        assert_eq!(mprotect(page.cast(), 2 * PAGE, 3), 0);
        page.write_volatile(7);
        page
    }
}

/// The text of `/proc/self/<name>`.
fn read(name: &str) -> Result<String, String> {
    std::fs::read_to_string(format!("/proc/self/{name}")).map_err(|e| format!("{name}: {e}"))
}

/// The number after `what` in `/proc/self/<name>`, or `None` if no number stands there, such as
/// `unlimited`.
fn number(name: &str, what: &str) -> Result<Option<u64>, String> {
    let text = read(name)?;
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix(what))
        .ok_or(format!("{name} has no {what}"))?;
    Ok(line.split_whitespace().next().and_then(|n| n.parse().ok()))
}

/// How many kB of the mapping that holds `at` Linux keeps locked.
fn locked(at: *const u8) -> Result<u64, String> {
    let text = read("smaps")?;
    let holds = |l: &&str| {
        let range = l.split(' ').next().and_then(|r| r.split_once('-'));
        let of = |hex| usize::from_str_radix(hex, 16).ok();
        range.and_then(|(from, to)| Some((of(from)?..of(to)?).contains(&(at as usize))))
            == Some(true)
    };
    let mut behind = text.lines().skip_while(|l| !holds(l));
    let kb = behind
        .find_map(|l| l.strip_prefix("Locked:"))
        .ok_or("no mapping there")?;
    kb.trim()
        .trim_end_matches(" kB")
        .parse()
        .map_err(|e| format!("{kb}: {e}"))
}

/// **Memory already mapped is locked, and memory mapped later is not**, by Linux's own list
/// (`/proc/self/smaps`). If the process may lock less than it has mapped, Linux refuses, the error
/// says so, and nothing is locked: many hosts let a process lock 8 MiB, some none.
#[test]
fn the_process_stays_in_memory_or_says_why_not() -> Result<(), String> {
    let before = page();
    assert_eq!(locked(before)?, 0, "control: nothing is locked before");
    let kept = keep_in_memory();
    let later = page();
    assert_eq!(locked(later)?, 0, "a later mapping is not taken in");
    let Err(why) = kept else {
        assert_eq!(
            locked(before)?,
            4,
            "the page that was there, and none is brought in for it"
        );
        return Ok(());
    };
    // `unlimited` gives no number, and with it a refusal is a failure.
    let may =
        number("limits", "Max locked memory")?.ok_or(format!("refused without a limit: {why}"))?;
    let has = number("status", "VmSize:")?.ok_or("no size")? * 1024;
    assert!(
        may < has,
        "refused, though it may lock {may} bytes and has {has}: {why}"
    );
    let refused = if may == 0 {
        "(os error 1)"
    } else {
        "(os error 12)"
    };
    assert!(why.contains(refused), "{why}");
    assert_eq!(locked(before)?, 0, "refused, and nothing is locked");
    Ok(())
}
