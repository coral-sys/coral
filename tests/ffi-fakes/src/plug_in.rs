//! **Functions with the C types of a collective library's and of the plug-in's that stand in their
//! place**, for a test that asks which of them are called. Each answers its own number, so each has
//! an address of its own.
use std::ffi::{c_int, c_void};

use coral_driver_ffi::coll::CollEntries;
use coral_driver_ffi::coll_lib::{CollSymbols, UniqueId};
use coral_driver_ffi::Handle;

extern "C" fn id(_: *mut UniqueId) -> c_int {
    10
}
/// A join.
pub extern "C" fn join<const N: c_int>(_: *mut Handle, _: c_int, _: UniqueId, _: c_int) -> c_int {
    N
}
/// An abort.
pub extern "C" fn abort<const N: c_int>(_: Handle) -> c_int {
    N
}
/// An all-reduce, a reduce-scatter or a broadcast.
pub extern "C" fn reduce<const N: c_int>(
    _: *const c_void,
    _: Handle,
    _: usize,
    _: c_int,
    _: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    N
}
/// An all-gather.
pub extern "C" fn gather<const N: c_int>(
    _: *const c_void,
    _: Handle,
    _: usize,
    _: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    N
}
extern "C" fn send(_: *const c_void, _: usize, _: c_int, _: c_int, _: Handle, _: Handle) -> c_int {
    17
}
extern "C" fn recv(_: Handle, _: usize, _: c_int, _: c_int, _: Handle, _: Handle) -> c_int {
    18
}
/// One that takes nothing.
pub extern "C" fn nothing<const N: c_int>() -> c_int {
    N
}

/// The library's own functions.
pub fn librarys() -> CollSymbols {
    CollSymbols {
        get_unique_id: id,
        comm_init_rank: join::<11>,
        comm_abort: abort::<12>,
        calls: CollEntries {
            all_reduce: reduce::<13>,
            all_gather: gather::<14>,
            broadcast: reduce::<15>,
            reduce_scatter: reduce::<16>,
            send,
            recv,
            group_start: nothing::<19>,
            group_end: nothing::<20>,
        },
        by_library: None,
    }
}

/// Where the functions of `s` stand: join, abort, all-reduce, reduce-scatter, all-gather,
/// broadcast, and who made the last sum (0 for none).
pub fn addresses(s: &CollSymbols) -> [usize; 7] {
    let c = &s.calls;
    [
        s.comm_init_rank as usize,
        s.comm_abort as usize,
        c.all_reduce as usize,
        c.reduce_scatter as usize,
        c.all_gather as usize,
        c.broadcast as usize,
        s.by_library.map_or(0, |f| f as usize),
    ]
}
