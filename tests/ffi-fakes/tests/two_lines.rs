//! **A capture of two lines on the pretend driver**: forked and joined by events, as a server's
//! step would be, with the edges that it reads back, the vendors' refusals, and a replay in which a
//! wait that is left out gives other bytes.
//!
//! What it does not show: that a card does the same. That is `tests/hardware/pairs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use coral_ffi_fakes::cuda::recording_syms;
use coral_ffi_fakes::graph::{calls_beside, register_params, second_line_first};
use std::ffi::{c_int, CString};
use std::ptr::null_mut;
use std::sync::{Mutex, MutexGuard};

/// The driver's list of loads is one for the process.
static ONE: Mutex<()> = Mutex::new(());

/// `add(to, from, x)`: `*to = *from * 2 + x`, on whole numbers.
fn body(l: &Launched<'_>) -> Result<(), String> {
    let [to, from, x] = [0, 1, 2].map(|i| l.word(i));
    let (to, from, x) = (to.ok_or("to")?, from.ok_or("from")?, x.ok_or("x")?);
    let was = u64::from_le_bytes(
        read(l.device, from, 8)?
            .try_into()
            .map_err(|_| "eight bytes")?,
    );
    write(l.device, to, &(was.wrapping_mul(2) + x).to_le_bytes())
}

struct Gpu {
    s: CoreSyms,
    add: Handle,
    lines: [Handle; 2],
    memory: u64,
    _alone: MutexGuard<'static, ()>,
}

impl Gpu {
    fn new() -> Self {
        let alone = ONE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        second_line_first();
        let s = recording_syms();
        register_params("two_lines_add", &[8, 8, 8]);
        give_body("two_lines_add", body);
        let (mut module, mut add, mut lines, mut memory) =
            (null_mut(), null_mut(), [null_mut(); 2], null_mut());
        let name = CString::new("two_lines_add").expect("a name");
        // SAFETY: the fake's entry points, each with a live out pointer.
        unsafe {
            assert_eq!(
                (s.module_load_data)(&mut module, c"code".as_ptr().cast()),
                0
            );
            assert_eq!((s.module_get_function)(&mut add, module, name.as_ptr()), 0);
            for l in &mut lines {
                assert_eq!((s.stream_create_with_flags)(l, 1), 0);
            }
            assert_eq!((s.malloc)(&mut memory, 4096), 0);
        }
        let gpu = Self {
            s,
            add,
            lines,
            memory: memory as u64,
            _alone: alone,
        };
        for i in 0..8 {
            gpu.put(i, 0);
        }
        gpu
    }
    fn at(&self, i: u64) -> u64 {
        self.memory + 8 * i
    }
    fn put(&self, i: u64, x: u64) {
        write(0, self.at(i), &x.to_le_bytes()).expect("the fake's memory");
    }
    fn get(&self, i: u64) -> u64 {
        u64::from_le_bytes(
            read(0, self.at(i), 8)
                .expect("the fake's memory")
                .try_into()
                .expect("eight bytes"),
        )
    }
    /// `word[to] = word[from] * 2 + x` on line `line`.
    fn add(&self, line: usize, to: u64, from: u64, x: u64) {
        let mut words = [self.at(to), self.at(from), x];
        let mut params = words.each_mut().map(|w| std::ptr::from_mut(w).cast());
        // SAFETY: three parameters of eight bytes, which live through the call.
        let r = unsafe {
            (self.s.launch_kernel)(
                self.add,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                self.lines[line],
                params.as_mut_ptr(),
                null_mut(),
            )
        };
        assert_eq!(r, 0);
    }
    /// An event behind what line `line` stands behind.
    fn told(&self, line: usize) -> Handle {
        let mut e = null_mut();
        // SAFETY: a live out pointer, and an event and a stream of the fake.
        unsafe {
            assert_eq!((self.s.event_create_with_flags)(&mut e, 0), 0);
            assert_eq!((self.s.event_record)(e, self.lines[line]), 0);
        }
        e
    }
    fn waits(&self, line: usize, e: Handle) -> c_int {
        // SAFETY: a stream and an event of the fake.
        unsafe { (self.s.stream_wait_event)(self.lines[line], e, 0) }
    }
    fn begin(&self, line: usize) {
        // SAFETY: a stream of the fake.
        assert_eq!(
            unsafe { (self.s.stream_begin_capture)(self.lines[line], 0) },
            0
        );
    }
    fn end(&self, line: usize) -> Result<Handle, c_int> {
        let mut g = null_mut();
        // SAFETY: a live out pointer.
        match unsafe { (self.s.stream_end_capture)(self.lines[line], &mut g) } {
            0 => Ok(g),
            refused => Err(refused),
        }
    }
    /// The edges of `g`, by the places of its nodes.
    fn edges(&self, g: Handle) -> Vec<(usize, usize)> {
        let (mut nodes, mut n) = ([null_mut(); 64], 64);
        // SAFETY: an array of as many places as `n` says.
        assert_eq!(
            unsafe { (self.s.graph_get_nodes)(g, nodes.as_mut_ptr(), &mut n) },
            0
        );
        let place = |h: usize| {
            nodes[..n]
                .iter()
                .position(|x| *x as usize == h)
                .expect("a node of the graph")
        };
        // SAFETY: a live captured graph of this fake.
        let all = unsafe { self.s.graph_get_edges.read(g) }.expect("its edges");
        let mut all: Vec<_> = all
            .into_iter()
            .map(|(a, b, _)| (place(a as usize), place(b as usize)))
            .collect();
        all.sort_unstable();
        all
    }
    fn replay(&self, g: Handle) {
        let mut exec = null_mut();
        // SAFETY: a live graph, a live out pointer, a stream of the fake.
        unsafe {
            assert_eq!(coral_ffi_fakes::cuda::instantiate(&mut exec, g, 0), 0);
            assert_eq!((self.s.graph_launch)(exec, self.lines[0]), 0);
        }
    }
    /// Word 1 on line 0, words 2 and 3 on line 1 with word 3 made of word 1, word 4 on line 0
    /// behind both; the wait of word 3 for word 1 is made if `waits`.
    fn two_lines(&self, waits: bool) -> Handle {
        self.begin(0);
        let start = self.told(0);
        assert_eq!(self.waits(1, start), 0);
        self.add(0, 1, 0, 10);
        let one = self.told(0);
        self.add(1, 2, 0, 100);
        if waits {
            assert_eq!(self.waits(1, one), 0);
        }
        self.add(1, 3, 1, 1000);
        let last = self.told(1);
        assert_eq!(self.waits(0, last), 0);
        self.add(0, 4, 3, 1);
        self.end(0).expect("a graph")
    }
}

#[test]
fn a_fork_and_a_join_are_edges_and_the_bytes_are_those_of_the_order() {
    let gpu = Gpu::new();
    let g = gpu.two_lines(true);
    // Nothing between word 1 and word 2; word 3 behind both; word 4 behind its own line's word 1
    // and the other's word 3.
    assert_eq!(gpu.edges(g), [(0, 2), (0, 3), (1, 2), (2, 3)]);
    // Word 2 may run beside word 1, and nothing else beside what was captured before it.
    assert_eq!(calls_beside().last(), Some(&(4, 1)));
    gpu.put(0, 7);
    gpu.replay(g);
    assert_eq!([1, 2, 3, 4].map(|i| gpu.get(i)), [24, 114, 1048, 2097]);
}

/// The control of the test above: the same without one wait. The second line runs first, so word 3
/// is made of the old word 1.
#[test]
fn a_wait_that_is_left_out_gives_other_bytes() {
    let gpu = Gpu::new();
    let g = gpu.two_lines(false);
    assert_eq!(gpu.edges(g), [(0, 3), (1, 2), (2, 3)]);
    assert_eq!(calls_beside().last(), Some(&(4, 2)));
    gpu.put(0, 7);
    gpu.replay(g);
    assert_eq!([1, 2, 3, 4].map(|i| gpu.get(i)), [24, 114, 1000, 2001]);
}

#[test]
fn a_line_that_is_not_joined_refuses_the_graph_and_both_streams_are_free_again() {
    let gpu = Gpu::new();
    gpu.begin(0);
    let start = gpu.told(0);
    assert_eq!(gpu.waits(1, start), 0);
    gpu.add(0, 1, 0, 1);
    gpu.add(1, 2, 0, 2);
    assert_eq!(gpu.end(0), Err(904));
    // Neither captures any more: a launch runs at once.
    gpu.put(0, 7);
    gpu.add(1, 2, 0, 2);
    assert_eq!(gpu.get(2), 16);
    gpu.begin(1);
    assert!(gpu.end(1).is_ok());
}

#[test]
fn a_wait_across_two_captures_and_an_end_on_the_second_line_are_refused() {
    let gpu = Gpu::new();
    gpu.begin(0);
    gpu.add(0, 1, 0, 1);
    let one = gpu.told(0);
    gpu.begin(1);
    assert_eq!(gpu.waits(1, one), 902);
    assert!(gpu.end(1).is_ok());
    assert_eq!(gpu.waits(1, one), 0);
    assert_eq!(gpu.end(1), Err(903));
    let g = gpu
        .end(0)
        .expect("a line that has no node of its own needs no join");
    assert_eq!(gpu.edges(g), []);
    // The event's capture is over.
    assert_ne!(gpu.waits(1, one), 0);
}
