//! **The plugin leaves no handler for the signals that ask the process to end, and keeps its own
//! for crashes.** This file has one test, for it changes what the whole process does at a signal.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test: it fails loudly"
)]
mod alone;

use coral_driver_pjrt::client::{Plugin, PjrtClient};
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};

/// A plugin that sets a handler for each of the signals below when it is loaded, when it is
/// initialized and when its client is made, each time another one.
const STUB: &str = r#"
#include <signal.h>
#include <stddef.h>
typedef struct { size_t size; void *ext; size_t vsize; void *vext; int major, minor; void *f[138]; } Api;
typedef struct { size_t size; void *ext; void *error; const char *text; size_t length; } Message;
typedef struct { size_t size; void *ext; void *error; int code; } Code;
typedef struct { size_t size; void *ext; void *in[6]; void *client; void *more[2]; } Create;
typedef struct { size_t size; void *ext; void *client; void **devices; size_t count; } Devices;
static int object;
static void loaded(int s) { (void)s; }
static void begun(int s) { (void)s; (void)&object; }
static void made(int s) { (void)s; object = 1; }
static void set(void (*handler)(int)) {
  signal(SIGHUP, handler); signal(SIGINT, handler); signal(SIGQUIT, handler);
  signal(SIGTERM, handler); signal(SIGSEGV, handler);
}
__attribute__((constructor)) static void load(void) { set(loaded); }
static void destroy(void *args) { (void)args; }
static void message(Message *m) { m->text = "no chip here"; m->length = 12; }
static void *code(Code *c) { c->code = 14; return NULL; }
static void *initialize(void *args) { (void)args; set(begun); return FAILS == 1 ? &object : NULL; }
static void *create(Create *a) { set(made); a->client = &object; return FAILS == 2 ? &object : NULL; }
static void *none(void *args) { (void)args; return NULL; }
static void *devices(Devices *a) { a->count = 0; return NULL; }
static Api api = { 1144, NULL, 24, NULL, 0, 120, {
  [0] = destroy, [1] = message, [2] = code, [3] = initialize, [10] = create, [11] = none, [16] = devices } };
const Api *GetPjrtApi(void) { return &api; }
"#;

const SIGSEGV: c_int = 11;
const SIGTERM: c_int = 15;
const ENDS: [c_int; 4] = [1, 2, 3, SIGTERM];

/// What a signal does: its handler, the signals that wait meanwhile, and its flags.
type Action = [usize; 3];

extern "C" {
    fn sigaction(signal: c_int, new: *const c_void, old: *mut [usize; 32]) -> c_int;
    fn signal(signal: c_int, handler: extern "C" fn(c_int)) -> usize;
}

/// The C library's own mark on an action that it set (`SA_RESTORER`). The default action gets it
/// when it is put back, and does the same with it.
const SET_BY_THE_LIBRARY: usize = 0x0400_0000;

fn action(of: c_int) -> Action {
    let mut now = [0; 32];
    // SAFETY: it changes nothing, and `now` is larger than what it writes.
    assert_eq!(unsafe { sigaction(of, std::ptr::null(), &mut now) }, 0);
    // The mask has 128 bytes, of which 8 are used, and then come the flags, of 4 bytes.
    [now[0], now[1], now[17] & 0xffff_ffff & !SET_BY_THE_LIBRARY]
}

fn set(of: c_int, handler: extern "C" fn(c_int)) {
    // SAFETY: a handler that does nothing, in memory as long as the process.
    unsafe { signal(of, handler) };
    assert_eq!(action(of)[0], handler as usize);
}

extern "C" fn first(_: c_int) {}
extern "C" fn second(got: c_int) {
    std::hint::black_box(got);
}

fn library(folder: &Path, fails: u8) -> PathBuf {
    let source = folder.join("stub.c");
    let library = folder.join(format!("stub{fails}.so"));
    std::fs::write(&source, STUB).unwrap();
    let made = std::process::Command::new("cc")
        .args(["-shared", "-fPIC", &format!("-DFAILS={fails}"), "-o"])
        .args([&library, &source])
        .output()
        .expect("the C compiler that links this test");
    let words = String::from_utf8_lossy(&made.stderr);
    assert!(made.status.success(), "{words}");
    library
}

fn open_file(at: &Path) -> Result<Plugin, coral_driver_pjrt::PjrtError> {
    let bytes = std::fs::read(at).unwrap();
    Plugin::open_plugin(&bytes, &coral_tcb::digest::sha256(&bytes), "tpu:v5e")
}

fn the_plugin_keeps_its_handlers_for_crashes_alone() {
    let folder = std::env::temp_dir().join(format!("pjrt-signals-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let good = library(&folder, 0);

    // The program's own handler for one of the signals, and the default for the others.
    set(SIGTERM, first);
    let before = ENDS.map(action);
    let crash = action(SIGSEGV);
    let plugin = open_file(&good).expect("the plugin opens");
    assert_eq!(ENDS.map(action), before, "after the open");
    let opened = action(SIGSEGV);
    assert_ne!(
        opened[0], crash[0],
        "the plugin's handler for crashes stays"
    );

    // The program sets another one between the open and the client.
    set(SIGTERM, second);
    let before = ENDS.map(action);
    let client = PjrtClient::create(plugin, &[]).expect("the client is made");
    assert_eq!(ENDS.map(action), before, "after the client is made");
    let made = action(SIGSEGV);
    assert_ne!(made[0], opened[0], "the client's handler for crashes stays");
    drop(client);

    // A plugin that sets its handlers and then fails leaves none either.
    let refused = open_file(&library(&folder, 1)).err();
    assert_eq!(refused.map(|e| e.code), Some(14));
    assert_eq!(ENDS.map(action), before, "after an open that failed");
    let plugin = open_file(&library(&folder, 2)).expect("the plugin opens");
    let refused = PjrtClient::create(plugin, &[]).err();
    assert_eq!(refused.map(|e| e.code), Some(14));
    assert_eq!(ENDS.map(action), before, "after a client that failed");
    std::fs::remove_dir_all(&folder).unwrap();
}

fn main() {
    alone::run(&[(
        "the_plugin_keeps_its_handlers_for_crashes_alone",
        the_plugin_keeps_its_handlers_for_crashes_alone,
    )]);
}
