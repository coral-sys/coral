//! **A process that would change the plugin's library is refused**: a variable of the loader or of
//! the library before anything of the library runs, and another shared object once the client is
//! made or its first program is loaded. Each case is a process of its own.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test: it fails loudly"
)]
mod alone;

use coral_driver_pjrt::client::surroundings::{HELD_ON_V5E, HELD_ON_V6E};
use coral_driver_pjrt::client::{surroundings, Plugin, PjrtClient};
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

/// A plugin that leaves a file when it is loaded, and one when its client is closed. With `BRINGS`
/// it loads that library as its client is made, and with `LATE` as it makes a program. A program
/// has no device and no output.
const STUB: &str = r#"
#include <dlfcn.h>
#include <fcntl.h>
#include <stddef.h>
#include <unistd.h>
typedef struct { size_t size; void *ext; size_t vsize; void *vext; int major, minor; void *f[138]; } Api;
typedef struct { size_t size; void *ext; void *in[6]; void *client; void *more[2]; } Create;
typedef struct { size_t size; void *ext; void *client; void **devices; size_t count; } Devices;
typedef struct { size_t size; void *ext; void *in[4]; void *program; } Compile;
typedef struct { size_t size; void *ext; void *loaded; void *program; } Of;
static int object;
static void mark(const char *path) { close(open(path, O_CREAT | O_WRONLY, 0600)); }
__attribute__((constructor)) static void load(void) { mark(LOADED); }
static void nothing(void *args) { (void)args; }
static void *fine(void *args) { (void)args; return NULL; }
static void *create(Create *a) {
#ifdef BRINGS
  if (!dlopen(BRINGS, RTLD_NOW)) return NULL;
#endif
  a->client = &object; return NULL; }
static void *destroy(void *args) { (void)args; mark(CLOSED); return NULL; }
static void *devices(Devices *a) { a->count = 0; return NULL; }
static void *compile(Compile *a) {
#ifdef LATE
  if (!dlopen(LATE, RTLD_NOW)) return NULL;
#endif
  a->program = &object; return NULL; }
static void *program(Of *a) { a->program = &object; return NULL; }
static void *unload(void *args) { (void)args; mark(UNLOADED); return NULL; }
static Api api = { 1144, NULL, 24, NULL, 0, 120, {
  [0] = nothing, [1] = nothing, [2] = fine, [3] = fine, [10] = create, [11] = destroy, [16] = devices,
  [20] = compile, [40] = fine, [50] = unload, [51] = program, [52] = fine, [90] = fine, [91] = fine } };
const Api *GetPjrtApi(void) { return &api; }
"#;

/// What the child says when all went well.
const GOOD: &str = "made, a program, a program, Ok(())";

const NAME: &str = "a_process_that_would_change_the_library_is_refused";

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
}

struct Folder(PathBuf);

impl Folder {
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn text(&self, name: &str) -> String {
        self.path(name).to_str().unwrap().to_string()
    }

    fn has(&self, name: &str) -> bool {
        self.path(name).exists()
    }

    /// The case begins: no file of the one before is left.
    fn clear(&self) {
        for name in ["loaded", "closed", "unloaded"] {
            std::fs::remove_file(self.path(name)).ok();
        }
    }

    fn library(&self, name: &str, text: &str, more: &[String]) {
        let source = self.path("source.c");
        std::fs::write(&source, text).unwrap();
        let made = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-o"])
            .args([&self.path(name), &source])
            .args(more)
            .output()
            .expect("the C compiler that links this test");
        assert!(
            made.status.success(),
            "{}",
            String::from_utf8_lossy(&made.stderr)
        );
    }

    fn made() -> Folder {
        let name = format!("pjrt-surroundings-{}", std::process::id());
        let folder = Folder(std::env::temp_dir().join(name));
        std::fs::create_dir_all(&folder.0).unwrap();
        folder.library("other.so", "int other(void) { return 1; }", &[]);
        let marks = |more: &[String]| {
            let mark = |k: &str, file| format!("-D{k}=\"{}\"", folder.text(file));
            let own = [
                ("LOADED", "loaded"),
                ("CLOSED", "closed"),
                ("UNLOADED", "unloaded"),
            ];
            [&own.map(|(k, file)| mark(k, file))[..], more].concat()
        };
        folder.library("plugin.so", STUB, &marks(&[]));
        let brings = format!("-DBRINGS=\"{}\"", folder.text("other.so"));
        folder.library("brings.so", STUB, &marks(&[brings]));
        let late = format!("-DLATE=\"{}\"", folder.text("other.so"));
        folder.library("late.so", STUB, &marks(&[late]));
        folder
    }
}

/// What the child does: `how` is what it loads first, if anything, and the plugin that it opens.
fn open_as(how: &str) {
    let (target, how) = how.split_once(' ').unwrap_or(("tpu:v5e", how));
    let (first, plugin) = how.split_once('|').unwrap();
    if !first.is_empty() {
        let first = CString::new(first).unwrap();
        // SAFETY: a library of this test that does nothing when it is loaded.
        assert!(!unsafe { dlopen(first.as_ptr(), 2) }.is_null());
    }
    let bytes = std::fs::read(plugin).unwrap();
    let opened = Plugin::open_plugin(&bytes, &coral_tcb::digest::sha256(&bytes), target)
        .map_err(|e| format!("open: {e}"));
    let client =
        opened.and_then(|p| PjrtClient::create(p, &[]).map_err(|e| format!("client: {e}")));
    match client {
        Ok(client) => {
            // The second program is asked as the first one was.
            let programs = [(); 2].map(|()| match client.compile("", &[]) {
                Ok(_) => "a program".to_string(),
                Err(why) => why.to_string(),
            });
            println!(
                "\nsaid: made, {}, {:?}",
                programs.join(", "),
                client.close()
            );
        }
        Err(why) => println!("\nsaid: {why}"),
    }
}

/// What a process says that begins with what the machine sets, and `set`.
fn says(how: &str, set: &[(&str, &str)]) -> String {
    says_without(how, None, set)
}

fn says_without(how: &str, without: Option<&str>, set: &[(&str, &str)]) -> String {
    says_on(HELD_ON_V5E, how, without, set)
}

/// The same on the machine that sets `held`.
fn says_on(
    held: &[(&str, &str)],
    how: &str,
    without: Option<&str>,
    set: &[(&str, &str)],
) -> String {
    let out = alone::start_on(held, NAME, how, without, set);
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{said}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = said.lines().find_map(|l| l.strip_prefix("said: "));
    line.unwrap_or_else(|| panic!("the child says nothing: {said}"))
        .to_string()
}

#[test]
fn a_process_that_would_change_the_library_is_refused() {
    if let Some(how) = alone::child() {
        return open_as(&how);
    }
    let folder = Folder::made();
    let plugin = format!("|{}", folder.text("plugin.so"));

    // As the machine sets it, it opens. Each of these with another value is refused, and without it
    // too.
    assert_eq!(says(&plugin, &[]), GOOD);
    for (name, value) in HELD_ON_V5E {
        for words in [
            says(&plugin, &[(name, &format!("{value}1"))]),
            says_without(&plugin, Some(name), &[]),
        ] {
            assert!(
                words.starts_with(&format!("open: {name} is ")),
                "{name}: {words}"
            );
        }
    }
    // Each kind of chip opens with its own machine's variables, and is refused with the other's, by
    // the variable that names the chip. A target that nobody knows opens on neither.
    for (target, own, other) in [
        ("tpu:v5e", HELD_ON_V5E, HELD_ON_V6E),
        ("tpu:v6e", HELD_ON_V6E, HELD_ON_V5E),
    ] {
        let how = format!("{target} {plugin}");
        assert_eq!(says_on(own, &how, None, &[]), GOOD, "{target}");
        let words = says_on(other, &how, None, &[]);
        assert!(
            words.starts_with("open: TPU_ACCELERATOR_TYPE is "),
            "{target}: {words}"
        );
        let words = says_on(own, &format!("tpu:v7 {plugin}"), None, &[]);
        assert!(words.contains("chips of tpu:v7"), "{words}");
    }
    let any: Vec<_> = surroundings::ALLOWED
        .iter()
        .map(|(name, _)| (*name, "x"))
        .collect();
    assert_eq!(says(&plugin, &any), GOOD);
    // Alone it opens, with variables that are nobody's concern.
    let words = says(
        &plugin,
        &[("LANG", "C"), ("LD_PRELOAD", ""), ("MY_XLA_FLAGS", "x")],
    );
    assert_eq!(words, GOOD);
    assert!(folder.has("loaded") && folder.has("closed"));

    // One variable of each kind, by its name and before anything of the library runs.
    let other = folder.text("other.so");
    for (name, value) in [
        ("LD_PRELOAD", other.as_str()),
        ("LD_LIBRARY_PATH", "/nowhere"),
        ("LD_AUDIT", "/nowhere/audit.so"),
        ("TPU_LIBRARY_PATH", "/nowhere/libtpu.so"),
        ("TPU_MADE_UP", "1"),
        ("LIBTPU_INIT_ARGS", "--made_up"),
        ("XLA_FLAGS", "--xla_made_up"),
        ("TF_XLA_FLAGS", "--made_up"),
        ("MEGASCALE_NUM_SLICES", "1"),
        ("HWLOC_XMLFILE", "/nowhere"),
        ("PJRT_MADE_UP", ""),
        ("ALLOW_MULTIPLE_LIBTPU_LOAD", "1"),
    ] {
        folder.clear();
        let words = says(&plugin, &[(name, value)]);
        assert!(
            words.starts_with("open: ") && words.contains(name),
            "{name}: {words}"
        );
        assert!(!folder.has("loaded"), "{name}: the library ran");
    }

    // A foreign object, there before the plugin or brought by it: the client is closed again.
    let before = format!("{other}{plugin}");
    for how in [before, format!("|{}", folder.text("brings.so"))] {
        folder.clear();
        let words = says(&how, &[]);
        assert!(
            words.starts_with(&format!("client: {other} is loaded")),
            "{words}"
        );
        assert!(folder.has("closed"), "the client is not left open");
    }
    // One that comes with the first program: that program is unloaded, and the next one is refused
    // as well.
    folder.clear();
    let words = says(&format!("|{}", folder.text("late.so")), &[]);
    assert!(
        words.starts_with(&format!("made, {other} is loaded")),
        "{words}"
    );
    assert_eq!(
        words.matches("is loaded in this process").count(),
        2,
        "{words}"
    );
    assert!(folder.has("unloaded") && folder.has("closed"));
    std::fs::remove_dir_all(&folder.0).unwrap();
}
