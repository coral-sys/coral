//! **What surrounds the plugin's library**: the variables are gone before it looks, but for a short
//! list; a second thread, a variable of the loader and another shared object are refused. Each case
//! is a process of its own, with one thread.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test: it fails loudly"
)]
mod alone;

use coral_driver_pjrt::client::surroundings::{HELD_ON_V5E, HELD_ON_V6E};
use coral_driver_pjrt::client::surroundings::KEPT;
use coral_driver_pjrt::library::{Pjrt, PluginCalls};
use std::ffi::{c_char, c_int, c_void, CString, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

/// A plugin that writes the process's variables into a file when it is loaded and into another when
/// it is initialized, and leaves a file when its client is closed. With `BRINGS`
/// it loads that library as its client is made, and with `LATE` as it makes a program. A program
/// has no device and no output.
const STUB: &str = r#"
#include <dlfcn.h>
#include <fcntl.h>
#include <stddef.h>
#include <string.h>
#include <unistd.h>
extern char **environ;
typedef struct { size_t size; void *ext; size_t vsize; void *vext; int major, minor; void *f[138]; } Api;
typedef struct { size_t size; void *ext; void *in[6]; void *client; void *more[2]; } Create;
typedef struct { size_t size; void *ext; void *client; void **devices; size_t count; } Devices;
typedef struct { size_t size; void *ext; void *in[4]; void *program; } Compile;
typedef struct { size_t size; void *ext; void *loaded; void *program; } Of;
static int object;
static void mark(const char *path) { close(open(path, O_CREAT | O_WRONLY, 0600)); }
static void tell(const char *path) {
  int f = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
  for (char **v = environ; v && *v; v++) { if (write(f, *v, strlen(*v) + 1) < 0) break; }
  close(f); }
__attribute__((constructor)) static void load(void) { tell(LOADED); }
static void *begin(void *args) { (void)args; tell(BEGUN); return NULL; }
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
  [0] = nothing, [1] = nothing, [2] = fine, [3] = begin, [10] = create, [11] = destroy, [16] = devices,
  [20] = compile, [40] = fine, [50] = unload, [51] = program, [52] = fine, [90] = fine, [91] = fine } };
const Api *GetPjrtApi(void) { return &api; }
"#;

/// What the child says when all went well.
const GOOD: &str = "made, a program, a program, Ok(())";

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
        for name in ["loaded", "begun", "closed", "unloaded"] {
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
                ("BEGUN", "begun"),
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

    /// The names and values that the library found when it wrote `file`.
    fn found(&self, file: &str) -> Vec<(String, Vec<u8>)> {
        let all = std::fs::read(self.path(file)).unwrap();
        let of = |v: &[u8]| {
            let at = v.iter().position(|b| *b == b'=').unwrap();
            let name = String::from_utf8(v[..at].to_vec()).unwrap();
            (name, v[at + 1..].to_vec())
        };
        all.split(|b| *b == 0)
            .filter(|v| !v.is_empty())
            .map(of)
            .collect()
    }
}

/// What the child does: `how` is what it loads first, if anything, and the plugin that it opens.
fn open_as(how: &str) {
    let (target, how) = how.split_once(' ').unwrap_or(("tpu:v5e", how));
    let (first, plugin) = how.split_once('|').unwrap();
    if first == "thread" {
        std::thread::spawn(std::thread::park);
    } else if !first.is_empty() {
        let first = CString::new(first).unwrap();
        // SAFETY: a library of this test that does nothing when it is loaded.
        assert!(!unsafe { dlopen(first.as_ptr(), 2) }.is_null());
    }
    let bytes = std::fs::read(plugin).unwrap();
    match Pjrt::open(&bytes, &coral_tcb::digest::sha256(&bytes), target) {
        Ok(client) => {
            // The second program is asked as the first one was.
            let programs = [(); 2].map(|()| match client.compile(b"", &[]) {
                Ok(_) => "a program".to_string(),
                Err(why) => why.to_string(),
            });
            println!(
                "\nsaid: made, {}, {:?}",
                programs.join(", "),
                client.close()
            );
        }
        Err(why) => println!(
            "\nsaid: {why}; planted: {}",
            std::env::var_os("MADE_UP").is_some()
        ),
    }
}

/// What a process says that begins with what the machine sets, and `set`.
fn says(how: &str, set: &[(&str, &str)]) -> String {
    says_without(how, None, set)
}

fn says_without(how: &str, without: Option<&str>, set: &[(&str, &str)]) -> String {
    let set: Vec<_> = set.iter().map(|(n, v)| (*n, OsStr::new(*v))).collect();
    says_on(HELD_ON_V5E, how, without, &set)
}

/// The same on the machine that sets `held`.
fn says_on(
    held: &[(&str, &str)],
    how: &str,
    without: Option<&str>,
    set: &[(&str, &OsStr)],
) -> String {
    says_and_tells(held, how, without, set).0
}

/// What it says, and what it tells on stderr.
fn says_and_tells(
    held: &[(&str, &str)],
    how: &str,
    without: Option<&str>,
    set: &[(&str, &OsStr)],
) -> (String, String) {
    let out = alone::start_on(held, how, without, set);
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let why = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}{why}");
    let line = said.lines().find_map(|l| l.strip_prefix("said: "));
    let line = line.unwrap_or_else(|| panic!("the child says nothing: {said}"));
    (line.to_string(), why.into_owned())
}

/// The library finds the variables of the list and of the machine, with their values, and no other:
/// neither when it is loaded nor when it is initialized.
fn the_variables_are_gone_before_the_library_looks(folder: &Folder, plugin: &str) {
    for held in [HELD_ON_V5E, HELD_ON_V6E] {
        let target = if held == HELD_ON_V5E {
            "tpu:v5e"
        } else {
            "tpu:v6e"
        };
        folder.clear();
        // One that the library is known to read, one that nobody listed, an empty one, one whose
        // value is no text, and one whose name only begins as a name of the list.
        let planted: [(&str, &[u8]); 5] = [
            ("XLA_FLAGS", b"--xla_made_up"),
            ("MADE_UP", b"1"),
            ("EMPTY_ONE", b""),
            ("NO_TEXT", b"\xff\xfe"),
            ("HOME_MADE", b"1"),
        ];
        let kept = KEPT
            .iter()
            .filter(|(name, _)| *name != "PATH" && *name != "TMPDIR");
        let set: Vec<_> = kept
            .map(|(name, _)| (*name, OsStr::new("kept")))
            .chain(planted.map(|(name, value)| (name, OsStr::from_bytes(value))))
            .collect();
        let how = format!("{target} {plugin}");
        let (said, told) = says_and_tells(held, &how, None, &set);
        assert_eq!(said, GOOD);
        // One line names all that went, and no value.
        assert_eq!(told.lines().count(), 1, "{told}");
        assert!(
            planted.iter().all(|(name, _)| told.contains(name)),
            "{told}"
        );
        assert!(
            !told.contains("--xla_made_up") && !told.contains("TPU_"),
            "{told}"
        );
        for file in ["loaded", "begun"] {
            let found = folder.found(file);
            for (name, value) in &found {
                let own = held.iter().find(|(n, _)| n == name);
                let listed = KEPT.iter().any(|(n, _)| n == name);
                assert!(own.is_some() || listed, "{file}: {name} is still there");
                if let Some((_, one)) = own {
                    assert_eq!(value, one.as_bytes(), "{file}: {name}");
                } else if name != "PATH" && name != "TMPDIR" {
                    assert_eq!(value, b"kept", "{file}: {name}");
                }
            }
            let has = |name: &str| found.iter().any(|(n, _)| n == name);
            assert!(held.iter().all(|(name, _)| has(name)), "{file}: {found:?}");
            assert!(
                has("HOME") && has("LANG") && has("TPU_WORKER_HOSTNAMES"),
                "{file}"
            );
        }
    }
}

/// A refusal leaves the variables as they were, and nothing of the library ran.
fn a_process_that_is_not_fit_is_refused(folder: &Folder, plugin: &str) {
    let planted = ("MADE_UP", "1");
    let other = folder.text("other.so");
    let refused = |words: String, begins: &str| {
        assert!(words.starts_with(begins), "{begins}: {words}");
        assert!(words.ends_with("; planted: true"), "{words}");
        assert!(!folder.has("loaded"), "{begins}: the library ran");
    };
    folder.clear();
    // A second thread.
    let words = says(&format!("thread{plugin}"), &[planted]);
    assert!(words.contains("with 2 threads running"), "{words}");
    refused(words, "");
    // What the machine sets, with another value and absent.
    for (name, value) in HELD_ON_V5E {
        let another = format!("{value}1");
        refused(
            says(plugin, &[(name, &another), planted]),
            &format!("{name} is set to another"),
        );
        refused(
            says_without(plugin, Some(name), &[planted]),
            &format!("{name} is not set"),
        );
    }
    // The other kind of chip, by the variable that names it, and a kind that nobody knows.
    for (target, own, other) in [
        ("tpu:v5e", HELD_ON_V5E, HELD_ON_V6E),
        ("tpu:v6e", HELD_ON_V6E, HELD_ON_V5E),
    ] {
        let planted = [("MADE_UP", OsStr::new("1"))];
        let words = says_on(other, &format!("{target} {plugin}"), None, &planted);
        refused(words, "TPU_ACCELERATOR_TYPE is ");
        let words = says_on(own, &format!("tpu:v7 {plugin}"), None, &planted);
        assert!(words.contains("chips of tpu:v7"), "{words}");
        refused(words, "");
    }
    // The loader's variables, which did their work already, the one that names another library, and
    // a name that cannot be taken out.
    for (name, value) in [
        ("LD_PRELOAD", other.as_str()),
        ("LD_LIBRARY_PATH", "/nowhere"),
        ("LD_AUDIT", "/nowhere/audit.so"),
        ("TPU_LIBRARY_PATH", "/nowhere/libtpu.so"),
    ] {
        let words = says(plugin, &[(name, value), planted]);
        assert!(words.contains(name), "{name}: {words}");
        refused(words, "");
    }
    let words = says(plugin, &[("=MADE", "1"), planted]);
    assert!(words.contains("equals sign"), "{words}");
    refused(words, "");
    assert_eq!(says(plugin, &[("LD_PRELOAD", "")]), GOOD);
}

fn a_foreign_shared_object_is_refused(folder: &Folder, plugin: &str) {
    let other = folder.text("other.so");
    // There before the plugin, or brought by it: the client is closed again.
    for how in [
        format!("{other}{plugin}"),
        format!("|{}", folder.text("brings.so")),
    ] {
        folder.clear();
        let words = says(&how, &[]);
        let begins = format!("{other} is loaded");
        assert!(words.starts_with(&begins), "{words}");
        assert!(folder.has("closed"), "the client is not left open");
    }
    // One that comes with the first program: that program is unloaded, and the next one is refused
    // as well.
    folder.clear();
    let words = says(&format!("|{}", folder.text("late.so")), &[]);
    let begins = format!("made, {other} is loaded");
    assert!(words.starts_with(&begins), "{words}");
    let told = words.matches("is loaded in this process").count();
    assert_eq!(told, 2, "{words}");
    assert!(folder.has("unloaded") && folder.has("closed"));
}

fn main() {
    if let Some(how) = alone::child() {
        return open_as(&how);
    }
    let folder = Folder::made();
    let plugin = format!("|{}", folder.text("plugin.so"));
    the_variables_are_gone_before_the_library_looks(&folder, &plugin);
    println!("test the_variables_are_gone_before_the_library_looks ... ok");
    a_process_that_is_not_fit_is_refused(&folder, &plugin);
    println!("test a_process_that_is_not_fit_is_refused ... ok");
    a_foreign_shared_object_is_refused(&folder, &plugin);
    println!("test a_foreign_shared_object_is_refused ... ok");
    std::fs::remove_dir_all(&folder.0).unwrap();
}
