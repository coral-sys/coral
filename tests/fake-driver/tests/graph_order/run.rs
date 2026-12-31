//! **The run**: what the test does with the words of its environment, and its `main`.

#[cfg(coral_graph_probe)]
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Whether [`say`] says nothing now ([`quietly`]).
#[cfg(coral_graph_probe)]
static QUIET: AtomicBool = AtomicBool::new(false);

/// What `of` gives, with nothing said on the way: it was said before.
#[cfg(coral_graph_probe)]
pub fn quietly<T>(of: impl FnOnce() -> T) -> T {
    QUIET.store(true, Relaxed);
    let made = of();
    QUIET.store(false, Relaxed);
    made
}

/// Prints a line with the seconds since the start.
#[cfg(coral_graph_probe)]
pub fn say(what: &str) {
    if QUIET.load(Relaxed) {
        return;
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    // A run with a broken kernel says so in each line, so that none of them can be read as a right
    // kernel's.
    let planted = if crate::engine::planted::stands() {
        "PLANTED "
    } else {
        ""
    };
    println!(
        "[{:8.3} s] {planted}{what}",
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
    );
}

/// This program shares its GPUs with others of its kind, and takes at most `bytes` of the memory of
/// each (`share_gpus`): `SHARE_GPU=<GiB>` beside `QUALIFY=`, which says when that may be
/// (`decide::shared`).
#[cfg(coral_graph_probe)]
pub fn share(bytes: std::num::NonZeroU64) {
    #[expect(
        clippy::disallowed_methods,
        reason = "the one program that may share a GPU"
    )]
    coral_driver_ffi::share_gpus(bytes);
    say(&format!(
        "SHARED GPUs: up to {} GiB of each",
        bytes.get() >> 30
    ));
}

/// The whole test: `GRAPH_ORDER` holds the words that `coral` would be given, with spaces between;
/// on the fake GPU, those beside its own.
fn captured_graphs_leave_what_their_launches_leave() {
    #[cfg(not(coral_graph_probe))]
    panic!(
        "nothing was compared: build it with RUSTFLAGS=\"--cfg coral_graph_probe\", as README.md beside this file says"
    );
    #[cfg(coral_graph_probe)]
    {
        say("UNVERIFIED TEST BUILD: evidence for no kernel, no receipt and no claim");
        assert!(
            std::env::var_os("SHARE_GPU").is_none(),
            "SHARE_GPU goes with QUALIFY= alone: this way changes launches on purpose"
        );
        let words = std::env::var("GRAPH_ORDER").unwrap_or_default();
        let args: Vec<String> = words.split_whitespace().map(str::to_string).collect();
        let code = crate::gpu::boot(&args);
        // The boot order ends with a refusal, as nothing is served: what the run found is kept
        // apart.
        let found = crate::drive::found();
        say(&format!("END boot {code:?}; the run: {found:?}"));
        assert_eq!(found, Some(Ok(())));
        assert!(
            !crate::engine::planted::asked(),
            "a run with a broken kernel ends as one that failed, whatever it found"
        );
    }
}

/// The program's `main`, for `card` as a sentence calls it.
pub fn main(card: &str) -> std::process::ExitCode {
    #[cfg(coral_graph_probe)]
    if crate::qualify::asked() {
        return crate::qualify::main();
    }
    let why = format!(
        "{card}, or some minutes on the fake one, and a build with --cfg coral_graph_probe"
    );
    let name = "captured_graphs_leave_what_their_launches_leave";
    coral_ffi_fakes::alone::alone(
        name,
        Some(&why),
        captured_graphs_leave_what_their_launches_leave,
    )
}
