//! **fake-serve: `coral serve mi210` on the recording fake GPU**, from a checkout alone (no GPU, no
//! checkpoint): `fake-serve [option value]..`; a wrong option prints them all. It runs
//! coral-server-command's own boot order and the target's own config, files, placement check and
//! printing. What differs from the real run: it opens and starts coral-runtime-serving's session at
//! `open_on_fake`, with the fake device (`coral_fake_driver::fake_device`), so the root's own calls
//! do not run here. What it serves is a small model with weights of zeros
//! (`coral_fake_driver::small`), as the served one has no weights in a checkout; no kernel runs, so
//! its tokens are whatever the fake's memory held; with `--words own` each record and row has a
//! token of its own (`coral_fake_driver::tokens`). The files' pins are the stand-ins' own. The
//! inputs are stand-ins it makes in a directory of its own (`coral_fake_driver::stand_in`), each
//! named after the banner. What it shows is that this code starts, opens, answers over HTTP and
//! stops: nothing about a kernel or a weight. Its exit code is coral-server-command's: 0 a clean
//! stop, 2 refused before serving, 3 the session stopped, 4 the GPU did not come to rest. With
//! `--refuse kernel` the GPU takes no kernel, so startup is refused once it is open. With
//! `--stuck opening`, `serving`, `refused` or `refused-late` it does not, and a library is loaded
//! whose exit code waits for it for ever: the process still ends, as `coral_server_command::end`
//! leaves that code out. With `CORAL_FAKE_ENDS_BY_EXIT` set it ends by `exit` whatever happened, as
//! a server without that function would, and hangs. Without `--cfg coral_fake_driver` it says that
//! it needs the cfg and exits 2.

// Cargo builds this program before it runs a test program of the crate. Whoever turns the feature
// on by hand, as cargo's own message proposes, would else be told "0 passed" of a program that is
// empty.
#[cfg(all(feature = "only-by-run-sh", not(coral_fake_driver)))]
compile_error!("this program is empty without `--cfg coral_fake_driver`: run it by tests/fake-driver/run.sh --edited coral/tests/fake-driver/tests/NAME.rs, which gives the flag and this feature");

#[cfg(coral_fake_driver)]
mod fake;

#[cfg(coral_fake_driver)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = fake::serve(&args).unwrap_or_else(|why| {
        eprintln!("fake-serve: {why}");
        coral_server_command::REFUSED
    });
    if std::env::var_os("CORAL_FAKE_ENDS_BY_EXIT").is_some() {
        std::process::exit(code);
    }
    coral_server_command::end(code, |code| {
        coral_driver_ffi::process_end::end_at_once(code)
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {
    eprintln!("fake-serve: this build has no fake GPU; build it with RUSTFLAGS=\"--cfg coral_fake_driver\"");
    std::process::exit(coral_server_command::REFUSED);
}
