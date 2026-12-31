//! The `coral` binary: `serve <target> <dir> <address>` and `pin <target> <dir>` over the served
//! targets.
#![forbid(unsafe_code)]

/// The exit code for devices that did not come to rest is one number, whether the server's own
/// close finds them so or the watch of a host wait does.
const _: () =
    assert!(coral_server_command::NOT_AT_REST == coral_driver_ffi::process_end::NOT_AT_REST);

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = coral_server_command::run_resident(
        &args,
        coral_cli::SERVED,
        coral_server_command::HostHints {
            keep_resident: coral_driver_ffi::process_memory::keep_in_memory,
            drop_page_cache: coral_driver_ffi::process_memory::drop_page_cache,
        },
        &mut std::io::stdout(),
    );
    let code = code.unwrap_or_else(|e| {
        eprintln!("coral: cannot write to standard output: {e}");
        coral_server_command::REFUSED
    });
    coral_server_command::end(code, |code| {
        coral_driver_ffi::process_end::end_at_once(code)
    })
}
