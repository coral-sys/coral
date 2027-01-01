//! The `coral` binary: `serve <target> <dir> <address>` and `pin <target> <dir>` over the served
//! targets, and in a build for tests over those that are being built too.
#![forbid(unsafe_code)]

/// The exit code for devices that did not come to rest is one number, whether the server's own
/// close finds them so or the watch of a host wait does.
const _: () =
    assert!(coral_server_command::NOT_AT_REST == coral_driver_ffi::process_end::NOT_AT_REST);

/// **The targets that this build takes by name.** A served build takes the served ones by name and
/// holds no application of the others. The digests and the wiring of their programs stand in the
/// tables that all TPU targets share, so a build changes when those grow.
#[cfg(not(feature = "unverified-test-build"))]
use coral_cli::SERVED as TARGETS;

/// A build for tests also takes those that are being built. It starts any target with its flag
/// alone, and says first that nothing served is verified and what the target lacks.
#[cfg(feature = "unverified-test-build")]
const TARGETS: &[&dyn coral_server_command::ServeTarget] = &{
    use coral_cli::{SERVED, UNFINISHED};
    let mut all = [SERVED[0]; SERVED.len() + UNFINISHED.len()];
    let mut n = 0;
    while n < all.len() {
        all[n] = if n < SERVED.len() {
            SERVED[n]
        } else {
            UNFINISHED[n - SERVED.len()]
        };
        n += 1;
    }
    all
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = coral_server_command::run_resident(
        &args,
        TARGETS,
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

#[cfg(test)]
mod tests {
    use coral_cli::{SERVED, UNFINISHED, WITHDRAWN};

    /// Whether this binary is a build for tests. The command may have its flag without that, where
    /// cargo builds it for another crate's tests too.
    #[cfg(feature = "unverified-test-build")]
    const LISTS_THEM: bool = true;
    #[cfg(not(feature = "unverified-test-build"))]
    const LISTS_THEM: bool = false;

    /// What `coral serve <name>` of this build prints, over a checkpoint that is not there.
    fn serve(name: &str, more: &[&str]) -> String {
        let words = [&["serve", name, "/nowhere", "127.0.0.1:8000"], more].concat();
        let args: Vec<String> = words.into_iter().map(str::to_string).collect();
        let mut out = vec![];
        let end = coral_server_command::run(&args, super::TARGETS, &mut out).expect("written");
        assert_eq!(end, coral_server_command::REFUSED);
        String::from_utf8_lossy(&out).into_owned()
    }

    /// **A served build refuses an unfinished target by its name, as one that nobody knows; a build
    /// for tests starts it with its flag**, says first that nothing served is verified, and names
    /// all that the target lacks. No build takes a withdrawn one.
    #[test]
    fn an_unfinished_target_is_started_by_a_build_for_tests_alone() {
        let names: Vec<&str> = super::TARGETS.iter().map(|t| t.name()).collect();
        assert!(SERVED.iter().all(|t| names.contains(&t.name())));
        assert!(!WITHDRAWN.iter().any(|t| names.contains(&t.name())));
        assert!(!UNFINISHED.is_empty(), "nothing is asked");
        for target in UNFINISHED {
            let name = target.name();
            assert_eq!(names.contains(&name), LISTS_THEM, "{name}");
            if !LISTS_THEM {
                let (said, nobody) = (serve(name, &[]), serve("nobody", &[]));
                assert_eq!(said, nobody.replace("nobody", name));
                continue;
            }
            let plain = serve(name, &[]);
            assert!(plain.contains("this build is not verified"), "{plain}");
            let said = serve(name, &["--unverified-test-build"]);
            assert_eq!(
                said.lines().next(),
                Some("UNVERIFIED TEST BUILD: nothing served is verified"),
                "{said}"
            );
            for lacks in target.stand_ins() {
                assert!(said.contains(&format!("stand-in: {lacks}\n")), "{said}");
            }
        }
    }
}
