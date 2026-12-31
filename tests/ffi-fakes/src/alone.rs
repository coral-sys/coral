//! **A test whose process has one thread** ([`alone`]): Rust's own test runner gives each test a
//! thread beside its main one, and device initialization of a real vendor runtime refuses a process
//! with more than one, since it sets variables that C code reads. A test file with
//! `harness = false` calls this from its `main`. It takes the words of the common runner that this
//! tree's commands use and answers in its form, so a script that runs the file does not see the
//! difference; any other option is an error, with the common runner's exit code.
use std::process::ExitCode;
use std::time::Instant;

/// What the runner's words ask of the one test.
#[derive(Debug, PartialEq, Eq)]
enum Asked {
    List,
    /// A list that the test is not on.
    ListNothing,
    Run,
    Ignored,
    FilteredOut,
}

/// Reads `words` for the test `name`, which is an ignored one or not. Refused: an option that this
/// tree's commands do not use, or one without its value, as the common runner refuses what it does
/// not know. A command that asks for something else must not pass with no test run.
fn asked(name: &str, ignored: bool, words: impl Iterator<Item = String>) -> Result<Asked, String> {
    let (mut filters, mut skips, mut exact, mut only, mut all, mut list) =
        (vec![], vec![], false, false, false, false);
    let mut words = words;
    while let Some(w) = words.next() {
        if w == "--" {
            filters.extend(words);
            break;
        }
        // `--skip name` and `--skip=name` say the same.
        let (option, given) = w
            .split_once('=')
            .map_or((w.as_str(), None), |(o, v)| (o, Some(v.to_string())));
        match (option, given) {
            ("--list", None) => list = true,
            ("--exact", None) => exact = true,
            ("--ignored", None) => only = true,
            ("--include-ignored", None) => all = true,
            // This runner prints at once, a line for its one test.
            ("--nocapture" | "--show-output" | "--quiet" | "-q" | "--report-time", None) => {}
            ("--skip" | "--test-threads" | "--format" | "-Z", given) => {
                let value = given
                    .or_else(|| words.next())
                    .ok_or(format!("Argument to option '{option}' missing"))?;
                if option == "--skip" {
                    skips.push(value);
                }
            }
            _ if w.starts_with('-') => return Err(format!("Unrecognized option: '{w}'")),
            _ => filters.push(w),
        }
    }
    let is = |f: &String| {
        if exact {
            name == f
        } else {
            name.contains(f.as_str())
        }
    };
    Ok(
        if skips.iter().any(is)
            || !(filters.is_empty() || filters.iter().any(is))
            || (only && !ignored)
        {
            if list {
                Asked::ListNothing
            } else {
                Asked::FilteredOut
            }
        } else if list {
            Asked::List
        } else if ignored && !only && !all {
            Asked::Ignored
        } else {
            Asked::Run
        },
    )
}

/// **Runs `test`, the file's only one, on the main thread**: `ignored` says why it runs only when
/// it is asked for.
pub fn alone(name: &str, ignored: Option<&str>, test: fn()) -> ExitCode {
    let start = Instant::now();
    let result = |ok: bool, [passed, failed, ignored, out]: [u8; 4]| {
        println!(
            "\ntest result: {}. {passed} passed; {failed} failed; {ignored} ignored; 0 measured; {out} filtered out; finished in {:.2}s\n",
            if ok { "ok" } else { "FAILED" },
            start.elapsed().as_secs_f64()
        );
    };
    let asked = match asked(name, ignored.is_some(), std::env::args().skip(1)) {
        Ok(asked) => asked,
        Err(why) => {
            eprintln!("error: {why}");
            return ExitCode::from(101);
        }
    };
    match asked {
        Asked::ListNothing => {}
        Asked::List => println!("{name}: test"),
        Asked::FilteredOut => {
            println!("\nrunning 0 tests");
            result(true, [0, 0, 0, 1]);
        }
        Asked::Ignored => {
            println!(
                "\nrunning 1 test\ntest {name} ... ignored, {}",
                ignored.unwrap_or_default()
            );
            result(true, [0, 0, 1, 0]);
        }
        Asked::Run => {
            println!("\nrunning 1 test");
            let ok = std::panic::catch_unwind(test).is_ok();
            // Only when asked: scripts read this line to its end.
            let timed = std::env::args().any(|w| w == "--report-time");
            let took = if timed {
                format!(" <{:.3}s>", start.elapsed().as_secs_f64())
            } else {
                String::new()
            };
            println!("test {name} ... {}{took}", if ok { "ok" } else { "FAILED" });
            result(ok, [u8::from(ok), u8::from(!ok), 0, 0]);
            if !ok {
                return ExitCode::from(101);
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::{asked, Asked};

    #[test]
    fn the_words_of_the_common_runner_mean_the_same() {
        let ask = |ignored: bool, words: &str| {
            asked(
                "a_test",
                ignored,
                words.split_whitespace().map(str::to_string),
            )
        };
        for run in [
            "",
            "a_test --exact --nocapture",
            "a_te -q",
            "--include-ignored",
            "--test-threads 1 a_test",
            "--test-threads=1",
            "--skip b",
            "--quiet -- a_test",
            "a_test --exact --show-output -Z unstable-options --report-time",
        ] {
            assert_eq!(ask(false, run), Ok(Asked::Run), "{run}");
        }
        for out in [
            "another",
            "a_te --exact",
            "--skip a_te",
            "--skip=a_te",
            "--ignored",
            "-- --ignored",
        ] {
            assert_eq!(ask(false, out), Ok(Asked::FilteredOut), "{out}");
        }
        assert_eq!(ask(true, ""), Ok(Asked::Ignored));
        assert_eq!(
            ask(true, "a_test --exact --ignored --nocapture"),
            Ok(Asked::Run)
        );
        assert_eq!(ask(true, "--include-ignored"), Ok(Asked::Run));
        assert_eq!(ask(true, "another --ignored"), Ok(Asked::FilteredOut));
        assert_eq!(ask(true, "--list --ignored"), Ok(Asked::List));
        assert_eq!(ask(false, "--list --format terse"), Ok(Asked::List));
        assert_eq!(
            ask(false, "--list --ignored --format=terse"),
            Ok(Asked::ListNothing)
        );
        assert_eq!(ask(false, "--list another"), Ok(Asked::ListNothing));
    }

    /// A slip in a command is no passed test: `--ignore` would else leave an ignored test out and
    /// end well.
    #[test]
    fn an_unknown_option_is_refused() {
        for (words, why) in [
            ("--ignore", "Unrecognized option: '--ignore'"),
            ("--shuffle-seed 42", "Unrecognized option: '--shuffle-seed'"),
            ("a_test --exact=yes", "Unrecognized option: '--exact=yes'"),
            ("--foo=bar", "Unrecognized option: '--foo=bar'"),
            ("-x", "Unrecognized option: '-x'"),
            ("a_test --skip", "Argument to option '--skip' missing"),
        ] {
            let said = asked("a_test", true, words.split_whitespace().map(str::to_string));
            assert_eq!(said, Err(why.to_string()), "{words}");
        }
    }
}
