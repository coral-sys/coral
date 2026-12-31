//! **`coral serve h100` on the fake NVIDIA driver, its start** (compiled only with
//! `--cfg coral_fake_driver`): a whole start, a request and the close, through the H100's own
//! target and the source of its root; and one planted fault a step, each refused by the step that
//! its words name. No kernel runs, the model is one layer of small widths, its weights are zeros
//! and its target's list is the plans' own contracts. The vendor's own open of the GPU, with its
//! check of the driver's build and of the environment, does not run here (`open_cuda.rs`).
//!
//! The fake cuBLASLt takes every pick as the H100's list says it, and captures each product as one
//! kernel on plain edges (`StandIn::accept`). So this shows nothing of the algorithms that the real
//! library picks, of a product of several nodes, of real edges, or of how a kernel reads its
//! arguments.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test starts_h100 [part of a name]`. What the server does for many
//! clients is asked in `fake_serve_h100.rs`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the H100's root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins, unlisted_driver, untested_driver};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_h100_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;
#[cfg(coral_fake_driver)]
use coral_fake_driver::{ckpt, h100::llama as small, loads};

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/h100_server.rs"]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
mod own_server;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(&tests::ALL, noted)
}

/// This program's own option: every tensor has numbers of its own, and what goes to a GPU is noted
/// (`coral_fake_driver::loads`). After it `as-named`, or `replaced` for a checkpoint whose gate has
/// the numbers of up.
#[cfg(coral_fake_driver)]
const LOADS: &str = "--loads";

/// The server, with what went to a GPU told at its end.
#[cfg(coral_fake_driver)]
fn noted(words: &[String]) -> Result<i32, String> {
    let words = match words {
        [name, how, more @ ..] if name == LOADS => {
            ckpt::OWN_NUMBERS.store(true, std::sync::atomic::Ordering::Relaxed);
            loads::NOTES.store(true, std::sync::atomic::Ordering::Relaxed);
            if how == "replaced" {
                ckpt::REPLACED
                    .set(["gate_proj", "up_proj"])
                    .map_err(|_| "one fault a start")?;
            }
            more
        }
        _ => words,
    };
    let code = h100_server::serve(words);
    eprint!("{}", loads::told());
    code
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// The tests, and how each starts a server.
#[cfg(coral_fake_driver)]
mod tests {
    use crate::fake_server::ask;
    use crate::own_server::{command, refused, refused_with, start, Test};
    use coral_fake_driver::loads::{whole, CardShare, LoadNotes};
    use coral_plan_devices::declared::{no_origin, not_as_declared};
    use std::io::Error;

    /// Every test, by its name.
    pub const ALL: [(&str, Test); 8] = [
        (
            "the_h100s_own_plans_are_served_on_a_fake_h100",
            the_h100s_own_plans_are_served_on_a_fake_h100,
        ),
        (
            "each_weight_goes_to_the_gpu_as_the_checkpoint_has_it",
            each_weight_goes_to_the_gpu_as_the_checkpoint_has_it,
        ),
        (
            "a_kernel_built_for_a_cluster_serves_in_whole_clusters_alone",
            a_kernel_built_for_a_cluster_serves_in_whole_clusters_alone,
        ),
        (
            "one_fault_a_step_is_refused_by_that_step",
            one_fault_a_step_is_refused_by_that_step,
        ),
        (
            "a_wrong_plan_is_refused_by_a_start_for_tests_too",
            a_wrong_plan_is_refused_by_a_start_for_tests_too,
        ),
        (
            "a_gpu_that_is_lost_ends_the_server_and_is_said",
            a_gpu_that_is_lost_ends_the_server_and_is_said,
        ),
        (
            "eight_gpus_take_a_server_each_and_none_takes_two",
            eight_gpus_take_a_server_each_and_none_takes_two,
        ),
        (
            "an_untested_driver_is_said_and_all_other_pins_hold",
            an_untested_driver_is_said_and_all_other_pins_hold,
        ),
    ];

    /// A prompt of three tokens, and three tokens asked for.
    const ASKED: &str = r#"{"prompt":[1,2,3],"max_tokens":3,"temperature":0,"ignore_eos":true,"return_token_ids":true}"#;

    /// **`coral serve h100` on the fake NVIDIA driver, from the boot to the close**: the H100's own
    /// plans of one row and of a prompt, at small widths, open by its own target, are captured,
    /// answer a request with a prompt step and steps of one row, and close. A second server then
    /// opens the same GPU.
    fn the_h100s_own_plans_are_served_on_a_fake_h100() -> Result<(), Error> {
        for _ in 0..2 {
            let running = start(&[])?;
            let said = running.said.join("\n");
            for group in [
                "pick manifests",
                "struct tables",
                "CUDA runtime",
                "cuBLASLt",
            ] {
                assert!(said.contains(&format!("  {group}: ")), "{group}: {said}");
            }
            let got = ask(&running.at, ASKED)?;
            assert!(
                got.starts_with("HTTP/1.1 200") && got.contains(r#""completion_tokens":3"#),
                "{got}"
            );
            let (_, code, written) = running.stop()?;
            assert_eq!(code, Some(0), "{written}");
            assert_eq!(
                written.lines().filter(|l| l.starts_with("REC ")).count(),
                3,
                "{written}"
            );
        }
        Ok(())
    }

    /// The version of a driver that is on no list.
    const UNLISTED: &str = "595.45.04";
    /// The word of the command line that allows it.
    const ALLOWED: &str = coral_server_startup::ALLOW_UNTESTED_DRIVER;

    /// What `GET /health` answers at `at`.
    fn health(at: &str) -> Result<String, Error> {
        use std::io::{Read, Write};
        let mut to = std::net::TcpStream::connect(at)?;
        to.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")?;
        let mut said = String::new();
        to.read_to_string(&mut said)?;
        Ok(said)
    }

    /// **A server on a driver that the operator allows says so**: in its first line, with the
    /// files' digests once it opened, first in the record log, and in `GET /health`. On a tested
    /// build the word changes nothing but one line. Every pin of the files that we ship holds with
    /// the word: a kernel, a table, the matrix library and a weight that are not the pinned ones
    /// are refused as without it. Which drivers may start is tested in
    /// `std/drivers/cuda/tests/opening.rs`.
    fn an_untested_driver_is_said_and_all_other_pins_hold() -> Result<(), Error> {
        let running = start(&["--driver", UNLISTED, ALLOWED])?;
        let said = running.said.clone();
        println!("{}", said[0]);
        assert!(
            said[0].starts_with("h100: THIS RUN IS OUTSIDE CORAL'S GUARANTEE: untested driver, ")
                && said[0].contains(UNLISTED),
            "{}",
            said[0]
        );
        let file = format!("  /driver/libcuda.so.1: {}", "ab".repeat(32));
        assert!(said.contains(&file), "{}", said.join("\n"));
        let got = health(&running.at)?;
        let body = r#"{"status":"ok","driver":"595.45.04","warning":"untested driver, outside the tested guarantee"}"#;
        assert!(
            got.starts_with("HTTP/1.1 200") && got.ends_with(body),
            "{got}"
        );
        assert!(ask(&running.at, ASKED)?.contains(r#""completion_tokens":3"#));
        let (_, code, written) = running.stop()?;
        assert_eq!(code, Some(0), "{written}");
        let log = |words: &[&str]| {
            let mut of = written
                .lines()
                .filter(|l| words.iter().any(|w| l.starts_with(w)));
            of.next().map(str::to_string)
        };
        assert_eq!(
            log(&["REQ ", "REC ", "UNTESTED-DRIVER "]).as_deref(),
            Some("UNTESTED-DRIVER 595.45.04 outside the tested guarantee"),
            "{written}"
        );

        // The control: a tested build, with the word and without it.
        let (with, without) = (
            start(&["--driver", "tested", ALLOWED])?,
            start(&["--driver", "tested"])?,
        );
        assert!(
            with.said[0].ends_with("is a tested build, so --allow-untested-driver changes nothing")
        );
        assert!(!without.said.join("\n").contains("untested"));
        for running in [with, without] {
            assert!(health(&running.at)?.ends_with(r#"{"status":"ok"}"#));
            let (_, code, written) = running.stop()?;
            assert!(
                code == Some(0) && !written.contains("UNTESTED"),
                "{written}"
            );
        }

        // Without the word the untested one does not open, and an old one is refused with it.
        assert_eq!(refused_with(&["--driver", UNLISTED])?.0, Some(4));
        let (code, said) = refused_with(&["--driver", "old", ALLOWED])?;
        assert_eq!(
            (code, said.as_str()),
            (
                Some(2),
                "coral serve h100: refused: driver 570.211.01 is below 580\n"
            )
        );
        for (plant, words) in [
            ("config", "config.json: its digest "),
            (
                "manifest",
                r#"group: "kernel manifests", why: "it is not the pinned one""#,
            ),
            (
                "object",
                "the object it names has other bytes than its code-sha256",
            ),
            (
                "table",
                r#"group: "struct tables", why: "it is not the pinned one""#,
            ),
            (
                "library",
                r#"group: "cuBLASLt", why: "it is not the pinned one""#,
            ),
            ("weight", r#"why: "its digest is not the pinned one""#),
        ] {
            let (code, said) = refused_with(&["--driver", UNLISTED, "--plant", plant, ALLOWED])?;
            let last = said.lines().last().unwrap_or_default();
            println!("{plant}: {code:?}: {last}");
            assert!(
                code == Some(2) && last.contains(words),
                "{plant}: {code:?}: {said}"
            );
        }
        Ok(())
    }

    /// What the server noted that loaded a checkpoint with numbers of its own, held against that
    /// checkpoint.
    fn loaded(how: &str) -> Result<Result<usize, String>, Error> {
        let running = start(&[crate::LOADS, how])?;
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(0), "{last}: {written}");
        let notes = LoadNotes::read(&written).map_err(Error::other)?;
        let weights = crate::small().map_err(Error::other)?.small.weights;
        let mut wanted: Vec<CardShare> = notes.tables(0).collect();
        let tables = wanted.len();
        // The tables of angles are the target's own.
        for w in weights
            .iter()
            .filter(|w| !w.tensors[0].name.starts_with("rope"))
        {
            wanted.push(CardShare::new(
                0,
                w.tensors[0].name.clone(),
                &whole(w).map_err(Error::other)?,
            ));
        }
        println!(
            "{how}: {} weights of {}, {tables} of them tables",
            wanted.len(),
            weights.len()
        );
        assert_eq!(
            (wanted.len(), tables),
            (weights.len(), 1),
            "every weight is asked for"
        );
        Ok(notes.held_against(&wanted))
    }

    /// **The GPU got the bytes of every weight that the checkpoint has, once**, joined where a
    /// weight is several tensors, and nothing else but zeros. Control: with up's numbers in the
    /// gate's file too, the gate is named as missing and up as there twice, and no other weight.
    fn each_weight_goes_to_the_gpu_as_the_checkpoint_has_it() -> Result<(), Error> {
        let right = loaded("as-named")?;
        println!("{right:?}");
        assert_eq!(right, Ok(13));
        let wrong = loaded("replaced")?.expect_err("the gate has the numbers of up");
        println!("replaced: {wrong}");
        let mlp = "model.layers.0.mlp";
        let said =
            format!("{mlp}.gate_proj.weight is not on GPU 0, but on []\n{mlp}.up_proj.weight came to GPU 0 2 times");
        assert_eq!(wrong, said);
        Ok(())
    }

    /// **A kernel that was built for a cluster of two blocks, from the boot to the close**: startup
    /// takes the plans that launch it with an even number of blocks, each launch is captured in its
    /// cluster and read back so, and a request is answered. The fake driver refuses such a kernel
    /// in any other shape. Refused before the server listens: a plan that launches one with an odd
    /// number of blocks, by startup and by the manifest's name; and a captured node without its
    /// cluster, by the read-back, which also shows that the first start did launch in one.
    fn a_kernel_built_for_a_cluster_serves_in_whole_clusters_alone() -> Result<(), Error> {
        let running = start(&["--cluster", "whole"])?;
        let got = ask(&running.at, ASKED)?;
        assert!(got.contains(r#""completion_tokens":3"#), "{got}");
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(0), "{last}: {written}");
        for (how, words) in [
            ("part", ".manifest: a launch's grid is not whole clusters of the blocks that its kernel is built for"),
            ("lost", "a GPU did not capture a plan's launches: "),
        ] {
            let (code, said) = refused_with(&["--cluster", how])?;
            let last = said.lines().last().unwrap_or_default();
            println!("{how}: {code:?}: {last}");
            assert!(code == Some(coral_server_command::REFUSED) && last.contains(words), "{how}: {code:?}: {last}");
        }
        Ok(())
    }

    /// **One fault a step, each refused by the step that it is of, before the server listens**: the
    /// words name that step, and the exit code is that of a refusal with the GPU closed. The
    /// control is the start above, which is the same but for the fault.
    fn one_fault_a_step_is_refused_by_that_step() -> Result<(), Error> {
        let faults = [
            ("config", "config.json: its digest "),
            ("plans", "refused: plan builder: "),
            ("file", ".fields: No such file"),
            (
                "manifest",
                r#"the H100 did not open: Files { group: "kernel manifests", why: "it is not the pinned one""#,
            ),
            ("object", "the object it names has other bytes than its code-sha256"),
            ("table", r#"the H100 did not open: Files { group: "struct tables", why: "it is not the pinned one""#),
            ("library", r#"the H100 did not open: Files { group: "cuBLASLt", why: "it is not the pinned one""#),
            ("contract", not_as_declared()),
            ("undeclared", no_origin()),
            ("plan", "the H100 did not open: Plan"),
            ("access", "an offset of an output may load a word that no entry fact gives, or leave its buffer"),
            (
                "weight",
                r#"the H100 did not open: Weight { name: "000.safetensors", why: "its digest is not the pinned one" }"#,
            ),
            ("code", "no file that was opened has the code of a launch"),
            // cuBLASLt's own refusal of a pick: CUBLAS_STATUS_NOT_SUPPORTED. It takes none here, so
            // the first pick of the plan is named.
            ("algorithm", r#"Startup { why: "the vendor's call failed: place, code; it was loading lt_l31_"#),
            ("memory", "GPU 0 did not give the memory that the session needs on it"),
            // The capture is read back, and its edges are not those of the calls.
            ("edges", "a GPU did not capture a plan's launches: capture read-back other than its calls in order"),
        ];
        // Each start is a process of its own, four at once.
        let mut wrong = vec![];
        for some in faults.chunks(4) {
            let said: Vec<_> = std::thread::scope(|s| {
                let all: Vec<_> = some
                    .iter()
                    .map(|(plant, _)| s.spawn(move || refused(plant)))
                    .collect();
                all.into_iter()
                    .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                    .collect()
            });
            for ((plant, words), got) in some.iter().zip(said) {
                let (code, said) = got?;
                let last = said.lines().last().unwrap_or_default();
                println!("{plant}: {code:?}: {last}");
                if code != Some(coral_server_command::REFUSED) || !last.contains(words) {
                    wrong.push(format!(
                        "{plant}: {code:?}: {last}\n    has to say: {words}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        Ok(())
    }

    /// The last line of the start that `args` ask for, which has to be a refusal. One that listens
    /// in spite of it is stopped, and is a fault of this test.
    fn last_of(args: &[&str]) -> Result<String, Error> {
        use std::io::BufRead;
        let mut child = command(args)?;
        child
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut server = crate::fake_server::Server(child.spawn()?);
        let out = server.0.stdout.take().ok_or(Error::other("no output"))?;
        let mut last = String::new();
        for line in std::io::BufReader::new(out).lines() {
            last = line?;
            if last.contains("coral-server: ready, listening") {
                return Err(Error::other(format!("{args:?}: the server listens")));
            }
        }
        let code = server.0.wait()?.code();
        println!("{args:?}: {code:?}: {last}");
        assert_eq!(
            code,
            Some(coral_server_command::REFUSED),
            "{args:?}: {last}"
        );
        Ok(last)
    }

    /// **A start with the flag for tests refuses what any other does**, each for its own reason: a
    /// kernel with another one's code; and a plan that lacks a unit, or whose kernel writes past
    /// its buffer. Without the flag nothing starts here.
    fn a_wrong_plan_is_refused_by_a_start_for_tests_too() -> Result<(), Error> {
        let starts: [&[&str]; 4] = [
            &["--plant", "contract"],
            &["--flag", "off"],
            &["--plant", "plan"],
            &["--plant", "access"],
        ];
        let said: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = starts
                .iter()
                .map(|args| s.spawn(|| last_of(args)))
                .collect();
            all.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                .collect()
        });
        let said = said.into_iter().collect::<Result<Vec<_>, _>>()?;
        assert!(said[0].contains(not_as_declared()), "{}", said[0]);
        assert!(
            said[1].contains("refused: this build is not verified ("),
            "{}",
            said[1]
        );
        for of in &said[2..] {
            assert!(
                of.contains("the H100 did not open: Plan") && !of.contains(not_as_declared()),
                "{of}"
            );
        }
        assert!(
            said[3].contains("an offset of an output may load a word that no entry fact gives, or leave its buffer"),
            "{}",
            said[3]
        );
        Ok(())
    }

    /// **A GPU that is lost while the server serves**: a step whose wait fails gives its client no
    /// token of that step and ends the server, and streams that do not come to rest at the close
    /// are said, with an exit code of their own.
    fn a_gpu_that_is_lost_ends_the_server_and_is_said() -> Result<(), Error> {
        let running = start(&["--plant", "step"])?;
        let got = ask(&running.at, ASKED)?;
        assert!(
            got.starts_with("HTTP/1.1 500") && !got.contains("completion_tokens"),
            "{got}"
        );
        let rest: Vec<String> = running.lines.collect::<Result<_, _>>()?;
        println!("step: {got}\n{rest:#?}");
        let mut server = running.server;
        let code = server.0.wait()?.code();
        assert_eq!(code, Some(coral_server_command::NOT_AT_REST), "{rest:#?}");
        let cause =
            "a device failed: the driver gave an error, code 719, on device 0 (the driver) (a wait for a batch)";
        assert!(rest.iter().any(|l| l.contains(cause)), "{rest:#?}");

        let running = start(&["--plant", "rest"])?;
        let got = ask(&running.at, ASKED)?;
        assert!(got.contains(r#""completion_tokens":3"#), "{got}");
        let (last, code, _) = running.stop()?;
        println!("rest: {code:?}: {last}");
        assert_eq!(code, Some(coral_server_command::NOT_AT_REST), "{last}");
        assert!(last.contains("did not come to rest"), "{last}");
        Ok(())
    }

    /// **Eight GPUs in one machine, a program for each**: two servers run at once on GPUs 1 and 6
    /// of one machine, each chosen by `--gpus`. A third on GPU 6 is refused while the second has
    /// it, by the claim on the GPU's own address, and opens once the second has closed. GPU 8 is
    /// not there.
    fn eight_gpus_take_a_server_each_and_none_takes_two() -> Result<(), Error> {
        let machine = coral_ffi_fakes::test_support::random().to_string();
        let on = |gpu: &str| -> Vec<String> {
            ["--machine", &machine, "--gpus", gpu]
                .map(str::to_string)
                .to_vec()
        };
        let start_on = |gpu: &str| start(&on(gpu).iter().map(String::as_str).collect::<Vec<_>>());
        let (one, six) = (start_on("1")?, start_on("6")?);
        assert!(
            one.said
                .iter()
                .any(|l| l == "h100: opened GPUs [1] with (SHA-256):"),
            "{:#?}",
            one.said
        );
        assert!(
            six.said
                .iter()
                .any(|l| l == "h100: opened GPUs [6] with (SHA-256):"),
            "{:#?}",
            six.said
        );
        // Each operator of its plans is the model's, by startup's own report.
        for server in [&one, &six] {
            let others: Vec<_> = server
                .said
                .iter()
                .filter(|l| l.starts_with("coral/"))
                .collect();
            assert!(others.is_empty(), "{others:?}");
            assert!(ask(&server.at, ASKED)?.contains(r#""completion_tokens":3"#));
        }
        for (gpu, words) in [
            ("6", "GpuNotClaimed { device: 6, why: Held }"),
            (
                "8",
                "there is no GPU 8: the driver lists 8, numbered from 0",
            ),
        ] {
            let out = command(&on(gpu).iter().map(String::as_str).collect::<Vec<_>>())?.output()?;
            let said = String::from_utf8_lossy(&out.stdout).into_owned();
            let last = said.lines().last().unwrap_or_default();
            println!("GPU {gpu}: {:?}: {last}", out.status.code());
            assert!(
                out.status.code() == Some(coral_server_command::REFUSED) && last.contains(words),
                "GPU {gpu}: {last}"
            );
        }
        assert_eq!(six.stop()?.1, Some(0));
        // Control: the same start, once the GPU is free.
        let again = start_on("6")?;
        assert!(ask(&again.at, ASKED)?.contains(r#""completion_tokens":3"#));
        assert_eq!((again.stop()?.1, one.stop()?.1), (Some(0), Some(0)));
        Ok(())
    }
}
