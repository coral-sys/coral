//! The applications this tree serves, for the `coral` binary. [`SERVED`] are the targets
//! `coral serve` and `coral pin` run, each a value of its crate in `engines/<model>/<card>`; the
//! list holds no proof and no check.
#![forbid(unsafe_code)]

mod by_gpus;

pub use by_gpus::ByGpus;
use coral_server_startup::Application;
use coral_server_command::ServeTarget;

/// Every target `coral serve` can serve, in the order in which a refusal names them. An application
/// that no line here names is linked by no server of this crate.
///
/// **A target is listed here only when all three hold of the session that it starts**; a change of
/// this list needs the claim owner's review. An empty stand-in list and closed premise rows do not
/// say it: no list knows whether a proof speaks of the session that a target runs.
///
/// 1. The theorem about a running session is given where tokens enter a client's output:
///    `RunningSession::deliver_completed_tokens` (`runtime/serving/src/running/batch_session.rs`),
///    the one call that adds a token to a client's history (`lemma_client_tokens_come_by_judge`;
///    the client is handed it by `RunningSession::deliver_tokens`, which adds none), has it among
///    its `ensures` (`all_claimed`), by `CheckedExecution::claimed`, for the session type that this
///    server runs and every state that it can reach. A call in a test, a control, a witness, a
///    function that nothing served calls, or code that the served build leaves out is none.
/// 2. Every fact that the theorem needs is proved in verified code, all the way up to the function
///    that plain Rust calls. No function on that way `requires` an open fact, or gives it back as
///    the condition of a conclusion (`open ==> conclusion`, which verifies while the fact is
///    false); none is `external_body` or uses `assume` or `admit`; and none has a type parameter
///    bounded by a trait with a proof function that is not proved, which states a fact and proves
///    nothing. Only a premise whose row is `Trusted` may stay a condition.
/// 3. No plain Rust between that session and the frontend makes a promise of its own, which Verus
///    does not check: an `ensures` of a trait implemented in plain Rust, or a `requires` that a
///    plain caller owes. What a trust assumption names is excepted.
///
/// What a program holds of them stands elsewhere, for every target at once: [`openers`] takes
/// applications alone, whose sessions are made in the few files that the lint rule `session-makers`
/// names; those files can link no checked crate but a verified root (the layers) and hold no
/// session but a root's, of which the test `gate_stays` of coral-runtime-root-session counts the
/// claim's line at each call; no plain crate implements a trait of checked code
/// (`ghost-trait-impls`); and `tools/api_safety.py` and the lint rules `tcb-*` refuse
/// `external_body`, `assume` and `admit` outside the trusted places, and a `requires` that a plain
/// caller owes to a root. The rest is the reviewer's: a promise that holds only while a fact is
/// open, that the theorem speaks of every state that the server can reach, and what a trust
/// assumption excepts.
pub const SERVED: &[&dyn ServeTarget] = &openers([
    ListedTarget::ByGpus(&LLAMA_ON_MI210),
    ListedTarget::One(&coral_llama31_mi210::drafter::MI210_DRAFTER),
    ListedTarget::One(&coral_gemma3_mi210::MI210_GEMMA3),
    ListedTarget::One(&coral_gemma3_mi210::MI210_GEMMA3_PICTURES),
    ListedTarget::One(&coral_llama31_h100::H100),
    ListedTarget::One(&coral_deepseek2_h100::H100_DEEPSEEK),
    ListedTarget::One(&coral_deepseek2_h100::drafter::H100_DEEPSEEK_DRAFTER),
    ListedTarget::One(&coral_qwen36_h100_fp8::H100_QWEN36_FP8),
    ListedTarget::One(&coral_qwen36_h100_fp8::H100_QWEN36_FP8_SPECULATIVE),
    ListedTarget::One(&coral_deepseek4_h100::H100_DEEPSEEK4_DRAFTS),
]);

/// **The targets that were served and are not now**: no command of the `coral` binary knows them.
/// The page of each says since when, what was seen and what brings it back. Nothing of them is a
/// stand-in, and what the tests ask of a listed target they ask of these too, so that one comes
/// back by moving its line to [`SERVED`], and by its pages.
pub const WITHDRAWN: &[&dyn ServeTarget] = &[&coral_qwen36_h100::H100_QWEN36];

/// Llama 3.1 on one MI210 and on two, as the target `mi210`.
const LLAMA_ON_MI210: ByGpus =
    ByGpus::new(&[&coral_llama31_mi210::MI210, &coral_llama31_mi210::MI210_TWO]);

/// A target of the list: an application, or several of one name that differ in their number of
/// GPUs.
#[derive(Clone, Copy)]
pub enum ListedTarget {
    /// One application.
    One(&'static Application),
    /// One for each number of GPUs.
    ByGpus(&'static ByGpus),
}

impl ListedTarget {
    const fn opener(self) -> &'static dyn ServeTarget {
        match self {
            ListedTarget::One(a) => a,
            ListedTarget::ByGpus(all) => all,
        }
    }
}

/// The list as the command takes it, made of applications of the shared boot and of nothing else:
/// another `ServeTarget` could serve with no session of a verified root.
/// ```
/// const ONE: [&dyn coral_server_command::ServeTarget; 1] = coral_cli::openers([coral_cli::ListedTarget::One(&coral_llama31_mi210::MI210)]);
/// assert_eq!(ONE[0].name(), "mi210");
/// ```
/// One of another type is no element of it, whatever it implements:
/// ```compile_fail,E0308
/// fn own(other: &'static dyn coral_server_command::ServeTarget) {
///     coral_cli::openers([other]);
/// }
/// ```
pub const fn openers<const N: usize>(of: [ListedTarget; N]) -> [&'static dyn ServeTarget; N] {
    let mut list = [of[0].opener(); N];
    let mut i = 1;
    while i < N {
        list[i] = of[i].opener();
        i += 1;
    }
    list
}

#[cfg(test)]
mod tests {
    use super::{SERVED, WITHDRAWN};
    use coral_server_command::ServeTarget;

    /// `coral serve <name>` with the words `more`, as it is where the withdrawn targets are listed
    /// too: the exit code and what it prints.
    fn serve(name: &str, more: &[&str]) -> (i32, String) {
        serve_of(&[SERVED, WITHDRAWN].concat(), name, more)
    }

    /// The same over the targets `listed`.
    fn serve_of(listed: &[&dyn ServeTarget], name: &str, more: &[&str]) -> (i32, String) {
        let words = [&["serve", name, "/nowhere", "127.0.0.1:8000"], more].concat();
        let (mut out, args) = (
            Vec::new(),
            words.into_iter().map(str::to_string).collect::<Vec<_>>(),
        );
        let code = coral_server_command::run(&args, listed, &mut out).expect("written");
        (code, String::from_utf8_lossy(&out).into_owned())
    }

    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    const FLAG: &str = "--unverified-test-build";

    /// **Nothing is open that holds the served target `name`**, started with the words `gpus`: it
    /// says where the limits of the claim are and goes on to look for its GPU, or for the
    /// checkpoint, which is not there; the flag of a build for tests is unknown to it. Beside a
    /// crate whose tests need that flag, cargo builds this one with it too: then a start without
    /// the flag is refused by the feature's name, and one with it says first that nothing served is
    /// verified.
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn a_plain_build_serves(name: &str, gpus: &[&str]) {
        let looks = |said: &str| {
            ["no MI210 device", "no H100 device", "/nowhere/coral.pins"]
                .iter()
                .any(|words| said.contains(words))
        };
        let with_flag = [gpus, &[FLAG]].concat();
        let (code, said) = serve(name, gpus);
        if coral_server_command::FLAG.is_some() {
            assert_eq!(
                (code, said.lines().count()),
                (coral_server_command::REFUSED, 1),
                "{said}"
            );
            assert!(
                said.contains("built for tests with --cfg feature=\"unverified-test-build\""),
                "{said}"
            );
            let (code, said) = serve(name, &with_flag);
            assert_eq!(
                said.lines().next(),
                Some("UNVERIFIED TEST BUILD: nothing served is verified"),
                "{said}"
            );
            assert_eq!(code, coral_server_command::REFUSED, "{said}");
            assert!(looks(&said) && !said.contains("stand-in"), "{said}");
            return;
        }
        let first = said.lines().next().unwrap_or_default();
        assert!(
            first.starts_with(
                "what is proved, trusted and tested: coral/docs/guarantee/README.md; "
            ),
            "{said}"
        );
        assert_eq!(code, coral_server_command::REFUSED, "{said}");
        assert!(looks(&said), "{said}");
        assert!(
            !said.contains("not verified") && !said.contains("UNVERIFIED"),
            "{said}"
        );
        let (code, said) = serve(name, &with_flag);
        assert_eq!(code, coral_server_command::REFUSED, "{said}");
        assert!(
            said.starts_with(&format!(
                "coral serve {name}: refused: unknown option `{FLAG}`; options: ["
            )),
            "{said}"
        );
        assert_eq!(said.matches(FLAG).count(), 1, "a refusal names it: {said}");
    }

    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn the_mi210_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("mi210", &[]);
    }

    /// **One name serves on one GPU and on two**: both get past the look at `--gpus`, and three are
    /// refused by the numbers that there are, before a file is looked at.
    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn the_mi210_is_served_on_one_gpu_and_on_two() {
        a_plain_build_serves("mi210", &["--gpus", "0,1"]);
        let (code, said) = serve("mi210", &["--gpus", "0,1,2"]);
        assert_eq!(code, coral_server_command::REFUSED, "{said}");
        if coral_server_command::FLAG.is_none() {
            assert!(
                said.ends_with("refused: --gpus 0,1,2: the MI210 target serves on 1 or 2 GPUs\n"),
                "{said}"
            );
        }
    }

    /// **Each H100 target takes the word that allows an untested driver, and starts with its own
    /// root then too; no MI210 target knows the word.** The two roots of a target are one crate's:
    /// an application that names an `open` of its own names both.
    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn the_word_for_an_untested_driver_is_for_the_h100_alone() {
        const WORD: &str = "--allow-untested-driver";
        let (mut h100, mut mi210) = (0, 0);
        for target in super::SERVED {
            let name = target.name();
            assert_eq!(
                target.flags(),
                if name.starts_with("h100") {
                    &[WORD][..]
                } else {
                    &[]
                },
                "{name}"
            );
            if name.starts_with("h100") {
                h100 += 1;
                continue;
            }
            mi210 += 1;
            let (code, said) = serve(name, &[WORD]);
            assert_eq!(code, coral_server_command::REFUSED, "{said}");
            assert!(
                said.starts_with(&format!(
                    "coral serve {name}: refused: unknown option `{WORD}`; options: ["
                )),
                "{said}"
            );
        }
        assert!(h100 > 0 && mi210 > 0, "{h100} and {mi210}");
    }

    /// What the command asks before it knows the GPUs, or for `coral pin`, is one thing for both.
    #[test]
    fn the_two_of_llama_say_the_same_of_all_but_their_gpus() {
        use coral_llama31_mi210::{MI210, MI210_TWO};
        assert_eq!(
            (MI210.name(), MI210.rules(), MI210.switches()),
            (MI210_TWO.name(), MI210_TWO.rules(), MI210_TWO.switches())
        );
        assert!(MI210
            .options()
            .iter()
            .all(|o| MI210_TWO.options().contains(o)));
        assert!(std::ptr::fn_addr_eq(MI210.sha256(), MI210_TWO.sha256()));
        assert!(std::ptr::fn_addr_eq(
            MI210.file_digest(),
            MI210_TWO.file_digest()
        ));
        assert_eq!(
            (MI210.model.name(), MI210.card.device_noun),
            (MI210_TWO.model.name(), MI210_TWO.card.device_noun)
        );
    }

    /// **`coral pin mi210` writes the same tables for one GPU and for two**: it is not told the
    /// GPUs, and takes those of one of the two ([`ByGpus`]).
    #[test]
    fn the_two_of_llama_have_the_same_tables() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("coral-cli-tables-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let config = include_str!("../../std/models/configs/llama31_8b.config.json");
        let made = std::fs::write(dir.join("config.json"), config).map_err(|e| e.to_string());
        let of = |t: &dyn ServeTarget| -> Result<Vec<(String, Vec<u8>)>, String> {
            let files = t.tables(&dir)?;
            Ok(files.into_iter().map(|f| (f.name, f.bytes)).collect())
        };
        let all = made.and_then(|()| {
            Ok([
                of(&coral_llama31_mi210::MI210)?,
                of(&coral_llama31_mi210::MI210_TWO)?,
                of(&super::LLAMA_ON_MI210)?,
            ])
        });
        std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
        let [one, two, listed] = all?;
        assert!(one.iter().any(|(_, bytes)| !bytes.is_empty()), "no table");
        // Not `assert_eq`: a difference would print the tables.
        assert!(one == two, "one GPU and two have other tables");
        assert!(listed == two, "the command's are neither's");
        Ok(())
    }

    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn gemma_3_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("mi210-gemma3", &["--gpus", "0,1"]);
    }

    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn gemma_3_with_pictures_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("mi210-gemma3-pictures", &["--gpus", "0,1"]);
    }

    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn the_h100_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("h100", &[]);
    }

    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn qwen36_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("h100-qwen36", &[]);
    }

    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn deepseek_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("h100-deepseek-v2", &[]);
    }

    /// The same of its FP8 weights, over a root of their own.
    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn qwen36_on_fp8_weights_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("h100-qwen36-fp8", &[]);
    }

    /// And with speculative decoding, over another root of its own.
    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn qwen36_with_draft_tokens_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("h100-qwen36-fp8-mtp", &[]);
    }

    /// DeepSeek-V4 with draft tokens, over the root that links its library, on four GPUs.
    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn deepseek_v4_is_served_by_a_plain_build_which_does_not_know_the_flag() {
        a_plain_build_serves("h100-deepseek4-drafts", &["--gpus", "0,1,2,3"]);
    }

    /// The features that coral-server-command has in what `cargo <more>` builds of this workspace
    /// over the `edges`, as cargo itself chooses them.
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn features(edges: &str, more: &[&str]) -> std::collections::BTreeSet<String> {
        let tree = std::process::Command::new(env!("CARGO"))
            .args([
                "tree",
                "--offline",
                "-e",
                edges,
                "--prefix",
                "none",
                "--format",
                "{p}|{f}|",
                "--manifest-path",
            ])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.toml"))
            .args(more)
            .output()
            .expect("cargo runs");
        assert!(
            tree.status.success(),
            "{}",
            String::from_utf8_lossy(&tree.stderr)
        );
        let said = String::from_utf8_lossy(&tree.stdout);
        let builds: Vec<&str> = said
            .lines()
            .filter(|l| l.starts_with("coral-server-command v"))
            .collect();
        assert!(!builds.is_empty(), "it builds coral-server: {said}");
        let of = builds
            .iter()
            .flat_map(|l| l.split('|').nth(1).expect("its features").split(','));
        of.filter(|f| !f.is_empty()).map(str::to_string).collect()
    }

    /// **A plain build of the `coral` binary has no flag**, by itself and beside every other crate:
    /// only what builds tests, or names the feature, turns it on. Controls: the command that builds
    /// the binary for a run on a card that needs the flag, and a build of every crate's tests,
    /// whose server has the flag and so does not start without it
    /// (`the_mi210_is_served_by_a_plain_build_which_does_not_know_the_flag`).
    #[test]
    #[cfg(not(any(coral_record_calls, coral_fake_driver)))]
    fn a_plain_build_of_the_binary_does_not_turn_the_flag_on() {
        let (plain, tests) = ("normal,build", "normal,build,dev");
        let flag = std::collections::BTreeSet::from(["unverified-test-build".to_string()]);
        assert!(features(plain, &["-p", "coral-cli"]).is_empty());
        assert!(features(plain, &["--workspace"]).is_empty());
        assert_eq!(
            features(
                plain,
                &[
                    "-p",
                    "coral-cli",
                    "--features",
                    "coral-server-command/unverified-test-build"
                ]
            ),
            flag
        );
        assert_eq!(features(tests, &["--workspace"]), flag);
    }

    /// A build with a recorder or a fake around the devices is one for tests, so it refuses without
    /// the flag and names its cfg.
    #[test]
    #[cfg(any(coral_record_calls, coral_fake_driver))]
    fn a_build_for_tests_refuses_the_mi210_without_the_flag() {
        let (code, said) = serve("mi210", &[]);
        assert_eq!(
            (code, said.lines().count()),
            (coral_server_command::REFUSED, 1),
            "{said}"
        );
        assert!(said.contains("built for tests with --cfg coral_"), "{said}");
    }

    /// The refusal names the targets that can be served, and a withdrawn one is as unknown as any
    /// other name.
    #[test]
    fn a_name_that_is_not_listed_is_refused_and_so_is_a_withdrawn_target() {
        let listed: Vec<&str> = SERVED.iter().map(|t| t.name()).collect();
        assert!(listed.contains(&"mi210"), "{listed:?}");
        for name in WITHDRAWN.iter().map(|t| t.name()).chain(["other"]) {
            assert!(!listed.contains(&name), "{name} is on both lists");
            assert_eq!(
                serve_of(SERVED, name, &[]),
                (
                    coral_server_command::REFUSED,
                    format!(
                        "unknown target `{name}`; targets: [{}]\n",
                        listed.join(", ")
                    )
                )
            );
        }
    }
}
