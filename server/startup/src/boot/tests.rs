//! The shared boot on a made-up target. What needs a kernel catalog, a whole start over real plans,
//! is tested in `engines/llama31/mi210`.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
use super::*;
use crate::live::{
    cuts_prompts_at, longest, longest_request, pages_at_once, pages_for_scheduler, piece,
    store_config, width,
};
use crate::{
    BootConfig, Card, CardKernels, CopyPacing, token_settings, DecodeRule, LoadTakes, Measured,
    Root, TargetGroup, WorldConfig,
};
use coral_model_llama31::Llama31;
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::open::{StoreConfigWire, TableConfigWire, TargetConstants};
use coral_plan_schema::config::ModelSpec;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{CheckpointTensor, PromptForm, TokenFamily};
use crate::policy::ByArrival;
use coral_server_scheduling_policy::{check_limits, Knobs};
use coral_server_worker::wire::{FaultWire, PlanLimits};
use crate::PictureSize;
use std::path::PathBuf;
use std::time::Duration;

/// This crate's tests have it (its feature is on in Cargo.toml's `dev-dependencies`).
const FLAG: &str = "--unverified-test-build";
const LLAMA: &[u8] = include_bytes!("llama31_8b.config.json");
/// A planner that has a plan for no model, and says what it was asked for. The shared boot knows a
/// planner by this one function.
fn planner(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
    copies: &CopyPages,
) -> Result<PlannedDeployment, String> {
    Err(format!(
        "planner: {} stores, {} kernels, pages {:?} on {:?}, copies {:?} and {:?}",
        model.stores.len(),
        catalog.entries.len(),
        at.pages,
        at.devices,
        copies.offload,
        copies.restore
    ))
}

/// Some 32 bytes for some bytes, not the SHA-256.
fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut d = [0; 32];
    bytes
        .iter()
        .enumerate()
        .for_each(|(i, b)| d[i % 32] ^= b.rotate_left(u32::try_from(i / 32 % 8).unwrap_or(0)));
    d
}

fn constants() -> TargetConstants {
    TargetConstants {
        device_kind: "toy:1".to_string(),
        backend: "toy".to_string(),
        first_gpu: 1,
        max_requests: 4,
        device_memory_bytes: 1 << 31,
        max_plan_device_bytes: 1 << 30,
        copy_digest: vec![0; 32],
        host_copy_digest: [0; 32],
        host_slice_digest: [0; 32],
        host_read_digest: [0; 32],
    }
}

/// An entry for `gpus` GPUs, with pages of 16 positions.
const fn on(gpus: usize, max_pages: u64, max_in_flight_batches: u32) -> WorldConfig {
    WorldConfig {
        devices: gpus,
        ranks: gpus,
        max_pages: Some(max_pages),
        page_rows: 16,
        max_in_flight_batches,
        recurrent_states: None,
        window_kept_pages: None,
        host_cache_pages: OwnHostCache::NONE,
        prompt_ends_offloaded: false,
        tokens_per_host_state: None,
    }
}

/// Two decode rules that nobody has.
const ONE: DecodeRule = DecodeRule {
    id: "toy/one",
    vocab: |_| None,
    settings: token_settings,
};
const TWO: DecodeRule = DecodeRule {
    id: "toy/two",
    vocab: |_| None,
    settings: token_settings,
};

/// **The scheduler gets the pages that the target's policy names**, eight where it names none, and
/// one where it names 0, with which a request would wait for ever.
#[test]
fn a_target_names_the_pages_that_a_request_takes_at_once() {
    struct Pages<const N: u32>;
    impl<const N: u32> crate::policy::SchedulingPolicy for Pages<N> {
        fn describe(&self) -> Vec<String> {
            vec![format!("{N} pages at once")]
        }
        fn pages_at_once(&self) -> u32 {
            N
        }
    }
    let of: [crate::PolicyOf; 4] = [
        || Box::new(ByArrival),
        || Box::new(Pages::<1>),
        || Box::new(Pages::<3>),
        || Box::new(Pages::<0>),
    ];
    assert_eq!(of.map(pages_at_once), [8, 1, 3, 1]);
}

/// **A prompt is cut where the target's policy says**, and where a page ends if it says nothing. A
/// model with recurrent states is cut where a page ends whatever the policy says, and one that
/// takes a prompt token by token is not cut otherwise.
#[test]
fn a_target_names_where_a_prompt_is_cut() {
    struct Cuts;
    impl crate::policy::SchedulingPolicy for Cuts {
        fn describe(&self) -> Vec<String> {
            vec![]
        }
        fn cuts_prompts_at(&self) -> Option<std::num::NonZeroU32> {
            std::num::NonZeroU32::new(64)
        }
    }
    let cuts: crate::PolicyOf = || Box::new(Cuts);
    let by_arrival: crate::PolicyOf = || Box::new(ByArrival);
    assert_eq!(cuts_prompts_at(cuts, PromptForm::Pieces, false), Some(64));
    assert_eq!(cuts_prompts_at(by_arrival, PromptForm::Pieces, false), None);
    assert_eq!(cuts_prompts_at(cuts, PromptForm::Pieces, true), None);
    assert_eq!(cuts_prompts_at(cuts, PromptForm::OneToken, false), None);
}

/// A target of a device that nobody has: one GPU, two folders of its own, and no kernel.
const TOY: Application = Application {
    name: "toy",
    card: Card {
        device_noun: "Toy",
        most_ranks: 1,
        gpus: || Ok(Listed { own: 1, all: 2 }),
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        kernels: CardKernels {
            manifests: Files::Folder("toy/manifests"),
            digests: &[],
            object_suffix: ".toy",
        },
        groups: &[
            TargetGroup {
                name: "runtime",
                files: Files::Listed {
                    list: "lists/files",
                    root: "--runtime",
                },
            },
            TargetGroup {
                name: "more of it",
                files: Files::Listed {
                    list: "lists/more",
                    root: "--runtime",
                },
            },
            TargetGroup {
                name: "picks",
                files: Files::CommittedList(""),
            },
        ],
        several: None,
        host_copies_seen: false,
        several_beside_a_window: false,
        several_beside_states: false,
        load_holds: None,
        chips: None,
        root: Root {
            constants,
            runtime: || [0; 32],
            sha256,
            file_digest: sha256,
            built_for_avx2: || false,
            operator_descriptions: &[
                ("toy/wide", "twice toy/plain's bound"),
                ("toy/wider", "four times"),
            ],
            look_first: |_| Ok(()),
            open: |_, _, _, _| Err(NoSession::Stopped),
            untested_driver: None,
        },
    },
    model: &Llama31,
    catalog: || KernelCatalogWire {
        entries: vec![],
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![],
    },
    plans: planner,
    pictures: None,
    stand_ins: &["no GPU, and nothing is opened"],
    config: BootConfig {
        world: on(1, 100, 1),
        rules: &[ONE],
        step_limit_secs: 60,
    },
    policy: || Box::new(ByArrival),
    measured: Measured {
        initial_copy_pacing: CopyPacing {
            pages: 1,
            page_time: Duration::from_millis(1),
        },
        draft_prior: None,
        side_by_side_tokens: 0,
    },
};
/// The same, on two GPUs.
const TOYS: Application = Application {
    card: Card {
        several: Some(MultiGpu {
            name: "links",
            files: &[("--link", "link.so"), ("--tune", "tune.so")],
            max_in_flight_batches: 1,
            library_bytes: |_| 0,
            opening_bytes: 0,
            check_library_capacity: |_, _| Ok(None),
        }),
        ..TOY.card
    },
    config: BootConfig {
        world: on(2, 80, 1),
        rules: &[ONE, TWO],
        step_limit_secs: 60,
    },
    ..TOY
};
/// A model that is served on one of the same cards alone.
const ONE_OF_TOYS: Application = Application {
    config: TOY.config,
    ..TOYS
};

/// What `coral serve toy <dir>` prints for `target`, with `more` words. It is refused, as each
/// start here is.
fn serve(target: &Application, dir: &Path, more: &[&str]) -> Result<String, std::io::Error> {
    let at = dir.display().to_string();
    let words = [&["serve", "toy", &at, "127.0.0.1:0", FLAG], more].concat();
    let (args, mut out) = (
        words.into_iter().map(str::to_string).collect::<Vec<_>>(),
        vec![],
    );
    assert_eq!(
        coral_server_command::run(&args, &[target], &mut out)?,
        coral_server_command::REFUSED
    );
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// **The options are the shared ones and those that the groups name**, a root that two groups share
/// once, and the files of several GPUs only for a target that serves on them.
#[test]
fn the_options_follow_from_the_groups() {
    let one =
        "--kernels --objects --runtime --pages --gpus --name --prefix-cache --state-every-tokens --window-kept-pages --keep-prompt-ends --draft-tokens --draft-tokens-from --enable-prompt-tokens-details --max-in-flight --host-cache-pages --max-copy-pages --host-cache-states --offload-free-divisor --running-tokens";
    assert_eq!(TOY.options().join(" "), one);
    assert_eq!(
        TOYS.options().join(" "),
        one.replace("--name", "--link --tune --name")
    );
    assert_eq!(
        ONE_OF_TOYS.options().join(" "),
        one,
        "the card could, the model is not served there"
    );
}

/// The card of [`TOY`] with a start on untested drivers, on a machine where `unlisted` says which
/// driver runs.
fn with_drivers(unlisted: fn() -> Result<Option<String>, String>) -> Application {
    let start = UntestedDriverStart {
        unlisted,
        open: |_, _, _, _| Err(NoSession::Stopped),
        opened: || None,
    };
    let root = Root {
        untested_driver: Some(start),
        ..TOY.card.root
    };
    Application {
        card: Card { root, ..TOY.card },
        ..TOY
    }
}

/// **An untested driver is allowed by a word of the command line alone**, and said before all else.
/// A card without a list of drivers does not know the word; a driver that may not start even so is
/// refused before a file is read; and no variable of the environment stands for the word.
#[test]
fn the_word_for_an_untested_driver_is_of_the_command_line_alone() -> Result<(), std::io::Error> {
    let nowhere = Path::new("/nowhere");
    let first = |said: &str| said.lines().next().unwrap_or_default().to_string();
    let said = serve(&TOY, nowhere, &[ALLOW_UNTESTED_DRIVER])?;
    assert!(
        said.contains(&format!(
            "refused: unknown option `{ALLOW_UNTESTED_DRIVER}`; options: ["
        )),
        "{said}"
    );

    let untested = with_drivers(|| Ok(Some("595.45.04".to_string())));
    let said = serve(&untested, nowhere, &[ALLOW_UNTESTED_DRIVER])?;
    assert!(first(&said).starts_with("toy: THIS RUN IS OUTSIDE CORAL'S GUARANTEE: untested driver, outside the tested guarantee. Driver 595.45.04 "), "{said}");
    let refused = |more: &[&str], why: &str| {
        let said = serve(&untested, nowhere, more)?;
        assert!(said.contains(why), "{why}: {said}");
        Ok::<(), std::io::Error>(())
    };
    refused(
        &[ALLOW_UNTESTED_DRIVER, ALLOW_UNTESTED_DRIVER],
        "given twice",
    )?;
    refused(&[ALLOW_UNTESTED_DRIVER, "yes"], "unknown option `yes`")?;

    let tested = with_drivers(|| Ok(None));
    let said = serve(&tested, nowhere, &[ALLOW_UNTESTED_DRIVER])?;
    assert_eq!(
        first(&said),
        format!("toy: the driver is a tested build, so {ALLOW_UNTESTED_DRIVER} changes nothing")
    );

    let below = with_drivers(|| Err("driver 570.1 is below 580".to_string()));
    let said = serve(&below, nowhere, &[ALLOW_UNTESTED_DRIVER])?;
    assert_eq!(
        said,
        "coral serve toy: refused: driver 570.1 is below 580\n"
    );
    // Without the word nobody asks for the driver, and the start says what it says of a card
    // without a list.
    assert_eq!(serve(&below, nowhere, &[])?, serve(&TOY, nowhere, &[])?);

    // The same start as a process of its own, with names in its environment that somebody could
    // take for the word.
    const CHILD: &str = "CORAL_TEST_NO_WORD";
    if std::env::var_os(CHILD).is_some() {
        println!("said: {}", serve(&untested, nowhere, &[])?);
        return Ok(());
    }
    let name = "boot::tests::the_word_for_an_untested_driver_is_of_the_command_line_alone";
    let out = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, "1")
        .envs(
            [
                "CORAL_ALLOW_UNTESTED_DRIVER",
                "ALLOW_UNTESTED_DRIVER",
                "CORAL_SERVE_ARGS",
            ]
            .map(|n| (n, ALLOW_UNTESTED_DRIVER)),
        )
        .output()?;
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        said.contains("said: ") && !said.contains("OUTSIDE") && !said.contains("untested driver"),
        "{said}"
    );
    Ok(())
}

/// An operator reads which build it was: each of its files, by path and SHA-256.
#[test]
fn an_untested_driver_is_named_by_its_files() {
    let d = crate::UntestedDriver {
        version: "595.45.04".to_string(),
        files: vec![("/a/libcuda.so.1".to_string(), [0xab; 32])],
        unchecked: vec!["libb.so.1".to_string()],
    };
    assert_eq!(
        d.lines("toy", "Toy"),
        [
            "toy: untested driver, outside the tested guarantee: the Toy opened on driver 595.45.04 with (SHA-256):".to_string(),
            format!("  /a/libcuda.so.1: {}", "ab".repeat(32)),
            "toy: this driver also names libb.so.1, a library that Coral does not check. If the driver loads it at the start, the start is refused, after its code has run".to_string(),
        ]
    );
}

/// **A start with an option's old name is refused by that name**, and not served without what it
/// asked for. Control: the same start with the new name gets past the options.
#[test]
fn an_option_by_its_old_name_is_refused_by_name() -> Result<(), std::io::Error> {
    let empty = dir("old-options")?;
    for (old, new) in [
        ("--far-pages", "--host-cache-pages"),
        ("--far-states", "--host-cache-states"),
        ("--far-copy-pages", "--max-copy-pages"),
        ("--far-room", "--offload-free-divisor"),
        ("--state-every-words", "--state-every-tokens"),
        ("--running-words", "--running-tokens"),
    ] {
        let unknown = |name: &str, said: &str| {
            said.contains(&format!("refused: unknown option `{name}`; options: ["))
        };
        let said = serve(&TOY, &empty, &[old, "9"])?;
        assert!(unknown(old, &said) && said.contains(new), "{said}");
        let said = serve(&TOY, &empty, &[new, "9"])?;
        assert!(!unknown(new, &said), "{said}");
    }
    Ok(())
}

/// Beside a drafter the text goes on behind the drafter's tokens where the prior says how often
/// those are accepted and a step takes more: then a start may name the drafter's own number, for
/// none from the text, or all that a step takes. Without such a prior the drafter's own number is
/// all that a start may name, as before.
#[test]
fn a_text_goes_on_behind_a_drafter_that_was_measured() {
    use coral_server_worker::TextDraftsPerStep::ByWorth;
    const BOTH: coral_server_scheduling_policy::AcceptancePrior =
        coral_server_scheduling_policy::AcceptancePrior {
            drafter: &[0.9; 6],
            rates: [[0.5; 5]; 9],
            submitted: 1.0,
        };
    let of = |said, width| options::text_drafts(said, width, true, Some(&BOTH));
    let both = Ok(Some(ByWorth(5, &BOTH)));
    assert_eq!((of(None, 12), of(Some("11"), 12)), (both.clone(), both));
    for (said, width) in [
        (Some("6"), 12),
        (Some("0,1"), 12),
        (None, 7),
        (Some("6"), 7),
        (None, 5),
    ] {
        assert_eq!(of(said, width), Ok(None), "{said:?} {width}");
    }
    for said in ["0", "5", "7", "12", "5,1", "a", "0,0"] {
        assert!(
            of(Some(said), 12).is_err_and(|why| why.starts_with("--draft-tokens ")),
            "{said}"
        );
    }
}

/// The answers of all requests are searched where the target does so, as many draft tokens are
/// tried as are worth it, and the start does not say `own`. Every start may say `own`.
#[test]
fn a_start_says_whose_answers_are_searched_for_draft_tokens() {
    let of = options::drafts_from_all_answers;
    for (said, all, searched, want) in [
        (None, true, true, true),
        (None, true, false, false),
        (None, false, true, false),
        (Some("own"), true, true, false),
        (Some("own"), false, false, false),
        (Some("server"), true, true, true),
    ] {
        assert_eq!(
            of(said, all, searched),
            Ok(want),
            "{said:?} {all} {searched}"
        );
    }
    for (said, all, searched, why) in [
        ("server", false, true, "own text alone"),
        ("server", true, false, "without --draft-tokens"),
        ("client", true, true, "server or own"),
    ] {
        let told = of(Some(said), all, searched).unwrap_err();
        assert!(told.contains(why), "{told}");
    }
}

/// Draft tokens from a request's text: as many as are worth it, up to the number that the start
/// names; none where the target measured no prior, and none by 0. Two numbers are always so many,
/// where a step takes them and no drafter proposes them. One number is refused where it is more
/// than a step takes, or another one than the drafter's.
#[test]
fn a_start_says_how_many_draft_tokens_come_from_a_text() {
    use coral_server_worker::TextDraftsPerStep::{ByWorth, Fixed};
    const PRIOR: coral_server_scheduling_policy::AcceptancePrior =
        coral_server_scheduling_policy::AcceptancePrior {
            drafter: &[],
            rates: [[0.5; 5]; 9],
            submitted: 1.0,
        };
    let of = |said, width, drafter| options::text_drafts(said, width, drafter, Some(&PRIOR));
    assert_eq!(of(None, 6, false), Ok(Some(ByWorth(5, &PRIOR))));
    assert_eq!(options::text_drafts(None, 6, false, None), Ok(None));
    assert_eq!(
        options::text_drafts(Some("3,2"), 6, false, None),
        Ok(Some(Fixed(3, 2)))
    );
    assert_eq!(of(Some("3,2"), 6, false), Ok(Some(Fixed(3, 2))));
    for (said, n) in [("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5)] {
        assert_eq!(
            of(Some(said), 6, false),
            Ok(Some(ByWorth(n, &PRIOR))),
            "{n}"
        );
    }
    assert_eq!(of(Some("3"), 4, true), Ok(None), "the drafter's own number");
    for (said, width, drafter) in [
        (None, 1, false),
        (None, 6, true),
        (Some("0,1"), 6, false),
        (Some("0,1"), 1, false),
        (Some("0,1"), 6, true),
        (Some("0"), 6, false),
        (Some("0"), 1, false),
    ] {
        assert_eq!(
            of(said, width, drafter),
            Ok(None),
            "{said:?} {width} {drafter}"
        );
    }
    for (said, width, drafter) in [
        ("6,1", 6, false),
        ("1,1", 1, false),
        ("1,1", 6, true),
        ("3,0", 6, false),
        ("a,1", 6, false),
        ("6", 6, false),
        ("1", 1, false),
        ("2", 4, true),
        ("0", 4, true),
        ("a", 6, false),
        ("-1", 6, false),
    ] {
        assert!(
            of(Some(said), width, drafter).is_err_and(|why| why.starts_with("--draft-tokens ")),
            "{said} {width}"
        );
    }
    let why = of(Some("7"), 6, false).unwrap_err();
    assert_eq!(
        why,
        "--draft-tokens 7: this target has kernels and plans for 0 to 5 draft tokens a request"
    );
    let why = options::text_drafts(Some("3"), 6, false, None).unwrap_err();
    assert!(
        why.ends_with("so say behind a match of how many tokens too, as 3,1"),
        "{why}"
    );
}

/// **A second GPU is refused by name for a target that serves on one**, before a file of the
/// checkpoint is looked at: the directory holds none. Control: a target that serves on several gets
/// past this check, to the pins.
#[test]
fn a_target_on_one_gpu_refuses_two() -> Result<(), std::io::Error> {
    let empty = dir("one")?;
    for one in [&TOY, &ONE_OF_TOYS] {
        let said = serve(one, &empty, &["--gpus", "0,1"])?;
        assert!(
            said.ends_with(
                "coral serve toy: refused: --gpus 0,1: the Toy target serves on one GPU\n"
            ),
            "{said}"
        );
    }
    let said = serve(&TOYS, &empty, &["--gpus", "0,1,2"])?;
    assert!(
        said.ends_with("refused: --gpus 0,1,2: the Toy target serves on 2 GPUs\n"),
        "{said}"
    );
    let said = serve(&TOYS, &empty, &["--gpus", "0,1"])?;
    assert!(said.contains(coral_server_command::PINS), "{said}");
    std::fs::remove_dir_all(&empty)
}

/// **A GPU of `--gpus` that is not there is refused before a file of the checkpoint is looked at**:
/// the directory given holds none, not even the pins. The numbers are the vendor's, which counts
/// the other GPU too. Control: with GPUs that are there the same command gets past this check, to
/// the pins.
#[test]
fn a_gpu_that_is_not_there_is_refused_before_the_checkpoint_is_read() -> Result<(), std::io::Error>
{
    let empty = dir("gpus")?;
    for (target, there) in [
        (&TOY, &["--gpus", "1"][..]),
        (&TOYS, &["--gpus", "1,0"]),
        (&TOY, &[]),
    ] {
        let said = serve(target, &empty, there)?;
        assert!(
            said.contains("toy: the driver lists 1 Toy\n")
                && said.contains(coral_server_command::PINS),
            "{there:?}: {said}"
        );
    }
    for (target, not) in [(&TOY, "2"), (&TOYS, "0,7")] {
        let said = serve(target, &empty, &["--gpus", not])?;
        let gpu = &not[not.len() - 1..];
        let why = format!(
            "refused: --gpus: there is no GPU {gpu}: the driver lists 2, numbered from 0\n"
        );
        assert!(
            said.ends_with(&why) && !said.contains(coral_server_command::PINS),
            "{said}"
        );
    }
    std::fs::remove_dir_all(&empty)
}

/// **A target serves on its own number of GPUs, and on no other.** A start of one for four on
/// three, on one, or without `--gpus`, which is one, is refused before a file is looked at, and the
/// refusal names the four. Control: on four it gets past this check, to the driver's list.
#[test]
fn another_number_of_gpus_is_refused_by_name() -> Result<(), std::io::Error> {
    const LARGE: Application = Application {
        config: BootConfig {
            world: on(4, 90, 1),
            ..TOYS.config
        },
        ..TOYS
    };
    const _: () = assert!(LARGE.config.right_for(&LARGE.card));
    let empty = dir("numbers")?;
    for (asked, list) in [
        (&["--gpus", "0,1,2"][..], "0,1,2"),
        (&["--gpus", "1"], "1"),
        (&[], "0"),
    ] {
        let said = serve(&LARGE, &empty, asked)?;
        assert!(
            said.ends_with(&format!(
                "refused: --gpus {list}: the Toy target serves on 4 GPUs\n"
            )) && !said.contains(coral_server_command::PINS),
            "{said}"
        );
    }
    let said = serve(&LARGE, &empty, &["--gpus", "0,1,2,3"])?;
    assert!(
        said.ends_with("refused: --gpus: there is no GPU 2: the driver lists 2, numbered from 0\n"),
        "{said}"
    );
    // The same number on a card that serves alone.
    let said = serve(
        &Application {
            card: TOY.card,
            ..LARGE
        },
        &empty,
        &["--gpus", "0,1,2,3"],
    )?;
    assert!(
        said.ends_with(
            "serves on no number of GPUs: its card serves alone, and the target is for several\n"
        ),
        "{said}"
    );
    std::fs::remove_dir_all(&empty)
}

/// **A target that is set up wrong is refused by its name before a file is looked at**: there is
/// none, not even the pins. Wrong are a 0 in any number, more batches in flight than the card
/// allows on several GPUs, no rule, one rule twice, and a step's limit of 0 or of more than 600
/// seconds. Control: right ones get past this check, to the pins.
#[test]
fn a_target_that_is_set_up_wrong_is_refused_by_name() -> Result<(), std::io::Error> {
    let empty = dir("settings")?;
    let said = |world: WorldConfig, rules: &'static [DecodeRule], step_limit_secs: u32| {
        let config = BootConfig {
            world,
            rules,
            step_limit_secs,
        };
        let gpus = if world.devices > 1 { "0,1" } else { "0" };
        serve(&Application { config, ..TOYS }, &empty, &["--gpus", gpus])
            .map(|said| (config.right_for(&TOYS.card), said))
    };
    const RIGHT: WorldConfig = on(1, 100, 1);
    const TWO_GPUS: WorldConfig = on(2, 80, 1);
    const WRONG: [(WorldConfig, &[DecodeRule]); 10] = [
        (on(0, 100, 1), &[ONE]),
        (on(2, 0, 1), &[ONE]),
        (on(2, 80, 0), &[ONE]),
        (on(2, 80, 2), &[ONE]),
        (on(1, 100, 9), &[ONE]),
        (
            WorldConfig {
                page_rows: 0,
                ..TWO_GPUS
            },
            &[ONE],
        ),
        (
            WorldConfig {
                recurrent_states: Some(0),
                ..TWO_GPUS
            },
            &[ONE],
        ),
        (
            WorldConfig {
                tokens_per_host_state: Some(0),
                ..TWO_GPUS
            },
            &[ONE],
        ),
        (RIGHT, &[ONE, TWO, ONE]),
        (RIGHT, &[]),
    ];
    for (world, rules) in WRONG {
        let (right, said) = said(world, rules, 60)?;
        assert!(!right, "{world:?}");
        let ids = rules.iter().map(|r| r.id).collect::<Vec<_>>().join(", ");
        let why = format!("and has {world:?}; it needs at least one decode rule, none twice, and has [{ids}]; and a step's limit of 1 to 600 s, and has 60 s\n");
        // Without a rule the command line refuses it before, as every target that names none.
        let named = "coral serve toy: refused: the target toy is set up wrong: ";
        let told = if rules.is_empty() {
            "the target names no decode rule"
        } else {
            named
        };
        assert!(
            said.contains(told) && (rules.is_empty() || said.ends_with(&why)),
            "{said}"
        );
        assert!(!said.contains(coral_server_command::PINS), "{said}");
    }
    for secs in [0, 601] {
        let (right, said) = said(RIGHT, &[ONE], secs)?;
        let why = format!("and a step's limit of 1 to 600 s, and has {secs} s\n");
        assert!(
            !right && said.ends_with(&why) && !said.contains(coral_server_command::PINS),
            "{said}"
        );
    }
    assert!(
        [1, 600].iter().all(|&s| BootConfig {
            step_limit_secs: s,
            ..TOYS.config
        }
        .right_for(&TOYS.card)),
        "control: the ends"
    );
    const OTHER: [(WorldConfig, &[DecodeRule]); 2] =
        [(on(1, 100, 8), &[ONE]), (TWO_GPUS, &[ONE, TWO])];
    for (world, rules) in OTHER {
        let (right, said) = said(world, rules, 60)?;
        assert!(right && said.contains(coral_server_command::PINS), "{said}");
    }
    // Two batches on several GPUs, on a card that allows them there; three are refused with its
    // number.
    let two = MultiGpu {
        max_in_flight_batches: 2,
        name: "links",
        files: &[],
        library_bytes: |_| 0,
        opening_bytes: 0,
        check_library_capacity: |_, _| Ok(None),
    };
    let said = [2, 3].map(|depth| {
        let config = BootConfig {
            world: on(2, 80, depth),
            ..TOYS.config
        };
        let card = Card {
            several: Some(two),
            ..TOYS.card
        };
        serve(
            &Application {
                card,
                config,
                ..TOYS
            },
            &empty,
            &["--gpus", "0,1"],
        )
    });
    let [right, wrong] = said;
    assert!(right?.contains(coral_server_command::PINS));
    let wrong = wrong?;
    assert!(
        wrong.contains("the target toy is set up wrong: ")
            && wrong.contains(", on several GPUs a depth of at most 2, and has"),
        "{wrong}"
    );
    std::fs::remove_dir_all(&empty)
}

/// **The rules that the ledger judges are those that are served**: the ids of the one list, in its
/// order.
#[test]
fn the_ids_are_those_of_the_rules_that_are_served() {
    assert_eq!(
        (TOY.rules(), TOYS.rules()),
        (vec!["toy/one"], vec!["toy/one", "toy/two"])
    );
}

/// **What the process's variables refuse is refused first**: before the driver's list, which is not
/// to be had here, and before a file of the checkpoint, of which there is none. Control: for one
/// GPU this target's look passes, and the list is asked.
#[test]
fn a_variable_is_refused_before_anything_is_looked_for() -> Result<(), std::io::Error> {
    let empty = dir("variables")?;
    let look_first = |gpus: u32| {
        if gpus > 1 {
            Err(format!("LINKS_ALGO=tree is set, for {gpus} GPUs"))
        } else {
            Ok(())
        }
    };
    let root = Root {
        look_first,
        ..TOYS.card.root
    };
    let target = Application {
        card: Card {
            gpus: || Err("no list".to_string()),
            root,
            ..TOYS.card
        },
        ..TOYS
    };
    let said = serve(&target, &empty, &["--gpus", "0,1"])?;
    assert!(
        said.ends_with("coral serve toy: refused: LINKS_ALGO=tree is set, for 2 GPUs\n"),
        "{said}"
    );
    let said = serve(
        &Application {
            config: TOY.config,
            ..target
        },
        &empty,
        &["--gpus", "0"],
    )?;
    assert!(
        said.ends_with("coral serve toy: refused: no list\n"),
        "{said}"
    );
    std::fs::remove_dir_all(&empty)
}

/// **Why there is no session, in words**: a refusal of startup, a lost state, and a session that
/// did not start, with the close. A close that fails says that the devices did not come to rest,
/// and so does a lost state, which nobody can close.
#[test]
fn a_target_without_a_session_says_why() {
    let said = |why| TOY.no_session(why, &[3], &HostCacheFootprint::default());
    let refused = |why: &str| NotServed::Refused(why.to_string());
    let not_opened = |closed| {
        said(NoSession::Refused {
            why: OpenRefusedWire::NoDevice,
            closed,
        })
    };
    assert_eq!(
        not_opened(Ok(())),
        refused("the Toy did not open: NoDevice")
    );
    let held =
        "the Toy did not open: NoDevice; and a GPU did not come to rest: Device { cause: None }";
    assert_eq!(
        not_opened(Err(FaultWire::Device { cause: None })),
        NotServed::NotAtRest(held.to_string())
    );
    assert_eq!(
        said(NoSession::Stopped),
        NotServed::NotAtRest("the Toy stopped as it opened".to_string())
    );
    let no_session = |closed| NoSession::NotStarted {
        why: OpenRefusedWire::Table,
        closed,
    };
    let closed = "the Toy's session did not start: Table; the GPUs are closed";
    assert_eq!(said(no_session(Ok(()))), refused(closed));
    let fault = "the Toy's session did not start: Table; and the GPUs did not close: Panicked";
    assert_eq!(
        said(no_session(Err(FaultWire::Panicked))),
        NotServed::NotAtRest(fault.to_string())
    );
}

/// The window's pages before a prompt's end are kept on the GPU alone unless a start says `host`,
/// or its target does and it says nothing, and only one that shares prefixes behind a window and
/// offloads conversations can.
#[test]
fn prompt_ends_are_offloaded_where_the_start_says_so() {
    for (shares, offloads) in [(true, true), (true, false), (false, true), (false, false)] {
        for ours in [true, false] {
            let of = |said| prompt_ends_offloaded(said, ours, shares, offloads);
            assert_eq!(
                (of(None), of(Some("gpu"))),
                (Ok(ours && shares && offloads), Ok(false))
            );
            assert_eq!(
                of(Some("off")),
                Err("--keep-prompt-ends off: gpu or host".to_string())
            );
        }
    }
    let host = |shares, offloads| prompt_ends_offloaded(Some("host"), false, shares, offloads);
    assert_eq!(host(true, true), Ok(true));
    assert_eq!(
        host(true, false),
        Err("--keep-prompt-ends host: it needs --host-cache-pages".to_string())
    );
    for offloads in [true, false] {
        assert!(host(false, offloads)
            .is_err_and(|w| w.contains("no request shares pages behind a sliding window")));
    }
}

/// **How a served model's texts keep their states**: the start says the tokens of a stretch, and
/// the two numbers of pages are the same for each target.
#[test]
fn a_later_state_is_looked_for_within_so_many_pages() {
    for each in [0, 32_768] {
        for prompt_ends_offloaded in [false, true] {
            let how = StatesKept {
                tokens_between_states: each,
                lookback: 256,
                max_pages_searched: 768,
                prompt_ends_offloaded,
            };
            assert_eq!(states_kept(each, prompt_ends_offloaded), how);
        }
    }
}

/// A text keeps a state on its way in each stretch of 32,768 tokens, unless the start says others
/// or none; a model without states can be told 0 alone.
#[test]
fn the_tokens_of_a_stretch_are_a_number() {
    assert_eq!(
        (states_each(None, true), states_each(None, false)),
        (Ok(32_768), Ok(32_768))
    );
    for (said, tokens) in [("0", 0), ("16384", 16_384)] {
        assert_eq!(states_each(Some(said), true), Ok(tokens));
    }
    assert_eq!(
        states_each(Some("0"), false),
        Ok(0),
        "none is what it keeps"
    );
    assert!(
        states_each(Some("16384"), false).is_err_and(|e| e.contains("keeps no recurrent state"))
    );
    for wrong in ["", "-1", "often", "99999999999"] {
        assert!(states_each(Some(wrong), true)
            .is_err_and(|e| e.starts_with(&format!("--state-every-tokens {wrong}: "))));
    }
}

/// The words that the option says are the limit for those who have a request slot together; without
/// it and with 0 there is none. A model without pages is refused one.
#[test]
fn the_tokens_of_all_who_run_are_a_number() {
    assert_eq!(
        (
            active_request_token_budget(None, true),
            active_request_token_budget(Some("0"), true)
        ),
        (Ok(None), Ok(None))
    );
    assert_eq!(
        active_request_token_budget(Some("1750000"), true),
        Ok(Some(1_750_000))
    );
    assert_eq!(
        (
            active_request_token_budget(None, false),
            active_request_token_budget(Some("0"), false)
        ),
        (Ok(None), Ok(None))
    );
    assert!(active_request_token_budget(Some("640"), false)
        .is_err_and(|e| e.contains("keeps no pages")));
    for wrong in ["", "-1", "all", "99999999999999999999999"] {
        let why = active_request_token_budget(Some(wrong), true);
        assert!(
            why.is_err_and(|e| e.starts_with(&format!("--running-tokens {wrong}: "))),
            "{wrong}"
        );
    }
}

/// A start says the limit for those who have a request slot together, that less than a page lets
/// each run alone, and nothing of a limit that the pool of 100 pages does not reach.
#[test]
fn a_start_says_the_limit_that_somebody_can_reach() {
    let line = |tokens| running_line(tokens, (100, 64));
    assert_eq!(
        [line(None), line(Some(6_400)), line(Some(u64::MAX))],
        [None, None, None]
    );
    assert!(line(Some(6_399)).is_some_and(|l| l.ends_with("no more than 6399 tokens")));
    assert!(line(Some(64)).is_some_and(|l| l.ends_with("no more than 64 tokens")));
    assert_eq!(
        line(Some(63)),
        Some("63 tokens are less than a page of 64: each request runs alone".into())
    );
}

/// **As many batches are in flight as the option says, else as the target does**: one more than the
/// card was tried with, none, and what is no number are refused with what was said.
#[test]
fn the_batches_in_flight_are_the_option_s_or_the_target_s() {
    assert_eq!(
        [None, Some("1"), Some("2")].map(|said| in_flight(said, 1, 2)),
        [Ok(1), Ok(1), Ok(2)]
    );
    assert_eq!(
        [None, Some("1")].map(|said| in_flight(said, 2, 2)),
        [Ok(2), Ok(1)]
    );
    for said in ["3", "0", "two", "-1"] {
        let why = format!("--max-in-flight {said}: a number of batches from 1 to 2");
        assert_eq!(in_flight(Some(said), 1, 2), Err(why));
    }
    assert!(
        in_flight(Some("9"), 1, 100).is_err_and(|why| why.ends_with("from 1 to 8")),
        "no test had more than 8"
    );
}

/// The usage's details are off as vLLM's are, on by the word, and any other word is refused with
/// what was said.
#[test]
fn the_usage_s_details_are_on_or_off() {
    assert_eq!(
        [None, Some("off"), Some("on")].map(prompt_tokens_details),
        [Ok(false), Ok(false), Ok(true)]
    );
    let why = "--enable-prompt-tokens-details true: on or off";
    assert_eq!(
        prompt_tokens_details(Some("true")).err().as_deref(),
        Some(why)
    );
}

/// **Why a target did not open is told**, a lack of host memory in words; and a target without
/// stand-ins names none.
#[test]
fn a_refusal_is_told() {
    let own = TOY.opened_lines(OpenedWith {
        model: [1; 32],
        weights: vec![],
        files: vec![],
        devices: vec![0],
        other_operators: vec![],
        copies: HostCopyQueue::Unused,
    });
    assert!(!own.iter().any(|l| l.contains("stand-in")), "{own:?}");
    assert_eq!(
        TOY.not_opened(&OpenRefusedWire::NoDevice),
        "the Toy did not open: NoDevice"
    );
    let own =
        "LD_LIBRARY_PATH is set: a \"pinned\" library reads nothing; unset it and start again";
    assert_eq!(
        TOY.not_opened(&OpenRefusedWire::Device { why: own.into() }),
        format!("the Toy did not open: {own}"),
        "the device's own words, as they are"
    );
    let full = TOY.not_opened(&OpenRefusedWire::HostMemory {
        needs: 900,
        has: 899,
        largest: vec![],
    });
    assert!(
        full.starts_with(
            "the Toy did not open: the host has too little free memory to load the model: 900 bytes needed"
        ),
        "{full}"
    );
    assert!(full.contains("899 bytes were free"), "{full}");
}

/// **Each operator that no node of the model computes is named**, in the last lines, a line an id:
/// whether it is the model's with other numbers, the library's words or that nothing states its
/// bound, and the numbers of every one, also where the library has words. What the library has
/// words for and the plans have not is not named; and plans without one print no line more.
#[test]
fn each_operator_that_is_not_the_models_is_named() {
    let lines = |target: &Application, others: &[(&str, &[u64], bool)]| {
        let other = |(id, words, id_in_model): &(&str, &[u64], bool)| OtherOperator {
            id: id.to_string(),
            words: words.to_vec(),
            id_in_model: *id_in_model,
        };
        target.opened_lines(OpenedWith {
            model: [1; 32],
            weights: vec![[4; 32]],
            files: vec![],
            devices: vec![0],
            other_operators: others.iter().map(other).collect(),
            copies: HostCopyQueue::Unused,
        })
    };
    let silent = Application {
        card: Card {
            root: Root {
                operator_descriptions: &[],
                ..TOY.card.root
            },
            ..TOY.card
        },
        ..TOY
    };
    let others: [(&str, &[u64], bool); 6] = [
        ("toy/wide", &[8], false),
        ("toy/plain", &[4, 0], true),
        ("toy/new", &[], false),
        ("toy/wide", &[9], false),
        ("toy/wider", &[5], true),
        ("toy/plain", &[4, 7], true),
    ];
    let unknown = "and nothing states how wide its error bound is";
    for (target, wide, wider) in [
        (&TOY, "twice toy/plain's bound", "four times"),
        (&silent, unknown, unknown),
    ] {
        let said = [
            format!("toy/wide: not the model's operator, {wide}: [8] [9]"),
            format!("toy/plain: the model's operator with other numbers, {unknown}: [4, 0] [4, 7]"),
            format!("toy/new: not the model's operator, {unknown}: []"),
            format!("toy/wider: the model's operator with other numbers, {wider}: [5]"),
        ];
        let (plain, more) = (lines(target, &[]), lines(target, &others));
        assert_eq!(
            (&more[..plain.len()], &more[plain.len()..]),
            (&plain[..], &said[..])
        );
        assert!(!plain.iter().any(|l| l.contains("bound")), "{plain:?}");
    }
}

/// **Which queue the copies to the host's memory have is said in one line**, with the condition
/// that failed where it is the steps', and not at all where no plan copies.
#[test]
fn the_queue_of_the_copies_is_told() {
    let said = |copies| {
        let with = OpenedWith {
            model: [1; 32],
            weights: vec![],
            files: vec![],
            devices: vec![0],
            other_operators: vec![],
            copies,
        };
        TOY.opened_lines(with)
            .into_iter()
            .filter(|l| l.contains("offload to the host cache"))
            .collect::<Vec<_>>()
    };
    assert_eq!(said(HostCopyQueue::Unused), Vec::<String>::new());
    let one = |queue: &str| {
        [format!(
            "{}: offload to the host cache and restore {queue}",
            TOY.name
        )]
    };
    assert_eq!(
        said(HostCopyQueue::Own),
        one("have a queue of their own, the copy stream")
    );
    // And when they go, where a pass runs behind each step: on their own queue alone.
    let shared = HostCopyQueue::Steps {
        why: "two GPUs run the plans",
        plan: None,
    };
    let own = |most| copies_beside_passes(HostCopyQueue::Own, true, most).unwrap_or_default();
    assert!(
        own(None).contains("behind a step's launch")
            && own(None).ends_with("the server counts how many go at once, by its own times")
    );
    assert!(own(Some("256")).ends_with("at most 256 go at once, as the start says"));
    for (copies, passes) in [
        (HostCopyQueue::Own, false),
        (shared, true),
        (HostCopyQueue::Unused, true),
    ] {
        assert_eq!(
            copies_beside_passes(copies, passes, None),
            None,
            "{copies:?}"
        );
    }
    let steps = |plan| {
        said(HostCopyQueue::Steps {
            why: "a plan that proposes tokens reads the pages that requests keep",
            plan,
        })
    };
    assert_eq!(
        steps(None),
        one("share the queue of the steps, since a plan that proposes tokens reads the pages that requests keep")
    );
    assert_eq!(steps(Some(4)), one("share the queue of the steps, since a plan that proposes tokens reads the pages that requests keep (plan 4)"));
}

/// Without a word for it the session has room for as many copies as the card has pages, for the
/// scheduler counts them where it can; a number that the start says is a limit.
#[test]
fn without_a_number_there_is_room_for_all_pages() {
    let asked = |copies, pages| HostCacheSizesWire {
        pages,
        recurrent_states: 0,
        max_copies_in_flight: copies,
    };
    let places = asked(64, vec![9]);
    assert_eq!(
        [None, Some("64")].map(|said| room_for_copies(&places, said, 19_456)),
        [19_456, 64]
    );
    assert_eq!(
        room_for_copies(&asked(0, vec![]), None, 19_456),
        0,
        "nothing is copied"
    );
}

/// **A session without the memory that it needs is refused in words**: the GPU has the number that
/// the user gave it, not its device id, with every number of the refusal and what to do; any other
/// refusal is printed as it is.
#[test]
fn a_lack_of_memory_names_the_gpu_as_the_user_does() {
    let first = constants().first_gpu;
    let full = |row| OpenRefusedWire::DeviceMemory {
        device: row,
        needs: 900,
        gave: 500,
        refused: 300,
        why: "no room".into(),
        code: Some(2),
    };
    let said = |row| not_started(&full(row), first, &[3, 0], &HostCacheFootprint::default());
    let numbers = "900 bytes needed; it gave 500 and refused a buffer of 300 (no room, code 2)";
    assert!(
        said(first).starts_with("GPU 3 did not") && said(first + 1).starts_with("GPU 0 did not"),
        "{}",
        said(first)
    );
    assert!(
        said(first).contains(numbers)
            && said(first).contains("Another process may hold memory there"),
        "{}",
        said(first)
    );
    assert!(
        said(first + 2).starts_with(&format!("GPU in row {} did not", first + 2)),
        "no GPU of the list has that row"
    );
    let host = not_started(
        &OpenRefusedWire::PinnedMemory {
            needs: 900,
            may: 800,
        },
        first,
        &[0],
        &HostCacheFootprint::default(),
    );
    assert!(
        host.starts_with("the host may not pin")
            && host.contains("900 bytes needed, 800 bytes that the server allows"),
        "{host}"
    );
    assert_eq!(
        not_started(
            &OpenRefusedWire::Table,
            first,
            &[0],
            &HostCacheFootprint {
                pages: vec![9],
                bytes: 700
            }
        ),
        "Table"
    );
}

/// **A driver that pins no more memory is refused with its code, and with the option that asks for
/// the most of it**: the pages as the user gave them, and their bytes. Without the option it is not
/// named.
#[test]
fn pinned_memory_that_the_driver_refuses_names_the_option() {
    let why = OpenRefusedWire::PinnedRefused {
        why: "the driver failed".into(),
        code: Some(2),
    };
    let said = |far: &HostCacheFootprint| not_started(&why, constants().first_gpu, &[0], far);
    let host_cache = |pages: &[u64]| HostCacheFootprint {
        pages: pages.to_vec(),
        bytes: 700,
    };
    let plain = "the driver did not give the pinned host memory that the session needs (the driver failed, code 2)";
    assert_eq!(said(&HostCacheFootprint::default()), plain);
    let asked = ". --host-cache-pages 9 asks for 700 bytes of it, and somewhat more is pinned, in whole blocks: start with fewer, or with --host-cache-pages 0 for none";
    assert_eq!(said(&host_cache(&[9])), format!("{plain}{asked}"));
    assert_eq!(
        said(&host_cache(&[9, 64])),
        format!("{plain}{}", asked.replacen("pages 9", "pages 9,64", 1)),
        "as the option has them"
    );
    let limit = not_started(
        &OpenRefusedWire::PinnedMemory {
            needs: 900,
            may: 800,
        },
        0,
        &[0],
        &host_cache(&[9]),
    );
    assert!(limit.ends_with(asked), "{limit}");
}

/// A new directory of the test's own.
fn dir(name: &str) -> Result<PathBuf, std::io::Error> {
    let d = std::env::temp_dir().join(format!("coral-serve-boot-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

/// Each GPU once, in the order given; anything else is refused.
#[test]
fn the_gpus_are_ordinals_and_each_is_there_once() {
    assert_eq!(
        (ordinals("0"), ordinals("1,0")),
        (Ok(vec![0]), Ok(vec![1, 0]))
    );
    assert!(["", "0,", "0,0", "-1", "a"]
        .iter()
        .all(|l| ordinals(l).is_err()));
}

/// Twice the pages on two GPUs; a product that no number holds is refused by name.
#[test]
fn the_most_pages_are_a_gpus_times_the_gpus() {
    assert_eq!(
        [1, 2].map(|gpus| most_pages(Some(21_056), gpus)),
        [Ok(Some(21_056)), Ok(Some(42_112))]
    );
    assert_eq!(
        most_pages(Some(u64::MAX), 2),
        Err(format!(
            "{} pages a GPU on 2 GPUs: too many pages",
            u64::MAX
        ))
    );
}

/// The configuration of tests/plans' tiny block diffusion model.
const BLOCK: &[u8] = br#"{"model_type":"block_diffusion","hidden_act":"silu","torch_dtype":"float32","max_prompt_words":4,
    "block_length":5,"vocab_size":11,"mask_token_id":10,"filled_after_round":[2,3,5],"num_hidden_layers":2,"hidden_size":16,
    "intermediate_size":24,"num_attention_heads":2,"rms_norm_eps_numerator":1,"rms_norm_eps_denominator":100000}"#;

/// **A block diffusion model is refused by its kind before any other file is looked at**: none is
/// there. Control, in `engines/llama31/mi210`: a model of a served kind gets past this check.
#[test]
fn a_block_diffusion_model_is_refused_by_its_kind() {
    let why = "config.json describes a model of the kind `block_diffusion`, and `coral serve toy` serves Llama 3.1";
    assert_eq!(TOY.model(BLOCK).err().as_deref(), Some(why));
}

/// The rotary table's file: its data starts at a multiple of 8, right after the header, and is all
/// of the table.
#[test]
fn the_rotary_file_holds_the_whole_table_after_an_aligned_header() {
    let table = MadeTable {
        name: "rope.cos_sin",
        dtype: "BF16",
        shape: vec![2, 4],
        bytes: vec![7; 16],
    };
    let file = tensors_file(&[table]);
    let (length, rest) = file.split_at(8);
    let length = u64::from_le_bytes(length.try_into().unwrap_or_default()) as usize;
    assert_eq!((length % 8, rest.len() - length), (0, 16));
    assert_eq!(rest[length..], [7; 16]);
    let head = String::from_utf8_lossy(&rest[..length]);
    assert_eq!(
        head.trim_end(),
        r#"{"rope.cos_sin":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#
    );
}

/// **A request slot for each request that the largest plan holds**: the served list has slots for
/// all 32, a list of one class of one request has a slot for one, and no list has slots for more
/// than the block table has lists. The scheduler takes the short list with that one request slot,
/// and refuses it with 32.
#[test]
fn the_largest_plan_says_how_many_requests_run_at_once() {
    let size = |requests, steps| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: requests != steps,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let (served, one) = ([None, size(1, 1), size(32, 512)], [None, size(1, 16)]);
    assert_eq!(
        (
            request_slots(&served, 32),
            request_slots(&one, 32),
            request_slots(&served, 8),
            request_slots(&[None], 32)
        ),
        (32, 1, 8, 0)
    );
    let knobs = Knobs {
        chunk: 16,
        page: 16,
        grain: 16,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 64,
        pages: 8,
        window: None,
    };
    assert_eq!(check_limits(&one, 1, knobs), Ok(()));
    assert!(check_limits(&one, 32, knobs).is_err());
}

/// **A batch adds as many steps to a request as some plan takes draft tokens, and one**: one where
/// no plan takes any, as today.
#[test]
fn the_plans_say_how_many_steps_a_batch_adds() {
    let of = |draft_tokens, prompts| {
        Some(PlanLimits {
            max_requests: 8,
            max_steps: 32,
            takes_silent_steps: true,
            max_proposed_tokens: draft_tokens,
            takes_prompts: prompts,
            takes_answers: true,
        })
    };
    assert_eq!(
        [
            width(&[]),
            width(&[None, of(0, true)]),
            width(&[None, of(0, true), of(3, false)])
        ],
        [1, 1, 4]
    );
}

/// **How a prompt goes in follows the model**: in pieces as long as the largest batch that end at a
/// page's end, or one token a batch that may end anywhere. With one token a class of one request
/// and one token is enough, which no pieces go into.
#[test]
fn a_prompt_goes_in_by_pieces_or_token_by_token() {
    let one = [
        None,
        Some(PlanLimits {
            max_requests: 1,
            max_steps: 1,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        }),
    ];
    let served = [
        None,
        Some(PlanLimits {
            max_requests: 32,
            max_steps: 512,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        }),
    ];
    assert_eq!(
        (
            piece(PromptForm::Pieces, &served, 16),
            piece(PromptForm::OneToken, &served, 16)
        ),
        ((512, 16), (1, 1))
    );
    let takes = |form, sizes: &[Option<PlanLimits>]| {
        let (chunk, grain) = piece(form, sizes, 16);
        let number = |n: u64| u32::try_from(n).unwrap_or(0);
        let (chunk, grain) = (number(chunk), number(grain));
        check_limits(
            sizes,
            1,
            Knobs {
                chunk,
                page: 16,
                grain,
                steps_per_batch: 1,
                pages_at_once: 8,
                token_from_host: true,
                token_from_gpu: false,
                depth: 1,
                places: 64,
                pages: 8,
                window: None,
            },
        )
    };
    assert_eq!(takes(PromptForm::OneToken, &one), Ok(()));
    assert!(takes(PromptForm::Pieces, &one).is_err());
}

/// Model `M`, but that its prompts go in one token a batch.
struct ByToken<M>(M);

impl<M: ModelSpec> ModelSpec for ByToken<M> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        self.0.reference(config)
    }
}

impl<M: TokenFamily> TokenFamily for ByToken<M> {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        Ok(TokenModel {
            prompt: PromptForm::OneToken,
            ..self.0.read(source)?
        })
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }
}

/// **How a prompt goes in is the model's word**, and the plan builder gets it: in pieces, for
/// Qwen3.6 too, or one token a batch.
#[test]
fn the_plan_builder_gets_the_models_prompt_form() -> Result<(), std::io::Error> {
    let root = dir("words")?;
    let none = root.join("none").display().to_string();
    for (target, json, form) in [
        (
            Application {
                model: &ByToken(Llama31),
                ..TOY
            },
            LLAMA,
            "OneToken",
        ),
        (TOY, LLAMA, "Pieces"),
        (TOY_QWEN, QWEN, "Pieces"),
    ] {
        std::fs::write(root.join("config.json"), json)?;
        std::fs::write(
            root.join(coral_server_command::PINS),
            coral_server_command::pins_text([("config.json", sha256(json))]),
        )?;
        let target = Application {
            name: "toy",
            plans: |_, m, _, _, _| Err(format!("{:?}", m.prompt)),
            ..target
        };
        let options = ["--kernels", "--objects", "--runtime"]
            .map(|o| [o, &none])
            .concat();
        let said = serve(&target, &root, &options)?;
        assert!(
            said.ends_with(&format!("coral serve toy: refused: {form}\n")),
            "{form}: {said}"
        );
    }
    std::fs::remove_dir_all(&root)
}

/// Two tables stand in one file, each at its own place: a model may turn its layers by different
/// angles.
#[test]
fn two_tables_lie_one_after_the_other() {
    let table = |name, bytes| MadeTable {
        name,
        dtype: "F32",
        shape: vec![2],
        bytes,
    };
    let file = tensors_file(&[table("near", vec![1; 8]), table("far", vec![2; 8])]);
    let (length, rest) = file.split_at(8);
    let length = u64::from_le_bytes(length.try_into().unwrap_or_default()) as usize;
    assert_eq!(
        (length % 8, &rest[length..]),
        (0, &[[1; 8], [2; 8]].concat()[..])
    );
    let near = r#""near":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}"#;
    let far = r#""far":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}"#;
    assert_eq!(
        String::from_utf8_lossy(&rest[..length]).trim_end(),
        format!("{{{near},{far}}}")
    );
}

/// Llama with a network beside it that reads one of its matrices in FP8.
struct Copying;

impl ModelSpec for Copying {
    fn name(&self) -> &'static str {
        Llama31.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        Llama31.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        Llama31.reference(config)
    }
}

impl TokenFamily for Copying {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        Llama31.read(source)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Llama31.tables(source)
    }

    fn coded_copies(&self, _: ConfigReader) -> Result<Vec<Fp8WeightCopy>, String> {
        let of = CheckpointTensor {
            name: "w".to_string(),
            shape: vec![2, 2],
        };
        Ok(vec![Fp8WeightCopy {
            file: "w-fp8.safetensors",
            source: of,
            codes: "own.w",
            scales: "own.w_scale_inv",
            block: [2, 1],
        }])
    }

    /// No format: the upper byte of each number, and the matrix's name.
    fn coded(&self, copy: &Fp8WeightCopy, bf16: &[u8]) -> Result<[MadeTable; 2], String> {
        let upper = bf16.chunks_exact(2).map(|b| b[1]).collect();
        let table = |name, bytes| MadeTable {
            name,
            dtype: "U8",
            shape: vec![4],
            bytes,
        };
        Ok([
            table(copy.codes, upper),
            table(copy.scales, copy.source.name.as_bytes().to_vec()),
        ])
    }
}

/// **`coral pin` writes a matrix of the checkpoint once more, as the application's format makes it,
/// in a file of its own beside the angles'**: so a directory that has the angles from before gets
/// it too. A model whose server tries draft tokens has the same files. A model that asks for none
/// gets none, and one whose matrix no file has is refused by the matrix's name.
#[test]
fn a_matrix_is_written_once_more_as_the_format_makes_it() -> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!("coral-serve-boot-copy-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), LLAMA)?;
    let copying = Application {
        model: &crate::WithDraftTokens(Copying, 3),
        ..TOY
    };
    let without = copying.tables(&root).err().unwrap_or_default();
    assert!(without.starts_with("w: no file of "), "{without}");

    let numbers = [1.0f32, 224.0, -2.0, 0.0].map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes());
    let table = MadeTable {
        name: "w",
        dtype: "BF16",
        shape: vec![2, 2],
        bytes: numbers.concat(),
    };
    std::fs::write(root.join("checkpoint.safetensors"), tensors_file(&[table]))?;
    let files = copying.tables(&root).expect("the files");
    assert_eq!(
        files.iter().map(|f| &f.name[..]).collect::<Vec<_>>(),
        ["rope.safetensors", "w-fp8.safetensors"]
    );
    let codes = MadeTable {
        name: "own.w",
        dtype: "U8",
        shape: vec![4],
        bytes: vec![0x3f, 0x43, 0xc0, 0],
    };
    let scales = MadeTable {
        name: "own.w_scale_inv",
        dtype: "U8",
        shape: vec![4],
        bytes: b"w".to_vec(),
    };
    assert_eq!(files[1].bytes, tensors_file(&[codes, scales]));

    // The angles are there from before: `coral pin` adds the other file, and pins it.
    std::fs::write(root.join("rope.safetensors"), "from before")?;
    let pins = coral_server_command::pin(files, &root, sha256).expect("pinned");
    let names: Vec<&str> = pins
        .lines()
        .filter_map(|l| l.split_once("  "))
        .map(|(_, name)| name)
        .collect();
    assert_eq!(
        names,
        [
            "checkpoint.safetensors",
            "config.json",
            "rope.safetensors",
            "w-fp8.safetensors"
        ]
    );
    assert_eq!(
        std::fs::read(root.join("rope.safetensors"))?,
        b"from before"
    );

    let plain = TOY.tables(&root).expect("the angles");
    assert_eq!(
        plain.iter().map(|f| &f.name[..]).collect::<Vec<_>>(),
        ["rope.safetensors"]
    );
    std::fs::remove_dir_all(&root)
}

/// **A start says that it takes the matrix in FP8**, and refuses a directory without the file by
/// the file's name and with what makes it.
#[test]
fn a_start_names_the_matrix_that_it_takes_in_fp8() {
    let (source, _) = TOY.model(LLAMA).expect("a model");
    let copies = Copying.coded_copies(source).expect("a copy");
    let line = |file: &'static str| copy_line("toy", &copies[0], move |asked| asked == file);
    let said =
        "toy: the network beside the model reads own.w, which is w in FP8, from w-fp8.safetensors";
    assert_eq!(line("w-fp8.safetensors").as_deref(), Ok(said));
    let why = line("rope.safetensors").expect_err("no such file");
    assert!(
        why.starts_with("w-fp8.safetensors is not in the pins: run `coral pin toy`"),
        "{why}"
    );
}

const QWEN: &[u8] = include_bytes!("qwen36_35b_a3b.config.json");
/// The toy with another model: Qwen3.6, on classes of one token a request.
const TOY_QWEN: Application = Application {
    name: "toy-qwen36",
    catalog: one_token_classes,
    model: &coral_model_qwen36::Qwen36,
    ..TOY
};

fn one_token_classes() -> KernelCatalogWire {
    let classes = [1, 8]
        .map(|n| BatchBucketWire {
            requests: n,
            tokens: n,
        })
        .into();
    KernelCatalogWire {
        entries: vec![],
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![BatchBucketListWire {
            devices: 1,
            buckets: classes,
        }],
    }
}

/// **A second model is one constant**: the same card with Qwen3.6 reads that model's `config.json`,
/// refuses Llama's by its kind, and comes to the planner with both stores of the model and the
/// pages that the start gives. The other way round, the Llama target refuses Qwen3.6's.
#[test]
fn another_model_on_the_same_card_gets_to_the_planner() {
    let options = Options::default();
    let sizing = TOY_QWEN
        .sizing(QWEN, &options, None)
        .expect("Qwen3.6's configuration");
    let model = &sizing.model;
    assert_eq!(
        (
            model.stores.len(),
            model.regions.len(),
            model.max_context_tokens
        ),
        (2, 10 + 60, 262_144)
    );
    assert_eq!(model.prompt, PromptForm::Pieces);
    let at = sizing.placement(8, false).expect("8 pages");
    let copies = CopyPages {
        offload: vec![1, 8],
        restore: vec![1],
    };
    let why = (TOY_QWEN.plans)(sizing.source.clone(), model, &sizing.catalog, &at, &copies).err();
    assert_eq!(
        why.as_deref(),
        Some("planner: 2 stores, 0 kernels, pages [8] on [1], copies [1, 8] and [1]")
    );
    let kind = |target: &Application, json: &[u8]| target.model(json).err().unwrap_or_default();
    assert!(kind(&TOY, QWEN).contains("a model of the kind `qwen3_5_moe`"));
    assert!(kind(&TOY_QWEN, LLAMA).contains("a model of the kind `llama`"));
}

/// A mesh of eight chips that is one device, with Qwen3.6 cut into eight parts: the kernels' step
/// sizes for one rank and for eight are two lists.
const MESH: Application = Application {
    name: "toy-mesh",
    card: Card {
        most_ranks: 8,
        ..TOYS.card
    },
    catalog: sizes_by_ranks,
    config: BootConfig {
        world: WorldConfig {
            window_kept_pages: Some(16),
            ..ranks_on(1, 8)
        },
        ..TOY.config
    },
    ..TOY_QWEN
};

const fn ranks_on(devices: usize, ranks: usize) -> WorldConfig {
    WorldConfig {
        ranks,
        ..on(devices, 100, 1)
    }
}

/// One request a step for one rank, and four of 64 positions each for eight.
fn sizes_by_ranks() -> KernelCatalogWire {
    let list = |devices, requests, tokens| BatchBucketListWire {
        devices,
        buckets: vec![BatchBucketWire { requests, tokens }],
    };
    KernelCatalogWire {
        batch_buckets: vec![list(1, 1, 1), list(8, 4, 256)],
        ..one_token_classes()
    }
}

/// **Each rank has a device, and neighbours are together**: one rank on each GPU, or eight on a
/// mesh that is one device.
#[test]
fn ranks_lie_on_their_devices_in_blocks() {
    let of = |devices, ranks| ranks_on(devices, ranks).device_of_each_rank(1);
    assert_eq!((of(1, 1), of(2, 2)), (vec![1], vec![1, 2]));
    assert_eq!(of(1, 8), [1; 8]);
    assert_eq!(of(2, 8), [1, 1, 1, 1, 2, 2, 2, 2]);
}

/// **The placement of eight ranks on one device**: it names the device for each rank and has the
/// pages of one device, and a store behind a window has the pages for the step sizes of eight
/// ranks, not of one.
#[test]
fn eight_ranks_on_one_device_are_placed_by_ranks_and_sized_by_the_device() {
    let options = Options::default();
    let placed = |target: &Application| {
        let mut sizing = target.sizing(QWEN, &options, None).expect("Qwen3.6");
        assert_eq!(sizing.said_pages, Some(100), "the pages of one device");
        sizing.model = two_stores();
        sizing.placement(100, false).expect("100 pages")
    };
    let mesh = placed(&MESH);
    assert_eq!(mesh.devices, [1; 8]);
    // The same step sizes, given for one rank.
    let of_eight = Application {
        catalog: || KernelCatalogWire {
            batch_buckets: vec![BatchBucketListWire {
                devices: 1,
                ..sizes_by_ranks().batch_buckets.remove(1)
            }],
            ..one_token_classes()
        },
        config: BootConfig {
            world: WorldConfig {
                ranks: 1,
                ..MESH.config.world
            },
            ..MESH.config
        },
        ..MESH
    };
    let of_one = Application {
        catalog: sizes_by_ranks,
        ..of_eight
    };
    let (eight, one) = (placed(&of_eight), placed(&of_one));
    assert_eq!((&eight.devices, &one.devices), (&vec![1], &vec![1]));
    assert_eq!(mesh.pages, eight.pages);
    assert_ne!(mesh.pages, one.pages, "the step sizes tell no fault");
}

/// **What a card does not take is refused by the target's own check**: no rank, a number of them
/// that the devices do not share evenly, and more on a device than it has chips. A GPU takes one.
#[test]
fn ranks_that_a_device_does_not_take_are_refused_by_the_target() -> Result<(), std::io::Error> {
    let right = |card: &Card, devices, ranks| {
        BootConfig {
            world: ranks_on(devices, ranks),
            ..TOY.config
        }
        .right_for(card)
    };
    let mesh = |devices, ranks| right(&MESH.card, devices, ranks);
    assert_eq!(
        [(1, 1), (1, 8), (2, 16), (2, 2)].map(|(d, r)| mesh(d, r)),
        [true; 4]
    );
    assert_eq!(
        [(1, 0), (2, 3), (1, 16), (2, 1), (2, 18)].map(|(d, r)| mesh(d, r)),
        [false; 5]
    );
    assert_eq!(
        [(1, 1), (2, 2), (1, 2), (1, 8)].map(|(d, r)| right(&TOYS.card, d, r)),
        [true, true, false, false]
    );
    let empty = dir("ranks")?;
    let sixteen = Application {
        config: BootConfig {
            world: ranks_on(1, 16),
            ..MESH.config
        },
        ..MESH
    };
    let serve = |target, gpus| {
        let at = empty.display().to_string();
        let words = [
            "serve",
            "toy-mesh",
            &at,
            "127.0.0.1:0",
            FLAG,
            "--gpus",
            gpus,
        ];
        let mut out = vec![];
        let code = coral_server_command::run(&words.map(str::to_string), &[target], &mut out)?;
        assert_eq!(code, coral_server_command::REFUSED);
        Ok::<_, std::io::Error>(String::from_utf8_lossy(&out).into_owned())
    };
    let said = serve(&sixteen, "0")?;
    assert!(
        said.contains("the target toy-mesh is set up wrong: "),
        "{said}"
    );
    assert!(
        said.contains(", as many ranks on each device and at most 8, and has"),
        "{said}"
    );
    // Eight ranks are one device for `--gpus`: the right mesh gets past the check, to the pins.
    assert!(serve(&MESH, "0")?.contains(coral_server_command::PINS));
    let two = serve(&MESH, "0,1")?;
    assert!(
        two.ends_with("--gpus 0,1: the Toy target serves on one GPU\n"),
        "{two}"
    );
    Ok(())
}

/// Qwen3.6's model with a second store of pages, one behind a window of 1,024 steps, and no store
/// of states.
fn two_stores() -> TokenModel {
    let mut model = TOY_QWEN.model(QWEN).expect("Qwen3.6's configuration").1;
    model.stores.retain(|s| s.cells.is_none());
    model.stores.push(StoreWire {
        cells: None,
        steps_read: Some(1024),
        in_place: false,
    });
    model
}

/// Asserts that the start refuses the places `said` for `model` by the option's name, with the
/// words `why`.
fn no_places(model: &TokenModel, said: &str, why: &str) {
    let got = host_cache_places(
        model,
        (Some(said), None, None),
        (&[], None, 64),
        (None, 4),
        16,
    )
    .err()
    .unwrap_or_default();
    assert!(
        got.starts_with(&format!("--host-cache-pages {said}: ")) && got.contains(why),
        "{said}: {got}"
    );
}

/// **The host cache places are off without the option**, and refused by name for a word that is no
/// number and a model without pages.
#[test]
fn the_host_cache_is_off_unless_asked() {
    let mut model = TOY_QWEN.model(QWEN).expect("Qwen3.6's configuration").1;
    let far = |said, copies| {
        host_cache_places(
            &model,
            (said, copies, None),
            (&[], None, 64),
            (Some(5), 4),
            16,
        )
    };
    let off = || Ok(HostCacheSizesWire::default());
    assert_eq!((far(None, None), far(Some("0"), None)), (off(), off()));
    assert_eq!(
        far(Some("9"), None),
        Ok(HostCacheSizesWire {
            pages: vec![9],
            recurrent_states: 5,
            max_copies_in_flight: 64
        })
    );
    for wrong in ["many", "0"] {
        let why = far(Some("9"), Some(wrong)).err().unwrap_or_default();
        assert!(
            why.starts_with(&format!("--max-copy-pages {wrong}:")),
            "{why}"
        );
    }
    no_places(&model, "few", "a whole number");
    no_places(&model, "9,", "a whole number");
    no_places(
        &model,
        "9,8",
        "2 numbers, and the model's stores of pages are 1",
    );
    // As many places for states as are asked for, with a place for the last state of each request
    // that runs.
    let places = |recurrent_states| HostCacheSizesWire {
        pages: vec![9],
        recurrent_states,
        max_copies_in_flight: 64,
    };
    let recurrent_states = |pages, said, has| {
        host_cache_places(
            &model,
            (pages, None, Some(said)),
            (&[], None, 64),
            (has, 4),
            16,
        )
    };
    assert_eq!(
        (
            recurrent_states(Some("9"), "160", Some(5)),
            recurrent_states(Some("9"), "4", Some(5))
        ),
        (Ok(places(160)), Ok(places(4)))
    );
    for (pages, said, has, why) in [
        (None, "160", Some(5), "without --host-cache-pages"),
        (Some("0"), "160", Some(5), "without --host-cache-pages"),
        (Some("0,0"), "160", Some(5), "without --host-cache-pages"),
        (Some("9"), "160", None, "keeps no recurrent state"),
        (Some("9"), "3", Some(5), "4 requests run at once"),
        (Some("9"), "few", Some(5), "a whole number"),
    ] {
        let w = recurrent_states(pages, said, has).expect_err("no such start");
        assert!(
            w.starts_with(&format!("--host-cache-states {said}: ")) && w.contains(why),
            "{w}"
        );
    }
    model.stores.retain(|s| s.cells.is_some());
    no_places(&model, "9", "the model keeps no pages");
}

/// **Without a number the host's memory has a place for a state for each so many tokens of its
/// pages as the target says**, here 4,608, and no fewer than the card has; a model without states
/// has none, and a number that is said stands.
#[test]
fn the_places_for_states_grow_with_the_host_cache_pages() {
    let model = TOY_QWEN.model(QWEN).expect("Qwen3.6's configuration").1;
    let by = |tokens, pages, said, has| {
        host_cache_places(
            &model,
            (Some(pages), None, said),
            (&[], tokens, 64),
            (has, 4),
            64,
        )
        .map(|x| x.recurrent_states)
    };
    let states = |pages, said, has| by(Some(4_608), pages, said, has);
    // Of 64 tokens a page: 72 pages a state.
    let got = ["1024", "17352", "17424", "72000"].map(|pages| states(pages, None, Some(241)));
    assert_eq!(got, [Ok(241), Ok(241), Ok(242), Ok(1_000)]);
    assert_eq!(
        (
            states("72000", Some("160"), Some(241)),
            states("72000", None, None)
        ),
        (Ok(160), Ok(0))
    );
    // A target that says no number of tokens has as many as the card.
    assert_eq!(
        [None, Some(0)].map(|n| by(n, "72000", None, Some(241))),
        [Ok(241), Ok(241)]
    );
}

/// **A model with two stores of pages has a number for each, on several GPUs too**, and one number
/// is that of both. The host cache holds a chat with its pages of both, so refused are a store
/// without a place beside one that has some, and fewer places behind the window than one window has
/// pages, 64 of 16 positions; so is another count of numbers.
#[test]
fn each_store_has_its_own_places() {
    let model = two_stores();
    let far = |said| {
        host_cache_places(
            &model,
            (Some(said), None, None),
            (&[], None, 64),
            (None, 4),
            16,
        )
        .map(|f| f.pages)
    };
    assert_eq!(far("38000,2048"), Ok(vec![38_000, 2_048]));
    assert_eq!(far("1,64"), Ok(vec![1, 64]), "one window has room");
    assert_eq!(far("64"), Ok(vec![64, 64]));
    assert_eq!((far("0"), far("0,0")), (Ok(vec![]), Ok(vec![])));
    no_places(&model, "0,64", "store 0 has no place");
    no_places(&model, "9,0", "store 1 has no place");
    no_places(
        &model,
        "9,63",
        "63 places for store 1, where one request's window has 64 pages",
    );
    no_places(&model, "63", "63 places for store 1");
    no_places(
        &model,
        "9,64,7",
        "3 numbers, and the model's stores of pages are 2",
    );
}

/// **A target's own places hold without the option, and the option goes before them**: with other
/// numbers, or with 0 for none. They are judged as the option's are, and a target whose least
/// number is 0, more than its most or missing is none.
#[test]
fn a_target_has_places_of_its_own() {
    let model = two_stores();
    let far = |said, own: &[u32]| {
        host_cache_places(&model, (said, None, None), (own, None, 64), (None, 4), 16)
            .map(|f| f.pages)
    };
    let own = &[38_000, 2_048];
    assert_eq!(far(None, own), Ok(vec![38_000, 2_048]));
    assert_eq!(
        (far(Some("70"), own), far(Some("0"), own)),
        (Ok(vec![70, 70]), Ok(vec![]))
    );
    let why = far(None, &[38_000, 63]).err().unwrap_or_default();
    assert!(
        why.starts_with(
            "--host-cache-pages 38000,63, the target's own number: 63 places for store 1"
        ),
        "{why}"
    );
    let own_of = |least| WorldConfig {
        host_cache_pages: OwnHostCache {
            most: &[38_000, 2_048],
            least,
            window_kept_pages: None,
        },
        ..on(1, 100, 1)
    };
    let right = |least| {
        BootConfig {
            world: own_of(least),
            ..TOY.config
        }
        .right_for(&TOY.card)
    };
    let least: [&[u32]; 4] = [&[38_000, 64], &[100, 0], &[100, 2_049], &[100]];
    assert_eq!(least.map(right), [true, false, false, false]);
}

/// **A target may keep fewer of the window's pages on the GPUs where a start has a host cache**,
/// and one that says no such number keeps the same.
#[test]
fn a_target_keeps_its_own_number_of_window_pages_beside_a_host_cache() {
    let of = |alone, beside| {
        let host_cache_pages = OwnHostCache {
            window_kept_pages: beside,
            ..OwnHostCache::NONE
        };
        let world = WorldConfig {
            window_kept_pages: alone,
            host_cache_pages,
            ..on(1, 100, 1)
        };
        (
            world.window_kept_pages(false),
            world.window_kept_pages(true),
        )
    };
    assert_eq!(of(Some(1_536), Some(512)), (Some(1_536), Some(512)));
    assert_eq!(
        (of(Some(9), None), of(None, None)),
        ((Some(9), Some(9)), (None, None))
    );
}

/// **A target's own places are as many as fit**: its most, else fewer of each store in equal steps,
/// no fewer than its least, else none. An eighth of the free memory is left. What does not fit is
/// asked before what is less, so none of more places than the ones found was taken for good.
#[test]
fn a_target_takes_as_many_places_of_its_own_as_fit() {
    let own = OwnHostCache {
        most: &[6_400, 1_280],
        least: &[0, 640],
        window_kept_pages: None,
    };
    let below = |most: u64| {
        own_places_that_fit(own, |of| {
            Ok(of.iter().map(|n| u64::from(*n)).sum::<u64>() <= most)
        })
    };
    assert_eq!(below(7_680), Ok(Some(vec![6_400, 1_280])));
    assert_eq!(
        below(7_679),
        Ok(Some(vec![6_300, 1_270])),
        "one step of the 64 fewer"
    );
    assert_eq!((below(640), below(639)), (Ok(Some(vec![0, 640])), Ok(None)));
    assert_eq!(
        own_places_that_fit(OwnHostCache::NONE, |_| Ok(true)),
        Ok(None)
    );
    assert_eq!(
        own_places_that_fit(own, |_| Err("no".to_string())),
        Err("no".to_string())
    );
    assert_eq!((for_own_places(800), for_own_places(0)), (700, 0));
    let said = fewer_own_places(own, Some(&[6_300, 1_270]));
    assert!(
        said.contains("room for 6300,1270 pages")
            && said.contains("for 6400,1280: --host-cache-pages"),
        "{said}"
    );
    let said = fewer_own_places(own, None);
    assert!(
        said.starts_with(
            "no request is offloaded to the host cache: it has no room for 0,640 pages"
        ),
        "{said}"
    );
}

/// **Each store gets its own number**, though the plans may name the stores in another order than
/// the model does: a network whose first layer has a window names that store first. The start says
/// them so too.
#[test]
fn a_number_of_host_cache_pages_goes_to_its_own_store() {
    let model = two_stores();
    let far = host_cache_places(
        &model,
        (Some("38000,2048"), None, Some("3")),
        (&[], None, 64),
        (Some(3), 2),
        16,
    )
    .expect("two numbers");
    let of = |store, back| PagedStore {
        store,
        table: String::new(),
        table_bytes: 0,
        units: 1,
        reserved_pages: 0,
        parts: 1,
        cells: 16,
        unit_bytes: 1,
        back,
        pass_rows: false,
    };
    let stores = [of(1, Some(1024)), of(0, None)];
    let by_plans = host_cache_sizes_by_plans(&far, &model, &stores).expect("both are the model's");
    assert_eq!(
        by_plans,
        HostCacheSizesWire {
            pages: vec![2_048, 38_000],
            ..far.clone()
        }
    );
    let line =
        "host cache for offloaded requests: 2048 pages of store 1, 38000 pages of store 0, 3 states";
    assert_eq!(host_cache_line(&stores, &by_plans), line);
    let one = HostCacheSizesWire {
        pages: vec![9],
        ..far.clone()
    };
    assert_eq!(
        host_cache_line(&stores[1..], &one),
        "host cache for offloaded requests: 9 pages, 3 states"
    );
    assert!(host_cache_sizes_by_plans(&far, &model, &[of(2, None)])
        .is_err_and(|w| w.contains("a store of pages, 2")));
    assert_eq!(
        host_cache_sizes_by_plans(&HostCacheSizesWire::default(), &model, &stores),
        Ok(HostCacheSizesWire::default())
    );
}

/// **A start with fewer places in the host's memory than pages on the GPU says so, with both
/// numbers**, of the stores that keep every page: a window's pages are few, and only a chat's last
/// ones go. With as many it says nothing, nor without any.
#[test]
fn fewer_places_than_gpu_pages_are_said() {
    let of = |store, units, back| PagedStore {
        store,
        table: String::new(),
        table_bytes: 0,
        units,
        reserved_pages: 1,
        parts: 1,
        cells: 16,
        unit_bytes: 1,
        back,
        pass_rows: false,
    };
    let stores = [of(1, 2_753, Some(1024)), of(0, 37_239, None)];
    let line = |pages: [u64; 2]| {
        fewer_places_line(
            &stores,
            &HostCacheSizesWire {
                pages: pages.to_vec(),
                ..HostCacheSizesWire::default()
            },
        )
    };
    assert_eq!(
        [[9, 37_238], [9, 60_000], [0, 0]].map(line),
        [None, None, None]
    );
    let said = line([3_000, 36_000]).unwrap_or_default();
    assert!(
        said.contains(": 36000 places for the 37238 GPU pages of store 0; ")
            && said.contains("--host-cache-pages"),
        "{said}"
    );
}

/// **Places of the host cache that no conversation could use are refused by the option's name**:
/// without a prefix cache nothing is kept that could go there. Beside it the same start with a
/// cache, and one that asks for none.
#[test]
fn places_for_nobody_are_refused() {
    assert_eq!(
        (
            check_host_cache_usable(&[9], true),
            check_host_cache_usable(&[], false),
            check_host_cache_usable(&[], true)
        ),
        (Ok(()), Ok(()), Ok(()))
    );
    let why = check_host_cache_usable(&[9, 64], false)
        .err()
        .unwrap_or_default();
    assert!(
        why.starts_with("--host-cache-pages 9,64: ") && why.contains("--prefix-cache off"),
        "{why}"
    );
}

/// **A store that keeps every step has the pages that the card has room for, and one that keeps a
/// window those that the batcher needs for each request slot**, with the spare ones beside them. A
/// store of states has no pages.
#[test]
fn a_store_with_a_window_has_the_pages_that_the_request_slots_need() {
    let classes = [(1, 1), (32, 32), (32, 512)].map(|(rows, steps)| BatchBucketWire {
        requests: rows,
        tokens: steps,
    });
    let load = |kept| windowed_store_load(&classes, 32, 131_072, 1, kept);
    assert_eq!(
        load(7),
        WindowPoolSizing {
            request_slots: 32,
            places: 131_072,
            ahead: 1,
            batches: 1,
            steps: 512,
            kept: 7
        }
    );
    // A server with five draft tokens a step has no class of one step a request, and a request slot
    // may cost a page more.
    let six = [(1, 6), (8, 48), (32, 192), (32, 512)].map(|(rows, steps)| BatchBucketWire {
        requests: rows,
        tokens: steps,
    });
    assert_eq!(
        windowed_store_load(&six, 32, 2_048, 1, 0),
        WindowPoolSizing {
            request_slots: 32,
            places: 2_048,
            ahead: 6,
            batches: 1,
            steps: 512,
            kept: 0
        }
    );
    assert_eq!(
        windowed_store_load(&six, 32, 2_048, 2, 0).ahead,
        12,
        "for each batch on its way"
    );
    // With two in flight the pages of three batches are set apart in the place of one's.
    let two = windowed_store_load(&classes, 32, 131_072, 2, 0);
    assert_eq!((two.ahead, two.batches), (2, 2));
    let mut model = TOY_QWEN.model(QWEN).expect("Qwen3.6's configuration").1;
    assert_eq!(store_pages(&model, 8, 16, load(0)), Ok(vec![8]));
    model.stores.push(StoreWire {
        cells: None,
        steps_read: Some(1024),
        in_place: false,
    });
    assert_eq!(
        store_pages(&model, 8, 16, load(0)),
        Ok(vec![8, 32 * 66 + 32])
    );
    assert_eq!(
        store_pages(&model, 8, 16, load(100)),
        Ok(vec![8, 32 * 66 + 32 + 100])
    );
    // For a target's world, by the batches on their way that the start was given and not by the
    // world's own number: 1,027 positions can lie on a page more than 1,025.
    let by = |depth| {
        on(1, 8, 1).pages_by_store(
            &TokenModel {
                max_context_tokens: 131_072,
                ..model.clone()
            },
            &classes,
            32,
            9_000,
            (depth, Some(100)),
        )
    };
    assert_eq!(
        [1, 3].map(by),
        // With three on their way the pages of a fourth are set apart too, which is made meanwhile.
        [(66, 1), (67, 4)].map(|(n, batches)| Ok(vec![9_000, 32 * n + 32 * batches + 100]))
    );
    assert_eq!(window_kept_pages(None, None, &model), Ok(None));
    assert_eq!(
        window_kept_pages(None, Some(9), &model),
        Ok(Some(9)),
        "the target's own number"
    );
    assert_eq!(
        window_kept_pages(Some("3"), Some(9), &model),
        Ok(Some(3)),
        "the option goes before it"
    );
    assert_eq!(window_kept_pages(Some("0"), None, &model), Ok(Some(0)));
    assert!(window_kept_pages(Some("few"), None, &model).is_err());
    let silent = [
        (false, None, None),
        (false, None, Some(64)),
        (true, None, None),
        (true, Some("on"), None),
    ];
    for (cache, said, kept) in silent {
        let why = shares_windowed_prefixes(&model, cache, said, kept)
            .err()
            .unwrap_or_default();
        assert!(
            why.contains("its prefix cache is not on with that"),
            "{cache} {said:?} {kept:?}: {why}"
        );
    }
    assert_eq!(
        shares_windowed_prefixes(&model, true, None, Some(0)),
        Ok(true)
    );
    assert_eq!(
        shares_windowed_prefixes(&model, false, Some("off"), None),
        Ok(false)
    );
    let both = shares_windowed_prefixes(&model, false, Some("off"), Some(64))
        .err()
        .unwrap_or_default();
    assert!(both.contains("64 beside --prefix-cache off"), "{both}");
    model.stores.pop();
    assert_eq!(
        window_kept_pages(None, Some(9), &model),
        Ok(None),
        "no store lets a page go"
    );
    assert!(
        window_kept_pages(Some("64"), None, &model).is_err_and(|w| w.contains("keeps every step"))
    );
    assert_eq!(window_kept_pages(Some("0"), None, &model), Ok(Some(0)));
    assert_eq!(
        shares_windowed_prefixes(&model, true, None, None),
        Ok(false),
        "every store keeps all steps"
    );
}

/// **The longest request is what the smallest store that keeps every page has room for, and never
/// more than the model's context**, which is all that bounds a model that keeps no pages. Refused:
/// a store of pages of the model that no block table finds, whether another one is found or none.
/// The session would not be told of it, and would take requests longer than its room.
#[test]
fn a_request_is_as_long_as_its_pages_and_the_context_allow_and_pages_that_no_table_finds_are_refused(
) {
    let told = |units, width, back| StoreConfigWire {
        units,
        reserved_pages: 0,
        parts: 1,
        cells_per_unit: 16,
        table: Some(TableConfigWire {
            requests: 4,
            max_units_per_request: width,
            update_plans: vec![],
        }),
        steps_read: back,
        pass_rows: false,
    };
    let mut model = TOY_QWEN.model(QWEN).expect("Qwen3.6's configuration").1;
    let recurrent_states = |s: &StoreWire| s.cells.is_some();
    assert_eq!(
        (
            model.stores.iter().filter(|s| !recurrent_states(s)).count(),
            model.max_context_tokens
        ),
        (1, 262_144)
    );
    assert_eq!(
        longest(&model, &[told(40, 9, None)]),
        Ok(9 * 16),
        "the table's list is the shorter one"
    );
    assert_eq!(
        longest(&model, &[told(8, 9, None)]),
        Ok(8 * 16),
        "the pool is"
    );
    // A model that serves shorter texts than its pages have room for: its tables of angles end
    // there.
    let short = |context| {
        longest(
            &TokenModel {
                max_context_tokens: context,
                ..model.clone()
            },
            &[told(40, 9, None)],
        )
    };
    assert_eq!(
        [143, 144, 145].map(short),
        [Ok(143), Ok(144), Ok(144)],
        "the context is, by one token"
    );
    let aside = StoreConfigWire {
        reserved_pages: 1,
        parts: 1,
        ..told(8, 9, None)
    };
    assert_eq!(
        longest(&model, &[aside]),
        Ok(7 * 16),
        "a page that is set aside is no request's"
    );
    let why = |model: &TokenModel, stores: &[StoreConfigWire]| {
        longest(model, stores).err().unwrap_or_default()
    };
    assert!(
        why(&model, &[]).ends_with("they are 1, and the plans find 0"),
        "{}",
        why(&model, &[])
    );
    model.stores.push(StoreWire {
        cells: None,
        steps_read: None,
        in_place: false,
    });
    assert_eq!(
        longest(&model, &[told(40, 9, None), told(8, 7, None)]),
        Ok(7 * 16),
        "the smaller store"
    );
    assert_eq!(
        longest(&model, &[told(2, 9, Some(32)), told(8, 7, None)]),
        Ok(7 * 16),
        "a window bounds no length"
    );
    assert!(why(&model, &[told(40, 9, None)]).ends_with("they are 2, and the plans find 1"));
    for back in [None, Some(32)] {
        let bare = StoreConfigWire {
            table: None,
            ..told(8, 7, back)
        };
        assert!(
            why(&model, &[told(40, 9, None), bare]).contains("has no block table"),
            "{back:?}"
        );
    }
    model.stores.retain(recurrent_states);
    assert_eq!(longest(&model, &[]), Ok(262_144));
}

/// **For a model that keeps no pages the start names no number of them**, and refuses one that it
/// is given. With pages the number is the one that is said, up to the most.
#[test]
fn no_number_of_pages_is_said_of_a_model_that_keeps_none() {
    let mut model = TOY_QWEN.model(QWEN).expect("Qwen3.6's configuration").1;
    assert_eq!(
        (
            pool_pages(&model, None, Some(8)),
            pool_pages(&model, Some("5"), Some(8))
        ),
        (Ok(Some(8)), Ok(Some(5)))
    );
    assert_eq!(
        pool_pages(&model, Some("9"), Some(8)),
        Err("--pages 9: 1 to 8".to_string())
    );
    // A target that names no number: the start counts them, or takes any that is said.
    assert_eq!(
        (
            pool_pages(&model, None, None),
            pool_pages(&model, Some("9"), None)
        ),
        (Ok(None), Ok(Some(9)))
    );
    assert_eq!(
        pool_pages(&model, Some("0"), None),
        Err("--pages 0: 1 to 2147483647".to_string())
    );
    assert_eq!(pages_line(&model, 5, 16), "5 pages of 16 rows");
    model.stores.retain(|s| s.cells.is_some());
    assert_eq!(
        pool_pages(&model, Some("5"), Some(8)),
        Err("--pages 5: the model keeps no pages".to_string())
    );
    assert_eq!(
        store_pages(
            &model,
            pool_pages(&model, None, Some(8))
                .expect("a number")
                .expect("the target's own"),
            16,
            windowed_store_load(&[], 32, 131_072, 1, 0)
        ),
        Ok(vec![])
    );
    assert_eq!(pages_line(&model, 8, 16), "a model that keeps no pages");
}

/// **The scheduler's count of pages keeps nobody out of a session without a store of pages**: every
/// request slot has those of the longest request. With a store the count is the pool's.
#[test]
fn without_a_store_each_request_slot_has_the_pages_of_the_longest_request() {
    let session = |stores, longest| SessionConfig {
        name: vec![],
        stores,
        max_request_tokens: longest,
        store_by_cache: vec![],
        max_live_requests: 1,
        max_unread_outputs: 1,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 0,
        max_remembered_aux_inputs: 16,
        salt: 0,
        request_slots: 0,
        host_cache_sizes: Default::default(),
    };
    assert_eq!(pages_for_scheduler(&session(vec![], 100), 5, 4, 16), 4 * 7);
    let longest = u64::from(u32::MAX);
    assert_eq!(
        pages_for_scheduler(&session(vec![], longest), 5, 15, 16),
        15 << 28,
        "fifteen of the longest that a session takes"
    );
    assert_eq!(
        pages_for_scheduler(&session(vec![], longest), 5, 16, 16),
        longest,
        "the most that the scheduler counts"
    );
    let store = StoreConfigWire {
        units: 5,
        reserved_pages: 0,
        parts: 1,
        cells_per_unit: 16,
        table: None,
        steps_read: None,
        pass_rows: false,
    };
    assert_eq!(
        pages_for_scheduler(&session(vec![store.clone()], 80), 5, 4, 16),
        5
    );
    // Counted with the page that nobody gets, a request of all the others would wait for ever.
    let aside = |units| StoreConfigWire {
        units,
        reserved_pages: 1,
        parts: 1,
        ..store.clone()
    };
    assert_eq!(
        pages_for_scheduler(&session(vec![aside(5)], 64), 5, 4, 16),
        4
    );
    // The larger store's page is not one of the smaller store's: counted off there, it would keep
    // out a request of 160 positions, which both have room for.
    let small = StoreConfigWire {
        units: 10,
        ..store.clone()
    };
    assert_eq!(
        pages_for_scheduler(&session(vec![small.clone(), aside(20)], 160), 10, 4, 16),
        10
    );
    assert_eq!(
        pages_for_scheduler(&session(vec![small, aside(10)], 144), 10, 4, 16),
        9,
        "the smallest once its page is off"
    );
    // A window bounds no request's pages.
    let window = StoreConfigWire {
        steps_read: Some(16),
        ..aside(3)
    };
    assert_eq!(
        pages_for_scheduler(&session(vec![window.clone(), store.clone()], 80), 5, 4, 16),
        5
    );
    assert_eq!(pages_for_scheduler(&session(vec![window], 80), 5, 4, 16), 5);
}

/// The start says where the memory of several stores goes, and says nothing more than before for
/// one.
#[test]
fn several_stores_are_a_line_each() {
    let of = |store, units, back| PagedStore {
        store,
        table: format!("table.{store}"),
        table_bytes: 4,
        units,
        reserved_pages: 0,
        parts: 1,
        cells: 16,
        unit_bytes: 1 << 20,
        back,
        pass_rows: false,
    };
    let (whole, window) = (of(0, 21_056, None), of(1, 2_144, Some(1024)));
    assert_eq!(store_lines(std::slice::from_ref(&whole)), [""; 0]);
    let lines = [
        "store 1 keeps the last 1024 steps of a request: 2144 pages of 16 rows, 2248146944 bytes a GPU",
        "store 0 keeps every step of a request: 21056 pages of 16 rows, 22078816256 bytes a GPU",
    ];
    assert_eq!(store_lines(&[window, whole]), lines);
}

/// **The session is told each store with its own table, the plans that write that table, and its
/// window.** Refused: a table that no plan writes, and one without a whole list a request slot.
/// Which plans write a table is read off the plans (`uses/tests.rs`).
#[test]
fn each_store_is_told_with_its_own_table_and_window() {
    let store = |table: &str, table_bytes, units, back| PagedStore {
        store: 0,
        table: table.to_string(),
        table_bytes,
        units,
        reserved_pages: 0,
        parts: 1,
        cells: 16,
        unit_bytes: 1 << 20,
        back,
        pass_rows: false,
    };
    let told = |units, width, updates, back| {
        Ok(StoreConfigWire {
            units,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: 16,
            table: Some(TableConfigWire {
                requests: 4,
                max_units_per_request: width,
                update_plans: updates,
            }),
            steps_read: back,
            pass_rows: false,
        })
    };
    assert_eq!(
        store_config(vec![0, 5], &store("window", 4 * 4 * 9, 40, Some(128)), 4),
        told(40, 9, vec![0, 5], Some(128))
    );
    assert_eq!(
        store_config(vec![2, 4], &store("whole", 4 * 4 * 64, 900, None), 4),
        told(900, 64, vec![2, 4], None)
    );
    let why = |updates, s: &PagedStore| store_config(updates, s, 4).err().unwrap_or_default();
    assert_eq!(
        why(vec![], &store("other", 16, 1, None)),
        "the builder made no plan that writes the block table \"other\""
    );
    let uneven = "the block table \"whole\" has 24 bytes, not a whole list for each of 4 requests";
    assert_eq!(
        (
            why(vec![2], &store("whole", 24, 1, None)),
            why(vec![2], &store("whole", 0, 1, None)).is_empty()
        ),
        (uneven.to_string(), false)
    );
}

/// Requests share equal beginnings unless they are told not to, also where the model keeps a state
/// that lies in no page. The options are read from the command line, so a start says it: each gets
/// past the option, to the files, and another word is refused.
#[test]
fn every_model_shares_prefixes_unless_it_is_told_not_to() -> Result<(), std::io::Error> {
    let root = dir("prefix")?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("w.safetensors", [0; 32])]),
    )?;
    let said = |target: &Application, how| {
        let at = root.display().to_string();
        let words = [
            "serve",
            target.name,
            &at,
            "127.0.0.1:0",
            FLAG,
            "--name",
            "a-model",
            "--prefix-cache",
            how,
        ];
        let (args, mut out) = (words.map(str::to_string).to_vec(), vec![]);
        assert_eq!(
            coral_server_command::run(&args, &[target], &mut out)?,
            coral_server_command::REFUSED
        );
        Ok::<_, std::io::Error>(String::from_utf8_lossy(&out).into_owned())
    };
    assert!(said(&TOY_QWEN, "yes")?.ends_with("refused: --prefix-cache yes: on or off\n"));
    for (target, how) in [
        (&TOY_QWEN, "on"),
        (&TOY_QWEN, "off"),
        (&TOY, "on"),
        (&TOY, "off"),
    ] {
        let said = said(target, how)?;
        assert!(
            said.ends_with("refused: --kernels <path> is needed\n"),
            "{how}: {said}"
        );
    }
    std::fs::remove_dir_all(&root)
}

/// A server of a model that keeps states and no pages has no prefix cache, and a start that asks
/// for one is refused.
#[test]
fn no_prefix_is_shared_without_pages() {
    for (shared, said) in [
        (true, None),
        (true, Some("on")),
        (false, None),
        (false, Some("off")),
    ] {
        assert_eq!(over_pages(shared, said, true), Ok(shared), "{said:?}");
        let without = over_pages(shared, said, false);
        assert_eq!(without.is_err(), said == Some("on"), "{without:?}");
        assert!(without.is_err() || without == Ok(false), "{without:?}");
    }
}

/// A request is as long as the model's context where one step checks no more than two of its
/// tokens. Each further draft token costs one: the session keeps a place for it after the last
/// step.
#[test]
fn the_longest_request_leaves_the_places_of_the_last_draft_tokens() {
    assert_eq!(
        [1, 2, 3, 4].map(|width| longest_request(262_144, width)),
        [262_144, 262_144, 262_143, 262_142]
    );
    // With five draft tokens: a prompt of 2,046 tokens with one asked was refused, for it needs
    // 2,051 places of 2,048.
    assert_eq!(longest_request(2_048, 6), 2_044);
    assert_eq!(longest_request(1, 4), 0);
}

/// A start says how many states the prefix cache can keep: none where the store has one for each
/// request and no more.
#[test]
fn a_start_says_how_many_states_can_stay() {
    assert_eq!(
        states_line(states_beside(Some(65), 32, 0), 32, false),
        "the prefix cache can keep 31 recurrent states beside 32 requests, and fewer if others wait"
    );
    // The request slot of a copy to the host's memory has one too, so the start says one fewer.
    assert_eq!(
        states_line(states_beside(Some(65), 32, 1), 32, true),
        "the prefix cache can keep 30 recurrent states beside 32 requests, and fewer if others wait; one more is set apart \
         for offload to the host cache"
    );
    for units in [Some(34), Some(33), Some(32), None] {
        assert_eq!(states_beside(units, 32, 0), 0);
        let none = states_line(0, 32, false);
        assert!(
            none.starts_with(
                "no prefix cache: no recurrent state can be kept beside 32 requests, "
            ),
            "{none}"
        );
    }
    // With speculative decoding one place is set aside for each request of the largest plan with
    // draft tokens.
    let with_drafts = |requests, steps, draft_tokens| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: draft_tokens,
            takes_prompts: false,
            takes_answers: true,
        })
    };
    let sizes = [
        with_drafts(8, 32, 3),
        None,
        with_drafts(16, 32, 3),
        with_drafts(32, 512, 0),
    ];
    assert_eq!(live::states_aside(&sizes), 16);
    assert_eq!(live::states_aside(&sizes[3..]), 0);
    assert_eq!(
        [Some(113), Some(67), Some(66)].map(|units| states_beside(units, 32, 32)),
        [47, 1, 0]
    );
}

/// A server without room for one kept state has no prefix cache if a request goes on from one, and
/// a start that asks for one is refused.
#[test]
fn no_prefix_is_shared_where_no_state_can_stay() {
    for (shared, said) in [
        (true, None),
        (true, Some("on")),
        (false, None),
        (false, Some("off")),
    ] {
        for (keeps, recurrent_states) in [(false, 0), (true, 1)] {
            assert_eq!(
                beside_states(shared, said, keeps, recurrent_states),
                Ok(shared),
                "{said:?}"
            );
        }
        let refused = beside_states(shared, said, true, 0);
        assert_eq!(refused.is_err(), said == Some("on"), "{refused:?}");
        assert!(refused.is_err() || refused == Ok(false), "{refused:?}");
    }
}

/// **Weights in another form than the target's are refused in words**, both ways, and with the
/// target's name. Control: the same two errors of another key keep the key's name.
#[test]
fn weights_of_another_form_are_refused_in_words() {
    let said = |e| not_the_targets(e, "t-fp8", "M");
    let (form, method) = (
        ConfigValue::Text("fp8".into()),
        "quantization_config.quant_method",
    );
    assert_eq!(
        said(ModelError::Unsupported(method.into(), form.clone())),
        "config.json: the weights are quantized (`fp8`), and `coral serve t-fp8` has no kernels for that"
    );
    assert_eq!(
        said(ModelError::Missing(method.into())),
        "config.json: the weights are not quantized, and `coral serve t-fp8` has kernels for quantized ones alone"
    );
    for e in [
        ModelError::Unsupported("dtype".into(), form),
        ModelError::Missing("dtype".into()),
    ] {
        assert_eq!(said(e.clone()), format!("config.json: {e:?}"));
    }
}

/// **The bytes of pictures are looked for before the weights are read**: those of 256 requests with
/// as many as a chat may bring, and 256 remembered ones, beside the bytes of the host cache. A byte
/// fewer is refused with the numbers.
#[test]
fn a_host_without_room_for_pictures_is_refused() {
    let size = PictureSize {
        rows: 2,
        columns: 5,
    };
    let form = PictureForm {
        start: "",
        place: "",
        end: "",
        padding: "",
        tokens_per_picture: 1,
        most: 8,
        size,
        input: "",
    };
    // Reading takes 2 GiB for bodies and read pictures, and for eight chats a file of 32 MiB and a
    // decoder's most.
    assert!(
        (5_300_000_000..5_320_000_000).contains(&READING_TAKES),
        "{READING_TAKES}"
    );
    let bytes = (256 * 8 + 256) * 30 + READING_TAKES;
    assert_eq!(pictures_fit(&form, 7, bytes + 7), Ok((8, bytes)));
    let why = pictures_fit(&form, 7, bytes + 6).unwrap_err();
    assert!(
        why.contains(&format!(
            "take {bytes} bytes of host memory, and the host has {}, 7 of",
            bytes + 6
        )),
        "{why}"
    );
    // A host with the very bytes that the load takes, whose files are as many as the pictures take:
    // all that the load pins may be pinned.
    let takes = LoadTakes {
        made: 90,
        staged: 5,
        kept: 3,
        ..LoadTakes::default()
    };
    let (files, stays) = ([bytes + 1], takes.staged + takes.kept);
    let has = files[0] + takes.made + stays;
    let host = load_fits(&files, takes, has).expect("the load fits");
    let (_, asked) =
        pictures_fit(&form, stays, has).expect("the pictures fit once the files are gone");
    assert_eq!(host.min(has - asked), stays);
    // The load fits, and what it leaves pinned leaves the pictures no room.
    let takes = LoadTakes {
        staged: bytes,
        ..LoadTakes::default()
    };
    let has = 2 * bytes - 1;
    assert!(load_fits(&[1], takes, has).is_ok() && pictures_fit(&form, takes.staged, has).is_err());
}

/// **The line of a stage has the target, the seconds since the start began and what has ended.**
#[test]
fn a_stage_of_a_start_says_when_it_ended() {
    let began = Instant::now() - std::time::Duration::from_millis(2_520);
    let line = super::messages::stage_line("h100", began, "the plans are built");
    let seconds = line
        .strip_prefix("h100: start: ")
        .and_then(|l| l.strip_suffix(" s: the plans are built"))
        .and_then(|n| n.parse::<f64>().ok());
    assert!(seconds.is_some_and(|n| (2.5..60.0).contains(&n)), "{line}");
}
