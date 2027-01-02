//! Whole starts of `coral serve mi210` on a host without a GPU, up to startup, and of a second
//! application that only the shared boot knows.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
use super::*;
use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_shared_mi210::file_digest;
use coral_model_llama31::Llama31;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::config::{ConfigReader, ConfigValue};
use coral_plan_schema::contract_entry::row_of_pool;
use coral_plan_schema::kernel::{KernelBuild, BatchBucketWire, BuiltWire, KernelCatalogWire, NeedWire};
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_server_command::{NOT_AT_REST, REFUSED};
use coral_server_startup::{
    policy::ByArrival, BootConfig, Card, CardKernels, Files, LoadedSession, Measured, NoSession,
    NodesMemory, Root, Takes, WithDraftTokens, TargetGroup, OwnHostCache, WorldConfig,
};
use std::path::{Path, PathBuf};

/// The kernels that the target asks for.
fn catalog() -> KernelCatalogWire {
    (MI210.catalog)()
}

/// This crate's tests have it (its feature is on in Cargo.toml's `dev-dependencies`).
const FLAG: &str = "--unverified-test-build";
const LLAMA: &[u8] = include_bytes!("../../../../std/models/configs/llama31_8b.config.json");
const GEMMA: &[u8] = include_bytes!("../../../../std/models/configs/gemma3_27b.config.json");
/// The target as it is, but that it finds two GPUs without looking, has 1 TiB of host memory
/// whatever this machine has, and stops once it has its config.
const NO_GPUS: Application = Application {
    config: MI210_TWO.config,
    policy: MI210_TWO.policy,
    ..NO_GPU
};
const NO_GPU: Application = Application {
    stand_ins: &["no GPU, and nothing is opened"],
    card: Card {
        gpus: || Ok(coral_server_startup::Listed { own: 2, all: 2 }),
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        root: Root {
            open: |_, _, _| Err(NoSession::Stopped),
            ..CARD.root
        },
        ..CARD
    },
    ..MI210
};

/// A new directory of the test's own.
fn dir(name: &str) -> Result<PathBuf, std::io::Error> {
    let d = std::env::temp_dir().join(format!("coral-llama-mi210-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

/// What `coral serve` prints for the checkpoint in `root` and `target`, [`NO_GPU`] or one like it:
/// `config` is its configuration, beside a weight file whose pin is wrong. Every file of the target
/// is looked for under `files`.
fn serve(
    target: &Application,
    root: &Path,
    config: &[u8],
    files: &Path,
) -> Result<String, std::io::Error> {
    serve_with(target, root, config, files, &[FLAG])
}

/// [`serve`] with the words `more` in the place of the flag. Without the flag it is the run of a
/// build that does not know it, as an operator has it.
fn serve_with(
    target: &Application,
    root: &Path,
    config: &[u8],
    files: &Path,
    more: &[&str],
) -> Result<String, std::io::Error> {
    std::fs::write(root.join("config.json"), config)?;
    let pins = coral_server_command::pins_text([
        ("config.json", file_digest(config)),
        ("w.safetensors", [0; 32]),
    ]);
    std::fs::write(root.join(coral_server_command::PINS), pins)?;
    let [at, files] = [root, files].map(|p| p.display().to_string());
    let mut words = vec!["serve", target.name, &at, "127.0.0.1:0"];
    for option in ["--kernels", "--objects", "--rocm", "--lt-root"] {
        words.extend([option, &files]);
    }
    words.extend(more);
    let args: Vec<String> = words.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    let run = if more.contains(&FLAG) {
        coral_server_command::run
    } else {
        coral_server_command::run_without_flag
    };
    run(&args, &[target], &mut out)?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// **Each word in `Application::takes_together` is one that its option takes**: with all of them
/// given, the start is refused at the first file, as none is there, and not at an option. The one
/// left out there has its words asked by the shared boot's tests. The options that take a path are
/// these: the test of the whole command line, in tests/plans, gives a file for each.
#[test]
fn every_option_is_there_with_a_word_that_it_takes() -> Result<(), std::io::Error> {
    let paths: Vec<&str> = MI210_TWO
        .takes()
        .into_iter()
        .filter(|(_, t)| *t == Takes::Path)
        .map(|(name, _)| name)
        .collect();
    let given = [
        "--kernels",
        "--objects",
        "--rocm",
        "--lt-root",
        "--rccl",
        "--tuner",
    ];
    assert_eq!(
        paths, given,
        "give a file for a new one in tests/plans/tests/llama/mi210_target.rs, and name it here"
    );
    let root = dir("options")?;
    std::fs::write(root.join("config.json"), LLAMA)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", file_digest(LLAMA))]),
    )?;
    let [at, none] = [root.clone(), root.join("none")].map(|p| p.display().to_string());
    let mut words = vec!["serve", "mi210", &at, "127.0.0.1:0", FLAG];
    for (name, takes) in MI210_TWO.takes_together() {
        words.extend([name, if let Takes::Word(w) = takes { w } else { &none }]);
    }
    let (args, mut out) = (
        words.into_iter().map(str::to_string).collect::<Vec<_>>(),
        vec![],
    );
    assert_eq!(
        coral_server_command::run(&args, &[&NO_GPUS], &mut out)?,
        REFUSED
    );
    let said = String::from_utf8_lossy(&out).into_owned();
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve mi210: refused: ") && last.contains(&none),
        "at a file: {said}"
    );
    std::fs::remove_dir_all(&root)
}

/// **A checkpoint larger than the host's memory is refused before one of its files is read**: a
/// file of 8 TiB that holds no block of the disk. Control: with a small file the same command gets
/// past this check, to the kernels, which no file brings. The model has two of its layers, so that
/// what the GPU is sent has room.
#[test]
fn a_checkpoint_larger_than_the_memory_is_refused_by_its_size() -> Result<(), std::io::Error> {
    let root = dir("large")?;
    for empty in ["gfx90a/manifests", "hipblaslt/manifests", "rocm"] {
        std::fs::create_dir_all(root.join(empty))?;
    }
    for list in ["rocm/closure-files", "hipblaslt/library-files"] {
        std::fs::write(root.join(list), "")?;
    }
    let (all, two) = (r#""num_hidden_layers":32"#, r#""num_hidden_layers":2"#);
    let config = String::from_utf8_lossy(LLAMA).replacen(all, two, 1);
    assert!(config.contains(two) && !config.contains(all), "{config}");
    let boot = |bytes: u64| {
        std::fs::File::create(root.join("w.safetensors"))?.set_len(bytes)?;
        serve(&NO_GPU, &root, config.as_bytes(), &root)
    };
    let large = boot(1 << 43)?;
    let whole = |l: &str| {
        l.contains("refused: the load takes ")
            && l.contains(": 8796093022208 for the checkpoint's files, 0 for ")
    };
    assert!(large.lines().any(whole), "{large}");
    let small = boot(16)?;
    assert!(
        small.contains("refused: kernels that the plans launch and no file brings"),
        "{small}"
    );
    // Nobody named a number of draft tokens: the target has its own rates to begin with.
    assert!(
        small.contains(": up to 5 draft tokens a request from its own text, as many as are worth"),
        "{small}"
    );
    std::fs::remove_dir_all(&root)
}

/// The control of the shared boot's test that a block diffusion model is refused by its kind: a
/// model of a served kind gets past that check, to the first missing file.
#[test]
fn a_model_of_a_served_kind_gets_to_the_files() -> Result<(), std::io::Error> {
    let root = dir("served")?;
    let served = serve(&NO_GPU, &root, LLAMA, &root.join("none"))?;
    assert!(served.contains("none/gfx90a/manifests: "), "{served}");
    assert!(
        !served.contains("dearest fact"),
        "a plan that serves evaluates no fact on a step: {served}"
    );
    std::fs::remove_dir_all(&root)
}

/// **It refuses another model's checkpoint by its kind**, Gemma 3's here, and says what it serves.
/// Control: the test above, for Llama's own.
#[test]
fn a_checkpoint_of_another_model_is_refused_by_its_kind() -> Result<(), std::io::Error> {
    let root = dir("kinds")?;
    let said = serve_with(&NO_GPU, &root, GEMMA, &root.join("none"), &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let why = "describes a model of the kind `gemma3`, and `coral serve mi210` serves Llama 3.1\n";
    assert!(
        said.ends_with(&format!("coral serve mi210: refused: config.json {why}")),
        "{said}"
    );
    Ok(())
}

/// What a kernel of [`wide`] says of a pool that it takes. It has no contract, so a start ends
/// there.
const TAKEN: &str = "a pool of 64 rows a page is taken";

/// The MI210's kernels, but that each over the pool is for a page of 64 rows, and named so. Llama's
/// layer keeps 4,096 bytes a row.
fn wide() -> KernelCatalogWire {
    fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        row_of_pool(&[64 * 4_096], need)?;
        Err(TAKEN)
    }
    let mut all = catalog();
    for e in all.entries.iter_mut().filter(|e| e.id.contains("_p16")) {
        (e.id, e.build) = (e.id.replace("_p16", "_p64"), KernelBuild::Whole(build));
    }
    all
}

/// **The rows of a page are those of the target, not of the card**: two targets on one card, with
/// pages of 16 and of 64 rows, each refuse the other's kernels, by the kernel's name, before a file
/// is looked at. Control: each takes its own, so the first gets to the files. That every kernel of
/// the card refuses a page of 64 rows is tested beside the catalog.
#[test]
fn two_targets_on_one_card_have_pages_of_their_own() -> Result<(), std::io::Error> {
    const WIDE: Application = Application {
        name: "wide",
        catalog: wide,
        config: BootConfig {
            world: WorldConfig {
                gpus: 1,
                max_pages: Some(5_264),
                page_rows: 64,
                max_in_flight_batches: 1,
                recurrent_states: None,
                window_kept_pages: None,
                host_cache_pages: OwnHostCache::NONE,
                prompt_ends_offloaded: false,
                tokens_per_host_state: None,
            },
            ..MI210.config
        },
        ..NO_GPU
    };
    const OTHER: &str = "no variant of the contract has the page stride of the plan's pool";
    let root = dir("pages")?;
    let none = root.join("none");
    let served = serve(&NO_GPU, &root, LLAMA, &none)?;
    assert!(
        served.contains("pages of 16 rows") && served.contains("none/gfx90a/manifests: "),
        "{served}"
    );
    for (target, page, why) in [
        (
            Application {
                catalog: wide,
                ..NO_GPU
            },
            "_p64",
            OTHER,
        ),
        (Application { catalog, ..WIDE }, "_p16", OTHER),
        (WIDE, "_p64", TAKEN),
    ] {
        let said = serve(&target, &root, LLAMA, &none)?;
        let kernels = (target.catalog)().entries;
        let named = kernels
            .iter()
            .find(|e| said.contains(&format!("NotBuilt({:?}, {why:?})", e.id)));
        assert!(
            named.is_some_and(|e| e.id.contains(page)) && !said.contains("manifests"),
            "{page}: {said}"
        );
    }
    std::fs::remove_dir_all(&root)
}

/// What the second target opens with: its own names, folders, endings and settings, and nothing of
/// the MI210's. Each assertion is on one field of its value.
fn other_opens(
    config: OpenConfig,
    session: SessionConfig,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let files: Vec<(&str, Vec<&str>)> = config
        .files
        .iter()
        .map(|g| {
            (
                g.name.as_str(),
                g.files.iter().map(|f| f.name.as_str()).collect(),
            )
        })
        .collect();
    let want = [
        (
            "kernel manifests",
            vec!["launched.manifest", "idle.manifest"],
        ),
        ("code objects", vec!["launched.obj"]),
        ("vendor's runtime", vec!["sub/b", "sub/a"]),
    ];
    assert_eq!(
        files, want,
        "a list's own order, and the one object that the plan launches"
    );
    assert_eq!(
        (
            config.devices,
            session.name,
            session.max_submissions_in_flight
        ),
        (vec![1], b"a-model".to_vec(), 1)
    );
    Err(NoSession::Stopped)
}

/// **The value is enough for another target**: one with other values in every field starts through
/// the same boot, reads its own files and no other, takes its own option and none of the MI210's,
/// has no measured rule, and gives its root the config, with the flag and without. Only the kernels
/// are the MI210's, since plans need some.
#[test]
fn another_target_boots_by_its_value_alone() -> Result<(), std::io::Error> {
    let root = dir("other")?;
    for (file, text) in [
        ("a/launched.manifest", "m"),
        ("b/idle.manifest", "m"),
        ("b/unlisted.manifest", "m"),
        ("objects/launched.obj", "o"),
        ("objects/idle.obj", "o"),
        ("runtime/sub/a", "r"),
        ("runtime/sub/b", "r"),
        ("list", "sub/b 00\nsub/a 00\n"),
    ] {
        let file = root.join(file);
        std::fs::create_dir_all(file.parent().unwrap_or(&root))?;
        std::fs::write(file, text)?;
    }
    std::fs::write(root.join("config.json"), LLAMA)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", file_digest(LLAMA))]),
    )?;
    // One entry has every launch digest of the MI210's kernels, so its one object is that of all
    // the plan launches.
    let launched = LAUNCH_DIGESTS.iter().map(|(_, d)| ("launched", *d));
    let digests: &'static [(&str, &str)] = Vec::leak(launched.chain([("idle", "00")]).collect());
    let other = Application {
        name: "other",
        card: Card {
            device_noun: "Other",
            gpus: || Ok(coral_server_startup::Listed { own: 1, all: 2 }),
            host_memory: || Some(1 << 40),
            nodes_memory: || {
                Some(NodesMemory {
                    nodes: vec![3],
                    bytes: 1 << 40,
                })
            },
            card_memory: || None,
            kernels: CardKernels {
                manifests: Files::CommittedList(
                    "launched a/launched.manifest 00\nidle b/idle.manifest 00\n",
                ),
                digests,
                object_suffix: ".obj",
            },
            groups: &[TargetGroup {
                name: "vendor's runtime",
                files: Files::Listed {
                    list: "list",
                    root: "--runtime",
                },
            }],
            several: None,
            host_copies_seen: true,
            root: Root {
                runtime: || [9; 32],
                open: other_opens,
                ..CARD.root
            },
        },
        model: &WithDraftTokens(Llama31, 5),
        pictures: None,
        catalog,
        plans: MI210.plans,
        stand_ins: &[],
        outside_plugins: &[],
        config: BootConfig {
            world: WorldConfig {
                gpus: 1,
                max_pages: Some(21_056),
                page_rows: 16,
                max_in_flight_batches: 1,
                recurrent_states: None,
                window_kept_pages: None,
                host_cache_pages: OwnHostCache::NONE,
                prompt_ends_offloaded: false,
                tokens_per_host_state: None,
            },
            ..MI210.config
        },
        policy: || Box::new(ByArrival),
        measured: Measured {
            initial_copy_pacing: MI210.measured.initial_copy_pacing,
            draft_prior: MI210.measured.draft_prior,
            side_by_side_tokens: 0,
        },
    };
    let at = |p: &str| root.join(p).display().to_string();
    let (model, objects, runtime) = (at(""), at("objects"), at("runtime"));
    let start_of = |other: &Application, more: &[&str], code: i32| {
        let mut words = vec![
            "serve",
            "other",
            &model,
            "127.0.0.1:0",
            "--kernels",
            &model,
            "--objects",
            &objects,
        ];
        words.extend(["--gpus", "1", "--name", "a-model"]);
        words.extend(more);
        let args: Vec<String> = words.iter().map(|w| w.to_string()).collect();
        let mut out = vec![];
        let run = if more.contains(&FLAG) {
            coral_server_command::run
        } else {
            coral_server_command::run_without_flag
        };
        assert_eq!(run(&args, &[other], &mut out)?, code);
        Ok::<_, std::io::Error>(String::from_utf8_lossy(&out).into_owned())
    };
    let start = |more: &[&str], code: i32| start_of(&other, more, code);
    let said = start(&["--runtime", &runtime, FLAG], NOT_AT_REST)?;
    assert!(
        said.ends_with("the devices did not come to rest: the Other stopped as it opened\n"),
        "{said}"
    );
    for line in [
        "other: the driver lists 1 Other\n",
        "prompts are read in the order of arrival\n",
        "other: GPU 1:\n",
        "other: the host has 1099511627776 bytes of memory for the load\n",
        "other: memory nodes [3], where pinned memory goes, have 1099511627776 bytes, free or in cached files, for what the start pins\n",
    ] {
        assert!(said.contains(line), "{line}: {said}");
    }
    assert!(
        !said.replace(&model, "").to_lowercase().contains("mi210"),
        "{said}"
    );
    let said = start(&["--runtime", &runtime], NOT_AT_REST)?;
    assert!(
        said.ends_with("the devices did not come to rest: the Other stopped as it opened\n"),
        "{said}"
    );
    assert!(start(&[FLAG], REFUSED)?.ends_with("refused: --runtime <path> is needed\n"));
    assert!(start(&["--rocm", &runtime, FLAG], REFUSED)?.contains("unknown option `--rocm`"));
    // Planted: the same target with three steps on their way. The host feeds each token of this
    // model, so the serving loop has one, and the start says so by name and opens nothing.
    let world = WorldConfig {
        max_in_flight_batches: 3,
        ..other.config.world
    };
    let deep = Application {
        config: BootConfig {
            world,
            ..other.config
        },
        ..other
    };
    let said = start_of(&deep, &["--runtime", &runtime, FLAG], REFUSED)?;
    let why = "refused: the serving loop has one batch in flight where the host feeds each token, and this start asks for 3\n";
    assert!(
        said.ends_with(why) && !said.contains("stopped as it opened"),
        "{said}"
    );
    // And as an operator asks for it, without draft tokens.
    let more = [
        "--runtime",
        &runtime,
        FLAG,
        "--draft-tokens",
        "0,1",
        "--max-in-flight",
        "2",
    ];
    let said = start(&more, REFUSED)?;
    assert!(
        said.ends_with(&why.replace("asks for 3", "asks for 2")),
        "{said}"
    );
    // Planted: the same target on a host whose node 3 has one byte. The start names the node and
    // opens nothing, whatever the whole host has.
    let nodes_memory = || {
        Some(NodesMemory {
            nodes: vec![3],
            bytes: 1,
        })
    };
    let full = Application {
        card: Card {
            nodes_memory,
            ..other.card
        },
        ..other
    };
    let said = start_of(&full, &["--runtime", &runtime, FLAG], REFUSED)?;
    let why =
        "the host's memory node 3, where pinned memory goes, has 1, free or in cached files: ";
    assert!(
        said.contains("refused: the start pins ") && said.contains(why),
        "{said}"
    );
    assert!(!said.contains("stopped as it opened"), "{said}");
    // Planted: the same target on a host with one byte in all. The start asks the card what the
    // host has, says it, and opens nothing.
    let full = Application {
        card: Card {
            host_memory: || Some(1),
            ..other.card
        },
        ..other
    };
    let said = start_of(&full, &["--runtime", &runtime, FLAG], REFUSED)?;
    assert!(
        said.contains("other: the host has 1 bytes of memory for the load\n"),
        "{said}"
    );
    assert!(
        said.contains("refused: the load takes ")
            && said.contains(" bytes of host memory, and the host has 1: "),
        "{said}"
    );
    assert!(!said.contains("stopped as it opened"), "{said}");
    // Planted: the object that every launch needs is not there. The start names it and opens
    // nothing.
    std::fs::remove_file(root.join("objects/launched.obj"))?;
    let said = start(&["--runtime", &runtime, FLAG], REFUSED)?;
    let why = "launched: a list names it, and launched.obj is not in the directory of --objects";
    assert!(
        said.contains("refused: kernels that the plans launch and no file brings (")
            && said.contains(why),
        "{said}"
    );
    std::fs::remove_dir_all(&root)
}

/// Set in a child: the numbers of `--gpus` it starts with.
const LOOKS: &str = "CORAL_TEST_LOOKS_FIRST";
/// The reviewed band tables of RCCL.
const RING: &str =
    "world=2;ar:0:163840:ring:ll;ar:163841:max:ring:simple;ag:0:max:ring:simple;bc:0:max:ring:ll";
const TREE: &str =
    "world=2;own:1376256;ar:0:344064:tree:ll;ar:344065:max:tree:simple;ag:0:max:ring:simple;bc:0:max:ring:ll";

/// **A start for several GPUs refuses a wrong variable of RCCL before it opens or reads anything**,
/// by its name: the directory of the model is not there, and the driver's list is not to be had.
/// Each case is a process of its own, which `serve`s the target with its own look. Controls: a
/// right value, a name that only changes the log, and one GPU, which runs no collective, go on to
/// the list.
#[test]
fn a_wrong_variable_of_rccl_is_refused_before_anything_is_looked_for() -> Result<(), std::io::Error>
{
    const NAME: &str = "tests::a_wrong_variable_of_rccl_is_refused_before_anything_is_looked_for";
    const NO_LIST: &str = "refused: no list of GPUs\n";
    if let Ok(gpus) = std::env::var(LOOKS) {
        let of = if gpus.contains(',') { MI210_TWO } else { MI210 };
        let target = Application {
            card: Card {
                gpus: || Err("no list of GPUs".to_string()),
                ..of.card
            },
            ..of
        };
        let words = [
            "serve",
            target.name,
            "/no/such/model",
            "127.0.0.1:0",
            FLAG,
            "--gpus",
            &gpus,
        ];
        let (args, mut out) = (words.map(str::to_string), vec![]);
        assert_eq!(
            coral_server_command::run(&args, &[&target], &mut out)?,
            REFUSED
        );
        println!("{}", String::from_utf8_lossy(&out));
        return Ok(());
    }
    let start = |gpus: &str, set: &[(&str, &str)]| {
        let mut child = std::process::Command::new(std::env::current_exe()?);
        child
            .args(["--exact", NAME, "--nocapture"])
            .env_clear()
            .env(LOOKS, gpus)
            .envs(set.iter().copied());
        let out = child.output()?;
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success()
                && said.contains("coral serve mi210")
                && said.contains(": refused: "),
            "{said}"
        );
        Ok::<_, std::io::Error>(said)
    };
    let wrong = [
        (
            ("NCCL_ALGO", "ring"),
            "NCCL_ALGO=ring is set; the collective library runs only with NCCL_ALGO=ring,tree",
        ),
        (
            ("NCCL_NTHREADS", "2"),
            "NCCL_NTHREADS is set: it can change what the collective library runs",
        ),
        (
            ("NCCL_TUNER_PLUGIN", "/tmp/other.so"),
            "NCCL_TUNER_PLUGIN is set: it can change what the collective library runs",
        ),
        (("CORAL_COLL_BANDS", ""), "CORAL_COLL_BANDS= is set; "),
    ];
    for (set, why) in wrong {
        let said = start("0,1", &[set])?;
        assert!(
            said.contains(why) && !said.contains(NO_LIST),
            "{set:?}: {said}"
        );
        let said = start("1", &[set])?;
        assert!(said.contains(NO_LIST), "one GPU, {set:?}: {said}");
    }
    for right in [
        &[][..],
        &[("NCCL_ALGO", "ring,tree")],
        &[("NCCL_DEBUG", "INFO"), ("PATH", "/bin")],
    ] {
        let said = start("0,1", right)?;
        assert!(said.contains(NO_LIST), "control, {right:?}: {said}");
    }
    // It asks for the band table of its own pins, and takes no other reviewed one.
    for (bands, own) in [(RING, false), (TREE, true)] {
        let said = start("0,1", &[("CORAL_COLL_BANDS", bands)])?;
        assert_eq!(said.contains(NO_LIST), own, "{bands}: {said}");
    }
    Ok(())
}

/// The refusal names how many cards the target serves Llama on.
#[test]
fn three_devices_are_refused_before_a_plan_is_built() {
    let int = |k: &str, n| (k.to_string(), ConfigValue::Int(n));
    let text = |k: &str, s: &str| (k.to_string(), ConfigValue::Text(s.to_string()));
    let source = ConfigReader::new(
        [
            text("model_type", "llama"),
            text("hidden_act", "silu"),
            text("torch_dtype", "float32"),
            int("hidden_size", 16),
            int("intermediate_size", 24),
            int("num_attention_heads", 2),
            int("num_key_value_heads", 1),
            int("num_hidden_layers", 2),
            int("vocab_size", 32),
            int("max_position_embeddings", 64),
            int("eos_token_id", 31),
            ("rms_norm_eps".to_string(), ConfigValue::Real(1e-5)),
            ("rope_theta".to_string(), ConfigValue::Real(10_000.0)),
        ]
        .into(),
    );
    let Ok(model) = MI210.model.read(source.clone()) else {
        panic!("refused")
    };
    let at = Placement {
        device_kind: String::new(),
        backend: String::new(),
        devices: vec![1, 2, 3],
        rows_per_page: 16,
        pages: vec![8],
        slots: 32,
        recurrent_states: None,
        copy_digest: vec![],
        host_copy_digest: vec![],
        host_read_digest: vec![],
        host_slice_digest: vec![],
    };
    let refused = crate::plans(source, &model, &KernelCatalogWire::default(), &at).err();
    assert_eq!(
        refused.as_deref(),
        Some("plan builder: OtherCards { given: 3, serves: [1, 2] }")
    );
}

/// **Which attention runs on each side of every border, with the numbers written out**: a limit of
/// `kernels.rs` moved by one is red here. Steps are `(requests, rows)`.
#[test]
fn the_attention_changes_at_these_steps() {
    let at = |of: &dyn Fn(u64, u64) -> Option<&'static str>, steps: &[(u64, u64)], name: &str| {
        for (requests, rows) in steps {
            assert_eq!(
                of(*requests, *rows),
                Some(name),
                "{requests} requests, {rows} rows"
            );
        }
    };
    let one = |requests, rows| kernels::ONE_GPU.at(requests, rows).first().copied();
    at(&one, &[(1, 1)], "pair of 32");
    at(&one, &[(2, 2), (12, 12)], "pair of 16");
    at(&one, &[(1, 2), (32, 64)], "pair of several rows");
    at(
        &one,
        &[(13, 13), (32, 32), (32, 65), (1, 383), (32, 383)],
        "unified",
    );
    at(&one, &[(2, 384), (32, 2048)], "unified, wide blocks");
    at(&one, &[(1, 384), (1, 2048)], "prefix");
    let two = |requests, rows| kernels::TWO_GPUS.at(requests, rows).first().copied();
    at(&two, &[(1, 1), (2, 2)], "pair of 64");
    at(&two, &[(3, 3), (4, 4)], "pair of 32");
    at(&two, &[(5, 5), (32, 32)], "pair of 16");
    at(
        &two,
        &[(1, 2), (3, 4), (7, 8)],
        "pair of several rows, 64 segments",
    );
    at(
        &two,
        &[(8, 9), (15, 16)],
        "pair of several rows, 32 segments",
    );
    at(&two, &[(16, 17), (32, 128)], "pair of several rows");
    at(
        &two,
        &[
            (32, 129),
            (1, 255),
            (2, 256),
            (32, 383),
            (32, 513),
            (1, 769),
            (1, 1023),
        ],
        "unified",
    );
    at(&two, &[(2, 384), (32, 512)], "unified, wide blocks");
    at(&two, &[(1, 256), (1, 768)], "prefix");
    at(&two, &[(2, 768), (32, 1023)], "decode_prefill_split");
    at(
        &two,
        &[(1, 1024), (1, 2048), (2, 1024), (32, 2432)],
        "prompts by AMD's kernel",
    );
    // With the draft head the model's steps take the same.
    let head = |requests, rows| {
        kernels::TWO_GPUS_DRAFT_HEAD
            .at(requests, rows)
            .first()
            .copied()
    };
    for (requests, rows) in [
        (1, 1),
        (1, 4),
        (3, 3),
        (32, 32),
        (32, 128),
        (32, 129),
        (32, 384),
        (32, 2432),
    ] {
        assert_eq!(head(requests, rows), two(requests, rows));
    }
}

/// Every row gives its entry, and each attention kernel wherever it is right.
#[test]
fn every_row_gives_its_entry() {
    for of in [
        kernels::ONE_GPU,
        kernels::TWO_GPUS,
        kernels::TWO_GPUS_DRAFT_HEAD,
    ] {
        assert_eq!(of.faults(), [""; 0]);
    }
    // A drafter's passes have sizes of their own, as three rows after a step of three requests.
    assert_eq!(kernels::TWO_GPUS_DRAFT_HEAD.faults_with_passes(), [""; 0]);
}

/// **Each large step runs the build with 128 rows a block**, by the entries that the target asks
/// for. On two GPUs the answers' rows go apart, at 768 rows by the contract whose first launch is
/// `starts_parted`; from 1,024 on AMD's kernel, which has such blocks too, reads the prompts, by
/// that of `prompts_parted`.
#[test]
fn the_large_steps_have_wide_blocks() {
    let all = catalog();
    let at = |entry: &str, requests: u64| -> Vec<u64> {
        let id = format!("coral.mi210/{entry}");
        let of = all
            .entries
            .iter()
            .filter(|e| e.id == id)
            .flat_map(|e| &e.covers.buckets);
        of.filter(|r| r.requests == requests && r.tokens >= 384)
            .map(|r| r.tokens)
            .collect()
    };
    let large = [1024, 1536, 2048];
    let (one, two) = (
        "uattn_bf16_qh32_kvh8_d128_p16_r32",
        "uattn_bf16_qh16_kvh4_d128_p16_r32",
    );
    assert_eq!(
        (
            at(&format!("{one}_m128"), 32),
            at(&format!("{one}_m128"), 1)
        ),
        (vec![384, 512, 768, 1024, 1536, 2048], vec![])
    );
    assert_eq!(
        (
            at(&format!("{two}_m128"), 32),
            at(&format!("{two}_m128"), 1)
        ),
        (vec![384, 512], vec![])
    );
    // No kernel of one GPU parts its rows, so the entries are those of two. The longest step is for
    // requests that share it.
    assert_eq!(at("starts_parted", 32), [768]);
    assert_eq!(
        (at("prompts_parted", 32), at("prompts_parted", 1)),
        (vec![1024, 1536, 2432, 4864], large.to_vec())
    );
    assert_eq!((at(one, 32), at(two, 32)), (vec![], vec![]));
}

/// **Only one GPU holds a step short beside many answers.** Two take as many prompt tokens as fit,
/// with the drafter and without, and each start says its own.
#[test]
fn each_target_says_how_it_reads_beside_many_answers() {
    let says = |of: &Application| (of.policy)().describe().join("\n");
    let limit = "from 28 answers on a step has at most 768 tokens";
    assert!(says(&MI210).contains(limit), "{}", says(&MI210));
    for of in [&MI210_TWO, &crate::drafter::MI210_DRAFTER] {
        let said = says(of);
        assert!(
            said.starts_with("prompts are read in the order of arrival") && !said.contains(limit),
            "{said}"
        );
    }
}

/// **On two GPUs a request slot goes to the most of its prompt in the cache**, or first to one that
/// waited 300 s; who has one is read by arrival. One GPU and the drafter's target: by arrival.
#[test]
fn two_gpus_give_request_slots_to_the_most_cached_first() {
    use coral_server_startup::policy::{
        ArrivalOrder, CachedTokens, Moment, UnreadTokens, WaitingPrompt,
    };
    let line =
        [(1, 0, 0), (2, 50, 0), (3, 900, 0), (4, 0, 300)].map(|(n, cached, s)| WaitingPrompt {
            unread_tokens: UnreadTokens(1_000),
            cached_tokens: CachedTokens(cached),
            waited: std::time::Duration::from_secs(s),
            resumes_answer: false,
            had_slot: false,
            begun: false,
            arrival: ArrivalOrder(n),
        });
    let (now, policy) = (
        Moment {
            waiting_prompts: 4,
            ..Moment::default()
        },
        (MI210_TWO.policy)(),
    );
    let (mut slots, mut reads) = (line, line);
    policy.slot_order(&now, &mut slots);
    policy.order(&now, &mut reads);
    assert_eq!(
        [slots, reads].map(|l| l.map(|p| p.arrival.0)),
        [[4, 3, 2, 1], [1, 2, 3, 4]]
    );
    assert!(policy.reorders(&now) && !(MI210.policy)().reorders(&now));
    assert!(!(crate::drafter::MI210_DRAFTER.policy)().reorders(&now));
}

/// **The longest step on two GPUs is for 4,400 waiting prompt tokens and more**: with fewer a step
/// has the most tokens of the size before it. The target has both sizes, the drafter's only the
/// shorter, and the start says the rule.
#[test]
fn the_longest_step_waits_for_many_prompt_tokens() {
    use crate::policy::longest_step;
    assert_eq!([0, 4_399].map(longest_step), [2_432; 2]);
    assert!([4_400, 100_000]
        .map(longest_step)
        .iter()
        .all(|n| *n >= 4_864));
    let longest = |of: &[BatchBucketWire]| of.iter().map(|b| b.tokens).max();
    assert_eq!(longest(kernels::TWO_GPUS_SIZES), Some(4_864));
    assert_eq!(longest(kernels::DRAFT_HEAD_SIZES), Some(2_432));
    assert_eq!(
        kernels::DRAFT_HEAD_SIZES.len() + 1,
        kernels::TWO_GPUS_SIZES.len()
    );
    let says = (MI210_TWO.policy)().describe().join("\n");
    assert!(
        says.contains("only while at least 4400 prompt tokens wait"),
        "{says}"
    );
}

/// **Real `Application::open` refuses undeclared outside plugins (including `policy.parts`) and
/// spoofed `coral/` plugins before calling `open_root`**, while a declared outside plugin under
/// `--unverified-test-build` prints its banner line and reaches `open_root`.
#[test]
fn application_open_refuses_undeclared_outside_and_spoofed_plugins_before_open_root(
) -> Result<(), std::io::Error> {
    use coral_plan_schema::data::RegisteredSpecWire;
    use coral_server_startup::{OutsidePlugin, PluginKind};
    use std::sync::atomic::{AtomicBool, Ordering};

    static OPEN_ROOT_CALLED: AtomicBool = AtomicBool::new(false);
    fn record_open(
        _: OpenConfig,
        _: SessionConfig,
        _: &mut dyn FnMut(OpenedWith),
    ) -> Result<LoadedSession, NoSession> {
        OPEN_ROOT_CALLED.store(true, Ordering::SeqCst);
        Err(NoSession::Stopped)
    }

    let root = dir("outside-plugins-open")?;
    for (file, text) in [("a/launched.manifest", "m"), ("objects/launched.obj", "o")] {
        let file = root.join(file);
        std::fs::create_dir_all(file.parent().unwrap_or(&root))?;
        std::fs::write(file, text)?;
    }
    std::fs::write(root.join("config.json"), LLAMA)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", file_digest(LLAMA))]),
    )?;
    let launched = LAUNCH_DIGESTS.iter().map(|(_, d)| ("launched", *d));
    let digests: &'static [(&str, &str)] = Vec::leak(launched.collect());
    let base = Application {
        name: "other",
        card: Card {
            device_noun: "Other",
            gpus: || Ok(coral_server_startup::Listed { own: 1, all: 2 }),
            host_memory: || Some(1 << 40),
            nodes_memory: || None,
            card_memory: || None,
            kernels: CardKernels {
                manifests: Files::CommittedList("launched a/launched.manifest 00\n"),
                digests,
                object_suffix: ".obj",
            },
            groups: &[],
            several: None,
            host_copies_seen: true,
            root: Root {
                runtime: || [9; 32],
                open: record_open,
                ..CARD.root
            },
        },
        model: &WithDraftTokens(Llama31, 5),
        pictures: None,
        catalog,
        plans: |r, m, k, at, c| {
            let mut planned = (MI210.plans)(r, m, k, at, c)?;
            planned.deployment.policy.parts.push(RegisteredSpecWire {
                id: "external.session/part-law".to_string(),
                attributes: vec![],
            });
            Ok(planned)
        },
        stand_ins: &[],
        outside_plugins: &[],
        config: BootConfig {
            world: WorldConfig {
                gpus: 1,
                max_pages: Some(21_056),
                page_rows: 16,
                max_in_flight_batches: 1,
                recurrent_states: None,
                window_kept_pages: None,
                host_cache_pages: OwnHostCache::NONE,
                prompt_ends_offloaded: false,
                tokens_per_host_state: None,
            },
            ..MI210.config
        },
        policy: || Box::new(ByArrival),
        measured: Measured {
            initial_copy_pacing: MI210.measured.initial_copy_pacing,
            draft_prior: MI210.measured.draft_prior,
            side_by_side_tokens: 0,
        },
    };
    let at = |p: &str| root.join(p).display().to_string();
    let (model, objects) = (at(""), at("objects"));
    let run_app = |target: &Application, want_code: i32| -> Result<String, std::io::Error> {
        OPEN_ROOT_CALLED.store(false, Ordering::SeqCst);
        let args: Vec<String> = [
            "serve",
            "other",
            &model,
            "127.0.0.1:0",
            "--kernels",
            &model,
            "--objects",
            &objects,
            "--gpus",
            "1",
            "--name",
            "a-model",
            FLAG,
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let mut out = vec![];
        assert_eq!(
            coral_server_command::run(&args, &[target], &mut out)?,
            want_code
        );
        Ok(String::from_utf8_lossy(&out).into_owned())
    };

    // Case 1: undeclared outside law in policy.parts is refused BEFORE open_root runs.
    let said = run_app(&base, REFUSED)?;
    assert!(
        said.contains("undeclared outside plugin(s): law external.session/part-law"),
        "{said}"
    );
    assert!(
        !OPEN_ROOT_CALLED.load(Ordering::SeqCst),
        "open_root must not be called for undeclared policy.parts plugin"
    );

    // Case 2: unknown coral/-prefixed op is refused BEFORE open_root runs.
    let spoofed = Application {
        plans: |r, m, k, at, c| {
            let mut planned = (MI210.plans)(r, m, k, at, c)?;
            planned.deployment.policy.ops.push(RegisteredSpecWire {
                id: "coral/spoofed-op".to_string(),
                attributes: vec![],
            });
            Ok(planned)
        },
        ..base
    };
    let said = run_app(&spoofed, REFUSED)?;
    assert!(
        said.contains("unknown coral/ plugin(s) not of this repository: operator coral/spoofed-op"),
        "{said}"
    );
    assert!(
        !OPEN_ROOT_CALLED.load(Ordering::SeqCst),
        "open_root must not be called for spoofed coral/ op"
    );

    // Case 3 (positive control): declared outside law under --unverified-test-build reaches
    // open_root.
    const DECLARED: &[OutsidePlugin<'static>] = &[OutsidePlugin {
        kind: PluginKind::Law,
        id: "external.session/part-law",
        crate_name: "coral-external-session",
    }];
    let declared = Application {
        outside_plugins: DECLARED,
        ..base
    };
    let said = run_app(&declared, NOT_AT_REST)?;
    assert!(
        said.contains("unverified outside law external.session/part-law (coral-external-session)"),
        "{said}"
    );
    assert!(
        OPEN_ROOT_CALLED.load(Ordering::SeqCst),
        "declared outside plugin under --unverified-test-build should reach open_root"
    );

    std::fs::remove_dir_all(&root)
}
