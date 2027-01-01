//! **A start of DeepSeek-V4 as the server's startup does it, up to what V4 lacks**
//! ([`experiment`]): `coral serve h100-deepseek4-experiment` with the flag of a start for tests, on
//! a host without a GPU and with no file of a kernel. It reads the tiny model's `config.json`,
//! builds the plans, and does every check of a start in its order. The refusal that it ends with is
//! what this test is for: the line `V4 LACKS`.
//!
//! **Nothing of this is served, nor verified**: the kernels are stand-ins.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_llama31_h100::H100;
use coral_server_command::{run, PINS, REFUSED};
use coral_server_startup::{Application, Card, CardKernels, Files};
use coral_test_plans::deepseek4::Tiny;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::PlanRole;
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::start::check_placement;
use coral_server_device_h100::{CUBLASLT, CUDA_RUNTIME};
use coral_test_plans::v4_slice::{cut, one_card, stand_ins, SliceForm, CLASSES, SLICE};
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use std::path::{Path, PathBuf};
use target::{
    experiment, experiment_on_one, faults, one_of_four, one_of_four_config, one_of_four_long, GPUS,
    LONG, SHORT,
};

mod sizes;
mod target;

/// The flag of a start for tests.
const FLAG: &str = "--unverified-test-build";

/// A directory of this test's own, with the checkpoint's `config.json` and its pin, and with the
/// vendor's lists, which name no file.
fn made(name: &str) -> PathBuf {
    made_with(name, &Tiny::of(128).in_floats())
}

/// The same with the configuration `config`.
fn made_with(name: &str, config: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("coral-v4-start-{name}-{}", std::process::id()));
    for list in [
        "kernels/cuda/closure-files",
        "kernels/cublaslt/library-files",
    ] {
        let at = dir.join(list);
        std::fs::create_dir_all(at.parent().expect("a folder")).expect("the folder");
        std::fs::write(at, "").expect("a list");
    }
    std::fs::write(dir.join("config.json"), config).expect("the configuration");
    let digest = (H100.card.root.file_digest)(config.as_bytes());
    std::fs::write(
        dir.join(PINS),
        coral_server_command::pins_text([("config.json", digest)]),
    )
    .expect("the pins");
    dir
}

/// What the start of `target` in `dir` prints, with `more` words, where the host has 1 TiB of
/// memory whatever this machine has. It is refused, as each one here is.
fn start(target: &Application, dir: &Path, more: &[&str]) -> String {
    let target = &Application {
        card: Card {
            host_memory: || Some(1 << 40),
            ..target.card
        },
        ..*target
    };
    let at = dir.display().to_string();
    let mut words = vec!["serve", target.name, &at, "127.0.0.1:0", FLAG];
    // Only a target on several GPUs has the last two.
    let several = target.config.world.devices > 1;
    let options = [
        "--kernels",
        "--objects",
        "--cuda",
        "--lt-root",
        "--nccl",
        "--tuner",
    ];
    for option in &options[..if several { 6 } else { 4 }] {
        words.extend([*option, &at]);
    }
    words.extend(more);
    let (args, mut out) = (
        words.into_iter().map(str::to_string).collect::<Vec<_>>(),
        vec![],
    );
    let code = run(&args, &[target], &mut out).expect("the output is written");
    let said = String::from_utf8_lossy(&out).into_owned();
    assert_eq!(code, REFUSED, "{said}");
    said
}

/// The refusal that a start ended with.
fn lacks(said: &str) -> &str {
    let last = said.lines().last().expect("a line");
    last.split_once("refused: ")
        .unwrap_or_else(|| panic!("no refusal: {said}"))
        .1
}

/// [`experiment_on_one`] on a host that has the vendor's lists alone. The stand-ins have no
/// manifest, and a start reads each file that its target names before it looks for the kernels that
/// no file brings.
fn without_files() -> Application {
    let whole = experiment_on_one();
    let kernels = CardKernels {
        manifests: Files::CommittedList(""),
        ..whole.card.kernels
    };
    Application {
        card: Card {
            kernels,
            groups: Vec::leak(vec![CUDA_RUNTIME, CUBLASLT]),
            ..whole.card
        },
        ..whole
    }
}

/// **On one GPU the start gets as far as the kernels' files**: the plans are built, laid into the
/// card's memory and compared with the host's, and every kernel that they launch is missing. The
/// refusal names each.
#[test]
fn on_one_gpu_every_kernel_is_missing_and_nothing_before_it() {
    let dir = made("one");
    let said = start(&without_files(), &dir, &["--pages", "64"]);
    let lacks = lacks(&said);
    println!("{said}\nV4 LACKS, one GPU: {lacks}");
    assert!(
        lacks.starts_with("kernels that the plans launch and no file brings ("),
        "{said}"
    );
    let named: Vec<&str> = lacks.split("; ").collect();
    println!("V4 LACKS, one GPU: {} kernels", named.len());
    for one in &named {
        println!("LACKS | {one}");
    }
    // Every launch is known by a stand-in's name, and three plans of a step were built.
    assert!(
        named.iter().all(|n| n.contains("stand-in "))
            && !lacks.contains("no kernel of the target's table"),
        "{lacks}"
    );
    assert!(said.contains("plans for 1 GPUs"), "{said}");
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **On four GPUs it ends in the plan builder**: no operator says how they share it.
#[test]
fn on_four_gpus_the_builder_names_what_no_line_splits() {
    let dir = made("four");
    let gpus: Vec<String> = (0..GPUS).map(|g| g.to_string()).collect();
    let said = start(
        &experiment(),
        &dir,
        &["--pages", "64", "--gpus", &gpus.join(",")],
    );
    println!("V4 LACKS, four GPUs: {}", lacks(&said));
    assert!(lacks(&said).starts_with("plan builder: "), "{said}");
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **With the card's own kernels in place of the stand-ins** the builder names the first step that
/// none of them takes. This is the line that goes further with each contract of V4's that comes in.
#[test]
fn with_the_cards_own_kernels_the_builder_names_the_first_step_that_none_takes() {
    fn own() -> KernelCatalogWire {
        KernelCatalogWire {
            batch_buckets: vec![BatchBucketListWire {
                devices: 1,
                buckets: CLASSES.to_vec(),
            }],
            ..(H100.catalog)()
        }
    }
    let dir = made("own");
    let said = start(
        &Application {
            catalog: own,
            ..experiment_on_one()
        },
        &dir,
        &["--pages", "64"],
    );
    println!("V4 LACKS, the card's own kernels: {}", lacks(&said));
    assert!(lacks(&said).starts_with("plan builder: "), "{said}");
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **One GPU's part of four** is a model that the graph takes, with one GPU's widths and three
/// stores of pages; and its start names the first step that no contract of the H100 takes.
#[test]
fn one_gpus_part_of_four_starts_as_far_as_its_contracts_go() {
    let text = one_of_four_config().expect("the published file");
    let model = SHORT
        .read(coral_test_plans::config(&text).expect("JSON"))
        .expect("the model");
    let words = |id: &str| -> Vec<_> {
        model
            .graph
            .ops
            .iter()
            .filter(|r| r.id == id)
            .map(|r| r.attributes.clone())
            .collect()
    };
    println!("PART attention {:?}", words("coral/attend-blocks"));
    println!(
        "PART experts {:?}; choices {:?}",
        words("coral/rounded-experts-and-product"),
        words("coral/choice-of-parts")
    );
    let blocks: Vec<_> = words("coral/attend-blocks")
        .iter()
        .map(|w| (w[0], w[5], w[6]))
        .collect();
    assert_eq!(blocks, [(16, 0, 0), (16, 4, 0), (16, 128, 0)]);
    let experts: Vec<_> = words("coral/rounded-experts-and-product")
        .iter()
        .map(|w| (w[0], w[9], w[10]))
        .collect();
    assert_eq!(experts, [(256, 0, 64)]);
    assert!(words("coral/choice-of-parts").is_empty());
    assert_eq!(
        model
            .stores
            .iter()
            .map(|s| s.steps_read)
            .collect::<Vec<_>>(),
        [None, Some(128), Some(128)]
    );
    assert_eq!(faults(), [], "each contract of the list has entries");
    let dir = made_with("part", &text);
    let said = start(&one_of_four(), &dir, &["--pages", "64"]);
    println!("V4 LACKS, one GPU's part of four: {}", lacks(&said));
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **With texts as long as the server's the part has the index**, for the layer whose entries stand
/// for 4 words alone, and still three stores of pages. A start of it names the first step that no
/// contract takes.
#[test]
fn the_part_with_the_index_starts_as_far_as_its_contracts_go() {
    let text = one_of_four_config().expect("the published file");
    let model = LONG
        .read(coral_test_plans::config(&text).expect("JSON"))
        .expect("the model");
    let words = |id: &str| -> Vec<_> {
        model
            .graph
            .ops
            .iter()
            .filter(|r| r.id == id)
            .map(|r| r.attributes.clone())
            .collect()
    };
    println!(
        "PART with the index: choices {:?}",
        words("coral/choice-of-parts")
    );
    let blocks: Vec<_> = words("coral/attend-blocks")
        .iter()
        .map(|w| (w[0], w[5], w[6]))
        .collect();
    assert_eq!(blocks, [(16, 0, 0), (16, 4, 512), (16, 128, 0)]);
    assert_eq!(words("coral/choice-of-parts").len(), 1);
    assert_eq!(
        model
            .stores
            .iter()
            .map(|s| s.steps_read)
            .collect::<Vec<_>>(),
        [None, Some(128), Some(128)]
    );
    let dir = made_with("part-index", &text);
    let said = start(&one_of_four_long(), &dir, &[]);
    println!(
        "V4 LACKS, one GPU's part of four with the index: {}",
        lacks(&said)
    );
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **`coral pin` makes the two tables of angles** beside the checkpoint, a row for each of the 512
/// words that the tiny model's file allows, and pins them with the other files. A start reads those
/// pins.
#[test]
fn the_tables_of_angles_are_made_and_pinned() {
    let (dir, target) = (made("pin"), experiment());
    std::fs::remove_file(dir.join(PINS)).expect("the pins go");
    let args = ["pin", target.name, &dir.display().to_string()].map(str::to_string);
    let mut out = vec![];
    let code = run(&args, &[&target], &mut out).expect("the output is written");
    println!("coral pin: {}", String::from_utf8_lossy(&out));
    assert_eq!(code, coral_server_command::CLEAN);
    let pins = std::fs::read_to_string(dir.join(PINS)).expect("the pins");
    assert!(
        pins.contains("  config.json") && pins.contains("  rope.safetensors"),
        "{pins}"
    );
    let file = std::fs::read(dir.join("rope.safetensors")).expect("the tables");
    let head = String::from_utf8_lossy(&file[8..600.min(file.len())]).into_owned();
    // 32 of the tiny model's numbers are turned: 16 cosines and 16 sines, four bytes each.
    for name in ["rope.angles.window", "rope.angles.entries"] {
        assert!(
            head.contains(&format!(r#""{name}":{{"dtype":"F32","shape":[512,32],"#)),
            "{head}"
        );
    }
    assert!(file.len() > 2 * 512 * 32 * 4, "{}", file.len());
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **It is never served**: without the flag of a start for tests the same command is refused before
/// a file is read, by the rows of what stands in.
#[test]
fn without_the_flag_it_is_refused() {
    let dir = made("flag");
    let at = dir.display().to_string();
    let args = ["serve", "h100-deepseek4-experiment", &at, "127.0.0.1:0"].map(str::to_string);
    let mut out = vec![];
    assert_eq!(
        run(&args, &[&experiment()], &mut out).expect("the output is written"),
        REFUSED
    );
    let said = String::from_utf8_lossy(&out);
    assert!(
        said.contains("stand-ins for kernels: no code is behind them")
            && !said.contains("plans for"),
        "{said}"
    );
    std::fs::remove_dir_all(dir).expect("the folder goes");
}

/// **What a record's own values take of a card, by the real builder at the published widths**: the
/// memory of the plans of 512 and of 2,048 rows less that of 32, a row. Two layers have what all
/// have, since a layer's buffers are free for the next. In 32-bit floats, where the card has 16
/// bits and codes, so more than there; without the index, which this graph has not, and without
/// what a kernel of the card takes for itself.
#[test]
fn the_values_of_a_record_take_less_than_a_megabyte_a_row() {
    let model = SLICE
        .read(coral_test_plans::config(&cut(SliceForm::Floats).expect("the file")).expect("JSON"));
    let (model, at) = (model.expect("the model"), one_card());
    let bytes = |steps: u64| {
        let class = vec![BatchBucketWire {
            requests: 32,
            tokens: steps,
        }];
        let mut kernels = stand_ins(&at);
        kernels.batch_buckets = vec![BatchBucketListWire {
            devices: 1,
            buckets: class.clone(),
        }];
        kernels
            .entries
            .iter_mut()
            .for_each(|e| e.covers.buckets.clone_from(&class));
        let plans = plans_on_gpus(&model, &Parallelism::ONE, &kernels, &at)
            .unwrap_or_else(|e| panic!("{steps} rows: {e:?}"));
        let load = plans
            .plans
            .iter()
            .position(|p| p.role == PlanRole::Load)
            .expect("a load plan");
        let sizing: Vec<i64> = plans.deployment.plans[load]
            .frame
            .params
            .iter()
            .map(|(least, _)| *least)
            .collect();
        let memory =
            check_placement(&plans, &sizing, at.devices[0], u64::MAX).expect("the buffers' places");
        println!("MEMORY {steps} rows: {}", memory.report.join(" | "));
        memory.bytes
    };
    let [few, some, many] = [32, 512, 2_048].map(bytes);
    let each = [(some - few) / 480, (many - some) / 1_536];
    println!("V4 LACKS nothing here: a row of a record takes {each:?} bytes");
    assert!(
        each.iter().all(|n| (100_000..1_000_000).contains(n)),
        "{each:?}"
    );
}
