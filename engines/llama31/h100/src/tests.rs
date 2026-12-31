//! Starts of `coral serve h100` on a host without a GPU, and how the scheduler uses the target's
//! plans.
use super::*;
use coral_server_scheduling_policy::{pick, check_limits, Knobs, Req};
use coral_shared_h100::file_digest;
use coral_kernel_h100::catalog::{catalog_for, checked};
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_h100_starts::{finds_eight, in_the_tree, root, start, FLAG};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::open::{FileGroup, NamedFile};
use coral_server_worker::wire::PlanLimits;
use coral_server_startup::files::{MANIFESTS, OBJECTS};
use coral_server_startup::{Options, Takes};

mod two;

const LLAMA: &[u8] = include_bytes!("../../../../std/models/configs/llama31_8b.config.json");
const DEEPSEEK: &[u8] =
    include_bytes!("../../../../std/models/configs/deepseek_v2_lite.config.json");
/// The target itself, except that it reports eight GPUs without looking.
const NO_LOOK: Application = Application {
    card: finds_eight(CARD),
    ..H100
};

/// What `coral serve <target> <dir> <address> <more>` prints. The start must end in a refusal.
fn refused(target: &Application, dir: &str, more: &[&str]) -> std::io::Result<String> {
    let words = [&["serve", target.name, dir, "127.0.0.1:0"], more].concat();
    let args: Vec<String> = words.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    // Without the flag the command runs as in a build that does not know the flag, which is what an
    // operator has.
    let run = if more.contains(&FLAG) {
        coral_server_command::run
    } else {
        coral_server_command::run_without_flag
    };
    assert_eq!(
        run(&args, &[target], &mut out)?,
        coral_server_command::REFUSED
    );
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// **A plain start meets no stand-in**: it finds the GPU and goes on to the checkpoint, which is
/// not there. So does a start for tests, which first says what it is.
#[test]
fn a_plain_start_gets_to_the_checkpoint() -> std::io::Result<()> {
    for more in [&[][..], &[FLAG]] {
        let said = refused(&NO_LOOK, "/nowhere", more)?;
        assert!(
            said.contains("h100: the driver lists 8 H100\n")
                && said.contains("/nowhere/coral.pins"),
            "{said}"
        );
        assert_eq!(
            said.contains("UNVERIFIED TEST BUILD"),
            !more.is_empty(),
            "{said}"
        );
    }
    Ok(())
}

/// A second GPU, a GPU that is not there, and two options of the MI210 are refused by name before
/// the checkpoint is looked at.
#[test]
fn one_gpu_is_served_and_the_mi210s_options_are_not_taken() -> std::io::Result<()> {
    for (more, why) in [
        (
            ["--gpus", "0,1"],
            "refused: --gpus 0,1: the H100 target serves on one GPU",
        ),
        (
            ["--gpus", "8"],
            "refused: --gpus: there is no GPU 8: the driver lists 8, numbered from 0",
        ),
        (["--rocm", "/"], "refused: unknown option `--rocm`"),
        (["--rccl", "/"], "refused: unknown option `--rccl`"),
    ] {
        let said = refused(&NO_LOOK, "/nowhere", &[&more[..], &[FLAG]].concat())?;
        assert!(said.contains(why), "{why}: {said}");
    }
    Ok(())
}

/// **The target refuses another model's checkpoint by its kind**, here DeepSeek's, and says what it
/// serves. Control: `a_start_for_tests_gets_to_the_plans`, with Llama's own.
#[test]
fn a_checkpoint_of_another_model_is_refused_by_its_kind() -> std::io::Result<()> {
    let root = root("llama-kinds");
    let said = start(&NO_LOOK, &root, DEEPSEEK, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let why =
        "describes a model of the kind `deepseek_v2`, and `coral serve h100` serves Llama 3.1\n";
    assert!(
        said.ends_with(&format!("coral serve h100: refused: config.json {why}")),
        "{said}"
    );
    Ok(())
}

/// **The way from the command line to the plans**: with every option given, the model is read and
/// its plans are built from the H100's catalog, whose kernels compute every operator of Llama. The
/// start is refused at the first of the H100's files, since none is there.
#[test]
fn a_start_for_tests_gets_to_the_plans() -> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!("coral-llama-h100-start-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), LLAMA)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", file_digest(LLAMA))]),
    )?;
    let (at, none) = (
        root.display().to_string(),
        root.join("none").display().to_string(),
    );
    let mut words = vec![FLAG];
    for (name, takes) in H100.takes_together() {
        // The word that `takes` gives for the GPUs names two, which this target refuses.
        let word = if let Takes::Word(w) = takes { w } else { &none };
        words.extend([name, if name == "--gpus" { "0" } else { word }]);
    }
    let said = refused(&NO_LOOK, &at, &words)?;
    std::fs::remove_dir_all(&root)?;
    assert!(said.contains(" plans for 1 GPUs, "), "{said}");
    assert!(
        !said.contains("dearest fact"),
        "a plan that serves evaluates no fact on a step: {said}"
    );
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with(&format!("coral serve h100: refused: {none}/")),
        "{said}"
    );
    Ok(())
}

/// **The lists of the serving root name every kernel that Llama's plans launch**, so a start leaves
/// out none (`CardKernels::kernels_not_in`). The code objects are made up, one for each manifest.
/// Planted: with a file missing from a list, a kernel in one case and a library product in the
/// other are reported by name.
#[test]
fn the_lists_name_every_kernel_of_the_plans() -> Result<(), String> {
    let options = Options::default();
    let sizing = H100.sizing(LLAMA, &options, None)?;
    let (at, _) = sizing.placed()?;
    let (_, plans) = sizing.sized(&[])?;
    let plan = plans.deployment;
    let manifests = in_the_tree(&CARD.kernels.manifests).map_err(|e| e.to_string())?;
    let picks = CARD
        .groups
        .iter()
        .find(|g| g.name == "pick manifests")
        .ok_or("no picks")?;
    let picks = in_the_tree(&picks.files).map_err(|e| e.to_string())?;
    let lacking = |without: &str| {
        let kept = |files: &[NamedFile]| {
            files
                .iter()
                .filter(|f| f.name != without)
                .cloned()
                .collect::<Vec<_>>()
        };
        let manifests = kept(&manifests);
        let object = |name: String| NamedFile {
            name,
            bytes: vec![],
        };
        let objects = CARD
            .kernels
            .objects_of(&plan, &manifests)
            .into_iter()
            .map(object)
            .collect();
        let files = [
            (MANIFESTS, manifests),
            (OBJECTS, objects),
            ("pick manifests", kept(&picks)),
        ]
        .map(|(name, files)| FileGroup {
            name: name.into(),
            files,
        });
        CARD.kernels.kernels_not_in(&plan, &at.devices, &files)
    };
    assert_eq!(lacking(""), [""; 0]);
    for files in [&manifests, &picks] {
        // The lists have more files than one plan needs, so most of them can be missing. The first
        // one that is reported belongs to the plan.
        let one = files
            .iter()
            .map(|f| (&f.name, lacking(&f.name)))
            .find(|(_, told)| !told.is_empty());
        let (name, told) = one.ok_or("no file of the list is needed")?;
        let entry = name.trim_end_matches(".manifest");
        let left_out = told[0].contains(entry)
            && told[0].ends_with(": its object was left out: no list names it");
        assert!(told.len() == 1 && left_out, "{entry}: {told:?}");
    }
    Ok(())
}

/// **The target's classes are enough to serve**: one token of 1, of 8 and of 32 requests, and 512
/// rows for 32 requests, the only one with more rows than requests. The scheduler accepts the list.
/// A prompt goes in, and running requests take the smallest plan that has room for all of them.
/// Control: without the largest plan the list is refused, since no prompt could go in.
#[test]
fn each_step_takes_the_smallest_plan_with_room() {
    let classes = (H100.catalog)()
        .classes_on(1)
        .map(<[_]>::to_vec)
        .unwrap_or_default();
    let mut plans = vec![None];
    plans.extend(classes.iter().map(|c| {
        Some(PlanLimits {
            max_requests: c.requests,
            max_steps: c.tokens,
            takes_silent_steps: c.tokens > c.requests,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    }));
    assert_eq!(plans.len(), 5, "{classes:?}");
    let world = H100.config.world;
    let number = |n: u64| u32::try_from(n).unwrap_or(0);
    let (pages, page_rows) = (
        number(world.max_pages.unwrap_or(0)),
        number(world.page_rows),
    );
    let k = Knobs {
        chunk: 512,
        page: page_rows,
        grain: page_rows,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 4096,
        pages,
        window: None,
    };
    assert_eq!(check_limits(&plans, 32, k), Ok(()));
    assert!(check_limits(&plans[..4], 32, k).is_err());
    let running = |id: u64, row: u32| {
        Req {
            len: 5,
            taken: 5,
            ..Req::new(id, 5, 0)
        }
        .at(row)
    };
    let plan = |queue: &[Req]| pick(queue, &plans, k).map(|c| (c.plan, c.parts.len()));
    assert_eq!(plan(&[Req::new(1, 700, 0).at(0)]), Some((4, 1)), "a prompt");
    for (users, want) in [(1, 1), (2, 2), (8, 2), (9, 3), (32, 3)] {
        let queue: Vec<_> = (0..users)
            .map(|row| running(u64::from(row) + 1, row))
            .collect();
        assert_eq!(plan(&queue), Some((want, queue.len())), "{users} running");
    }
    assert_eq!(
        plan(&[running(1, 0), Req::new(2, 700, 0).at(1)]),
        Some((4, 2)),
        "one of each"
    );
}

/// **Each target has its own step sizes**: on one GPU one token of 1, of 8 and of 32 requests, and
/// 512 rows; on two GPUs one token of one request, and 512 rows.
#[test]
fn one_gpu_and_two_have_a_list_each() {
    let of = |target: &Application, gpus| {
        let all = (target.catalog)();
        assert_eq!(
            all.batch_buckets.len(),
            1,
            "one list, for its own number of GPUs"
        );
        all.classes_on(gpus)
            .unwrap_or_default()
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect::<Vec<_>>()
    };
    assert_eq!(of(&H100, 1), [(1, 1), (8, 8), (32, 32), (32, 512)]);
    assert_eq!(of(&H100_TWO, 2), [(1, 1), (32, 512)]);
}

/// **A step size for which the card has no kernel is refused by that size.** Planted: one of 4,096
/// rows after the other, twice what the products are built for.
#[test]
fn a_size_without_a_kernel_is_refused_by_its_name() -> std::io::Result<()> {
    const WIDE: [BatchBucketWire; 2] = [
        BatchBucketWire {
            requests: 1,
            tokens: 1,
        },
        BatchBucketWire {
            requests: 32,
            tokens: 4_096,
        },
    ];
    const PLANTED: Application = Application {
        catalog: || {
            catalog_for(
                1,
                checked(KernelChoice {
                    classes: &WIDE,
                    preferences: &[
                        ("fa3_prepare_varlen_w1_split", BatchBucketRange::ANY),
                        ("fa3_prepare_varlen_w1_half", BatchBucketRange::ANY),
                    ],
                }),
            )
        },
        ..NO_LOOK
    };
    let root = root("llama-wide");
    let said = start(&PLANTED, &root, LLAMA, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let last = said.lines().last().unwrap_or_default();
    for part in [
        "refused: plan builder: Select { class: 1, at: ",
        "Uncovered(",
        "tokens: 4096",
    ] {
        assert!(last.contains(part), "no {part}: {last}");
    }
    Ok(())
}
