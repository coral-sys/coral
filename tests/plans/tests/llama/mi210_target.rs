//! The MI210 target before verified startup (`coral_llama31_mi210`), over the real Llama 3.1 8B
//! plans: the device memory and one place per kept buffer, and the files it reads. What verified
//! startup refuses is in tests/fake-driver/tests/open_mi210_refused.rs. Each refusal has its wrong
//! input.
use coral_planner_lm::plan::frame::Home;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_server_command::{
    hex, run, run_without_flag, HashOf, NotServed, ServeTarget, Options, Pinned, OpenedServer, Say,
    TableFile, REFUSED,
};
use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_test_plans::libraries::LmRule;
use coral_graph_ir::plugin::list::Named;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::data::{DeploymentWire, LaunchWire, RegisteredSpecWire};
use coral_plan_schema::ids::UnitIxWire;
use coral_plan_schema::open::{HostCopyQueue, OpenedWith, OtherOperator};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::steps::lines;
use coral_plan_schema::token_step::TokenModel;
use coral_server_startup::files::named_files;
use coral_server_startup::{Application, Card, Takes};
use coral_test_plans::start::check_placement;
use coral_server_device_mi210::CARD;
use coral_llama31_mi210::{MI210, MI210_TWO};
use coral_test_plans::llama::{pages, placement, EIGHT_B};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

/// The target's own plans on `gpus` GPUs, one or two.
fn plans(gpus: u64) -> Result<&'static Plans, String> {
    static ONE: LazyLock<Result<Plans, String>> = LazyLock::new(|| own_plans(1));
    static TWO: LazyLock<Result<Plans, String>> = LazyLock::new(|| own_plans(2));
    if gpus == 1 { &ONE } else { &TWO }
        .as_ref()
        .map_err(Clone::clone)
}

fn own_plans(gpus: u64) -> Result<Plans, String> {
    let source = coral_test_plans::config(EIGHT_B)?;
    let model = MI210
        .model
        .read(source.clone())
        .map_err(|e| format!("{e:?}"))?;
    built_once(source, &model, &(MI210.catalog)(), &placement(gpus))
}

/// The pool's pages on `gpus` GPUs, the three counts of a record at zero, and the slots.
fn sizing(gpus: u64) -> [i64; 5] {
    [pages(gpus).into(), 0, 0, 0, 32]
}

/// The boot takes these numbers from the load plan, whose parameters have one value each: they are
/// the served ones, for which the memory is counted.
#[test]
fn the_load_plan_says_the_sizes_that_the_memory_is_counted_for() {
    for gpus in [1, 2] {
        let built = plans(gpus).expect("the plans");
        let load = built
            .plans
            .iter()
            .position(|p| p.role == PlanRole::Load)
            .expect("a load plan");
        let params = &built.deployment.plans[load].frame.params;
        assert!(
            params.iter().all(|(least, most)| least == most),
            "{gpus} GPUs: {params:?}"
        );
        assert_eq!(
            params.iter().map(|(least, _)| *least).collect::<Vec<_>>(),
            sizing(gpus),
            "{gpus} GPUs"
        );
    }
}

/// Bytes a GPU gives the plans: under the MI210's 64 GiB.
const LIMIT: u64 = 66_000_000_000;

#[test]
fn the_real_plans_fit_each_gpu_and_keep_every_buffer_in_one_place() {
    for (gpus, dev) in [(1, 1), (2, 1), (2, 2)] {
        let p = check_placement(plans(gpus).expect("the plans"), &sizing(gpus), dev, LIMIT)
            .expect("placed");
        println!("{gpus} GPUs, device {dev}: {:#?}", p.report);
        // The total holds the whole pool, so one byte less is refused.
        assert!(
            p.bytes > 8_000_000_000,
            "the pool and the weights are counted"
        );
        let short = check_placement(
            plans(gpus).expect("the plans"),
            &sizing(gpus),
            dev,
            p.bytes - 1,
        );
        assert!(short
            .expect_err("one byte short")
            .contains(&format!("need {} bytes", p.bytes)));
    }
}

/// The server reads the code objects that the plans launch, on any GPU, and no other of the kernel
/// table: less than half of it. Control: an object is read when only the last GPU launches it, and
/// not when none does.
#[test]
fn the_objects_of_the_real_plans_are_a_part_of_the_kernel_table() {
    let table = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/mi210/kernels/gfx90a/manifests"
    ));
    let manifests = named_files(table, ".manifest").expect("the table");
    let all = manifests.len();
    assert_eq!(
        MI210.card.kernels.digests, CARD.kernels.digests,
        "the application's table is the card's"
    );
    for gpus in [1, 2] {
        let mut plan = plans(gpus).expect("the plans").deployment.clone();
        let objects = CARD.kernels.objects_of(&plan, &manifests);
        println!(
            "{gpus} GPUs: {} objects of {all} manifests: {objects:?}",
            objects.len()
        );
        assert!(2 * objects.len() < all, "{gpus} GPUs");
        let object = objects.first().expect("an object").clone();
        let entry = object.strip_suffix(".hsaco").expect("its name");
        let (_, digest) = LAUNCH_DIGESTS
            .iter()
            .find(|(e, _)| *e == entry)
            .expect("its launch digest");
        let mut drop_on = |gpu: &dyn Fn(u64) -> bool| {
            for e in plan.contracts.iter_mut().flat_map(|c| &mut c.events) {
                e.launches
                    .retain(|l| hex(&l.digest) != *digest || !gpu(l.device));
            }
            CARD.kernels.objects_of(&plan, &manifests).contains(&object)
        };
        assert!(
            drop_on(&|gpu| gpu != gpus),
            "{gpus} GPUs: {object}, which GPU {gpus} alone launches"
        );
        assert!(
            !drop_on(&|_| true),
            "{gpus} GPUs: {object}, which none launches"
        );
    }
}

/// A copy of `p`.
fn copy(p: &Plans) -> Plans {
    let copy = |o: &PlanOut| PlanOut {
        role: o.role.clone(),
        kernels: o.kernels.clone(),
        homes: o.homes.clone(),
        staged: o.staged.clone(),
        has_pick_table: o.has_pick_table,
        draft_tokens: o.draft_tokens,
        takes_prompts: o.takes_prompts,
    };
    Plans {
        deployment: p.deployment.clone(),
        origins: p.origins.clone(),
        plans: p.plans.iter().map(copy).collect(),
        stores: p.stores.clone(),
        store_of: p.store_of.clone(),
        unstated: p.unstated.clone(),
        regions: p.regions.clone(),
        work: p.work,
    }
}

/// `p` with two layers of the pool swapped in its first plan.
fn two_layers_swapped(p: &Plans) -> Plans {
    let mut wrong = copy(p);
    let homes = &mut wrong.plans[0].homes;
    let layers: Vec<usize> = (0..homes.len())
        .filter(|i| matches!(homes[*i].1, Home::Pool(_)))
        .collect();
    let (a, b) = (homes[layers[0]].2, homes[layers[1]].2);
    (homes[layers[0]].2, homes[layers[1]].2) = (b, a);
    wrong
}

#[test]
fn a_plan_that_puts_a_pool_layer_elsewhere_is_refused() {
    let wrong = two_layers_swapped(plans(1).expect("the plans"));
    let why =
        check_placement(&wrong, &sizing(1), 1, LIMIT).expect_err("two layers swapped in one plan");
    assert!(
        why.contains("persistent buffers at another place") && why.contains("Pool("),
        "{why}"
    );
}

/// The block table goes by the name that the plans write it under, whatever that is: plans that
/// call it `blocks` keep it in one place, and one that puts it elsewhere is refused by that name.
#[test]
fn a_block_table_of_another_name_is_held_to_one_place_too() {
    let mut p = copy(plans(1).expect("the plans"));
    let mut renamed = 0;
    for plan in &mut p.plans {
        if let PlanRole::Update { table, .. } = &mut plan.role {
            *table = "blocks".into();
        }
        for (_, home, _) in plan
            .homes
            .iter_mut()
            .filter(|x| x.1 == Home::Shared("table".into()))
        {
            *home = Home::Shared("blocks".into());
            renamed += 1;
        }
    }
    assert!(renamed > 1, "the plans keep a block table");
    p.stores[0].table = "blocks".into();
    check_placement(&p, &sizing(1), 1, LIMIT).expect("one place in every plan");
    let homes = p.plans.iter_mut().map(|plan| &mut plan.homes);
    let homes = homes
        .filter(|h| h.iter().any(|x| matches!(x.1, Home::Pool(_))))
        .last()
        .expect("a plan with a pool");
    let layer = homes
        .iter()
        .find(|x| matches!(x.1, Home::Pool(_)))
        .expect("a layer")
        .2;
    homes
        .iter_mut()
        .find(|x| x.1 == Home::Shared("blocks".into()))
        .expect("its block table")
        .2 = layer;
    let why = check_placement(&p, &sizing(1), 1, LIMIT)
        .expect_err("the block table elsewhere in one plan");
    assert!(
        why.contains("persistent buffers at another place") && why.contains("blocks"),
        "{why}"
    );
}

/// `coral serve` reads the ids of our decode rules from their sources when it is built
/// (`PREMISES.rules`). For the two rules that a library serves, the ids that their types register
/// are among them, and the MI210 names the one that its library has.
#[test]
fn the_lock_knows_the_decode_rules_by_their_registered_ids() {
    let (tokens, blocks) = (
        <LmRule as Named>::id_exec(),
        <coral_test_plans::block::Rounds as Named>::id_exec(),
    );
    assert!([tokens, blocks]
        .iter()
        .all(|id| coral_server_command::PREMISES.rules.contains(id)));
    assert_eq!(MI210.rules(), [tokens]);
}

/// The MI210's target, with its plans built once a process, and 1 TiB of host memory whatever this
/// machine has.
const ONCE: Application = Application {
    card: Card {
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        ..CARD
    },
    plans: |source, m, kernels, at, copies| built_once(source, m, kernels, at)?.planned(copies),
    ..MI210
};

/// The same on two GPUs.
const ONCE_ON_TWO: Application = Application {
    config: MI210_TWO.config,
    policy: MI210_TWO.policy,
    ..ONCE
};

/// What a target builds its plans from: its model's `config.json`, the form of the prompts, and
/// where the plans run.
type BuiltFrom = String;
type BuiltOnce = Arc<OnceLock<Result<Plans, String>>>;

/// **The target's own plans, built once a process** for each model, number of GPUs and number of
/// pages: a start changes nothing in them, and to build them is most of its time. The kernels are
/// not in the key, as they are the target's one catalog in every start.
fn built_once(
    source: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    static BUILT: LazyLock<Mutex<BTreeMap<BuiltFrom, BuiltOnce>>> = LazyLock::new(Mutex::default);
    let from = format!("{source:?} {:?} {at:?}", model.prompt);
    let plans = Arc::clone(
        BUILT
            .lock()
            .expect("no test panics here")
            .entry(from)
            .or_default(),
    );
    plans
        .get_or_init(|| coral_llama31_mi210::plans(source, model, catalog, at))
        .as_ref()
        .map(copy)
        .map_err(Clone::clone)
}

/// The MI210 target on a host without a GPU: all of it but the look for the GPU and verified
/// startup. As in the command's own list (`ByGpus`, `cli/src/by_gpus.rs`), one name stands for the
/// application on one GPU and the one on two: `--gpus` picks, and the options are those of two.
struct NoGpu;

impl ServeTarget for NoGpu {
    fn name(&self) -> &'static str {
        MI210.name()
    }
    fn stand_ins(&self) -> &'static [&'static str] {
        MI210.stand_ins()
    }
    fn rules(&self) -> Vec<&'static str> {
        MI210_TWO.rules()
    }
    fn options(&self) -> Vec<&'static str> {
        MI210_TWO.options()
    }
    fn switches(&self) -> Vec<String> {
        MI210_TWO.switches()
    }
    fn find_device(&self, _: &Options<'_>, _: &mut Say<'_>) -> Result<(), String> {
        Ok(())
    }
    fn sha256(&self) -> HashOf {
        MI210.sha256()
    }
    fn file_digest(&self) -> HashOf {
        MI210.file_digest()
    }
    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String> {
        MI210.tables(dir)
    }
    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        let two = options
            .get("--gpus")
            .is_some_and(|list| list.split(',').count() == 2);
        let target: &Application = if two { &ONCE_ON_TWO } else { &ONCE };
        let setup = target.prepared(checkpoint, options, say)?;
        // The session and the batcher are told the target's depth. The host feeds each token, so
        // the serving loop has one batch in flight, and a start with more is refused
        // (coral-server-startup, `lacking.rs`).
        assert_eq!(
            (
                setup.session.max_submissions_in_flight,
                setup.batching.depth
            ),
            (1, 1)
        );
        // The length of a stretch is an option of the start; how far a later text looks for a kept
        // state is not.
        let recurrent_states = setup.batching.states_kept;
        assert_eq!(
            (
                recurrent_states.lookback,
                recurrent_states.max_pages_searched
            ),
            (256, 768),
            "how a served model's texts keep their states"
        );
        Err("every file was read".into())
    }
}

/// The flag that starts a server for tests.
const FLAG: &str = "--unverified-test-build";

/// `coral` with the words `args`, on `NoGpu`: its exit code, and what it printed. Without the flag
/// it is what a build that takes none does.
fn coral(args: &[&str]) -> (i32, String) {
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let mut out = Vec::new();
    let run = if args.iter().any(|a| a == FLAG) {
        run
    } else {
        run_without_flag
    };
    let code = run(&args, &[&NoGpu], &mut out).expect("written");
    (code, String::from_utf8(out).expect("text"))
}

/// The target from the command line on: `coral pin` makes the real rotary table and pins the
/// published config.json; `coral serve` prints its banner, builds the plans, reports their
/// placement and refuses the first file that is not there by its path.
#[test]
fn the_target_reads_the_model_and_refuses_a_missing_file_by_its_path() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mi210-target-boot");
    let (model, none) = (dir.join("model"), dir.join("none"));
    for d in [&model, &none] {
        std::fs::create_dir_all(d).expect("a directory");
    }
    std::fs::write(model.join("config.json"), coral_test_plans::llama::EIGHT_B).expect("written");
    let at = |d: &Path| d.to_str().expect("a path of text").to_string();
    let (pinned, listed) = coral(&["pin", "mi210", &at(&model)]);
    // The line that says the form, and one for each of the two files.
    assert_eq!((pinned, listed.lines().count()), (0, 3), "{listed}");
    let kernels = KERNELS;
    let (model, none) = (at(&model), at(&none));
    let (code, said) = coral(&[
        "serve",
        "mi210",
        &model,
        "127.0.0.1:8000",
        FLAG,
        "--kernels",
        kernels,
        "--objects",
        &none,
        "--rocm",
        &none,
        "--lt-root",
        &none,
    ]);
    println!("{said}");
    assert_eq!(code, REFUSED);
    assert!(said.starts_with("UNVERIFIED TEST BUILD: nothing served is verified\n"));
    assert!(
        said.contains("0 at another place"),
        "the placement is reported"
    );
    // The first file of the ROCm closure's list.
    let list =
        std::fs::read_to_string(Path::new(kernels).join("rocm/closure-files")).expect("the list");
    let first = list.split_once(' ').expect("a file line").0;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve mi210: refused: ")
            && last.contains(&format!("{none}/{first}")),
        "{last}"
    );
}

/// The files that the list `list` of the kernel table names, each a line of text, under `root`.
fn write_fake_files(list: &str, root: &Path) {
    let list = Path::new(KERNELS).join(list);
    for line in std::fs::read_to_string(list).expect("the list").lines() {
        let file = root.join(line.split_once(' ').expect("a file line").0);
        std::fs::create_dir_all(file.parent().expect("a directory")).expect("made");
        std::fs::write(file, "a stand-in\n").expect("written");
    }
}

/// A file in `dir` for the object of each kernel of the table, as a build of the kernels leaves
/// them.
fn stand_in_objects(dir: &Path) {
    for m in named_files(&Path::new(KERNELS).join("gfx90a/manifests"), ".manifest")
        .expect("the manifests")
    {
        let object = m.name.replace(".manifest", ".hsaco");
        std::fs::write(dir.join(object), "a stand-in\n").expect("written");
    }
}

/// **The words that `with-server.sh` starts a server with**, for the GPUs `gpus` and serve's own
/// options `more`: the script itself runs, on a program that prints them in the binary's place.
fn started_with(model: &str, gpus: &str, more: &[&str]) -> Vec<String> {
    let scripts = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../hardware/live-server"
    ));
    let log = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mi210-serve-line/log");
    let ended = std::process::Command::new(scripts.join("with-server.sh"))
        .args([
            "--binary",
            scripts
                .join("says-its-words.sh")
                .to_str()
                .expect("a path of text"),
        ])
        .args([
            "--recording",
            "--commit",
            "none",
            "--target",
            "mi210",
            "--checkpoint",
            model,
            "--gpus",
            gpus,
        ])
        .args([
            "--at",
            "127.0.0.1:9",
            "--log",
            log.to_str().expect("a path of text"),
        ])
        .args(more)
        .args(["--", "true"])
        .output()
        .expect("the script runs");
    assert_eq!(
        ended.status.code(),
        Some(69),
        "the program answers nobody: {}",
        String::from_utf8_lossy(&ended.stderr)
    );
    // The script's own first line says that this is no served binary.
    let log = std::fs::read_to_string(&log).expect("its log");
    log.lines().skip(1).map(str::to_string).collect()
}

/// **The command line that `with-server.sh` writes is one that the server takes**, for one GPU and
/// for two, with every option of the target that may stand beside the others: it reads every file,
/// and stops only where verified startup would begin. A wrong list of GPUs, two GPUs without the
/// collective library, an option that is none, a page more than the pool can have and a kernel
/// object that is not there are refused by name.
#[test]
fn the_live_scripts_command_line_is_taken_and_a_wrong_one_is_refused_by_name() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mi210-serve-line");
    for d in ["model", "objects"] {
        std::fs::create_dir_all(dir.join(d)).expect("a directory");
    }
    // Two of the 32 layers: the command line is the same, and the plans are built in less time.
    let config = coral_test_plans::llama::EIGHT_B
        .replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":2");
    assert_ne!(config, coral_test_plans::llama::EIGHT_B);
    std::fs::write(dir.join("model/config.json"), config).expect("written");
    write_fake_files("rocm/closure-files", &dir.join("rocm"));
    write_fake_files("hipblaslt/library-files", &dir.join("lt"));
    stand_in_objects(&dir.join("objects"));
    for library in ["librccl.so.1", "coral_tuner.so"] {
        std::fs::write(dir.join(library), "a stand-in\n").expect("written");
    }
    let at = |p: &str| dir.join(p).to_str().expect("a path of text").to_string();
    let model = at("model");
    assert_eq!(coral(&["pin", "mi210", &model]).0, 0);
    let kernels = KERNELS;
    let [objects, rocm, lt, rccl, tuner] =
        ["objects", "rocm", "lt", "librccl.so.1", "coral_tuner.so"].map(at);
    let files = [
        ("--kernels", kernels),
        ("--objects", &objects),
        ("--rocm", &rocm),
        ("--lt-root", &lt),
        ("--rccl", &rccl),
        ("--tuner", &tuner),
    ];
    // Every option that a start takes beside the others, with its word, but the GPUs, which the
    // script gives first, and `without`.
    let all = |without: &[&str]| -> Vec<&str> {
        let words = MI210_TWO
            .takes_together()
            .into_iter()
            .filter(|(name, _)| *name != "--gpus" && !without.contains(name))
            .flat_map(|(name, takes)| {
                let file = || {
                    files
                        .iter()
                        .find(|(of, _)| *of == name)
                        .unwrap_or_else(|| panic!("no file for {name}"))
                        .1
                };
                [
                    name,
                    if let Takes::Word(w) = takes {
                        w
                    } else {
                        file()
                    },
                ]
            });
        [FLAG].into_iter().chain(words).collect()
    };
    let (one, two) = (all(&["--rccl", "--tuner"]), all(&[]));
    let serve = |gpus: &str, more: &[&str]| {
        let words = started_with(&model, gpus, more);
        assert_eq!(
            words[..6],
            ["serve", "mi210", &model, "127.0.0.1:9", "--gpus", gpus]
        );
        let (code, said) = coral(&words.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(code, REFUSED, "{said}");
        let last = said.lines().last().unwrap_or_default().to_string();
        (
            last.strip_prefix("coral serve mi210: refused: ")
                .expect("a refusal")
                .to_string(),
            said,
        )
    };

    for (gpus, more, plans, rows, rule) in [
        (
            "0",
            &one[..],
            "plans for 1 GPUs, 1025 pages",
            &["mi210: GPU 0:"][..],
            "prompts are read in the order of arrival; from 28 answers on a step has at most 768 tokens\n",
        ),
        (
            "0,1",
            &two,
            "plans for 2 GPUs, 1025 pages",
            &["mi210: GPU 0:", "mi210: GPU 1:"],
            "prompts are read in the order of arrival; a step has more than 2432 tokens only while at least 4400 prompt tokens wait\nwho waits for a request slot: the one with the most of its prompt in the cache or the host's memory gets it first, equals by arrival; one with less may be passed until it has waited 300 s or resumes its answer\n",
        ),
    ] {
        let (why, said) = serve(gpus, more);
        assert_eq!(why, "every file was read", "--gpus {gpus}: {said}");
        assert!(said.contains(plans), "--gpus {gpus}: {said}");
        let placed: Vec<&str> = said
            .lines()
            .filter(|l| l.starts_with("mi210: GPU "))
            .collect();
        assert_eq!(placed, rows, "one line a GPU, rank 0's first");
        assert_eq!(
            said.contains("collective library 2"),
            gpus != "0",
            "--gpus {gpus}: {said}"
        );
        assert!(said.contains(rule), "--gpus {gpus}: {said}");
    }

    // Without --pages the pool has the most, the count that the plans of these tests have, and one
    // page more is refused.
    for (gpus, more, n) in [
        ("0", &one[..], u64::from(pages(1))),
        ("0,1", &two, u64::from(pages(2))),
    ] {
        let of = |pages: Option<u64>| {
            let rest: Vec<String> = more.iter().map(|w| w.to_string()).collect();
            let i = rest
                .iter()
                .position(|w| w == "--pages")
                .expect("the option");
            let given = pages
                .map(|n| vec!["--pages".to_string(), n.to_string()])
                .unwrap_or_default();
            [&rest[..i], &given, &rest[i + 2..]].concat()
        };
        let ask = |pages| {
            serve(
                gpus,
                &of(pages).iter().map(String::as_str).collect::<Vec<_>>(),
            )
        };
        let (why, said) = ask(None);
        assert_eq!(why, "every file was read", "--gpus {gpus}: {said}");
        assert!(
            said.contains(&format!(" GPUs, {n} pages of 16 rows")),
            "--gpus {gpus}: {said}"
        );
        assert_eq!(ask(Some(n + 1)).0, format!("--pages {}: 1 to {n}", n + 1));
    }

    // One object of the plans is not there. Of two kernels with one launch digest the other is
    // enough; without both, the first is named, before a weight is read.
    let gone = |entry: &str| {
        std::fs::remove_file(dir.join(format!("objects/{entry}.hsaco"))).expect("it was there");
        serve("0", &one).0
    };
    let (gather, same_code) = ("embed_gather_bf16", "head_rows_bf16");
    assert_eq!(gone(same_code), "every file was read");
    let why = format!(
        "{gather}: a list names it, and {gather}.hsaco is not in the directory of --objects"
    );
    assert_eq!(
        gone(gather),
        format!("kernels that the plans launch and no file brings (1): {why}")
    );

    let words = "ordinals with commas between, such as 0,1";
    for (gpus, more, want) in [
        (
            "0,0",
            &two[..],
            "--gpus 0,0: a GPU is there twice".to_string(),
        ),
        ("0,", &two, format!("--gpus 0,: {words}")),
        ("0 1", &two, format!("--gpus 0 1: {words}")),
        ("gpu0", &two, format!("--gpus gpu0: {words}")),
        ("0,1", &one, "--rccl <path> is needed".to_string()),
    ] {
        assert_eq!(serve(gpus, more).0, want);
    }
    let (why, _) = serve("0", &[&one[..], &["--gpu", "1"]].concat());
    assert!(
        why.starts_with("unknown option `--gpu`; options: ["),
        "{why}"
    );
}
/// The step plans of `p`, each by its place among all plans, and its line.
fn steps(p: &Plans, d: &DeploymentWire) -> Vec<(usize, String)> {
    let size = |r: &PlanRole| {
        if let PlanRole::Serving(c) = r {
            Some((c.requests, c.tokens))
        } else {
            None
        }
    };
    let sizes: Vec<_> = p.plans.iter().map(|p| size(&p.role)).collect();
    let at = (0..)
        .zip(&sizes)
        .filter(|(_, s)| s.is_some())
        .map(|(q, _)| q);
    let lines = lines(d, &sizes, MI210.sha256()).expect("a size for each captured plan");
    at.zip(lines.into_iter().map(|l| l.line)).collect()
}

/// A change of a deployment.
type Edit<'a> = &'a dyn Fn(&mut DeploymentWire);

/// **Each thing that a captured graph is made of is in the line**: another value of any of them in
/// one plan changes the line of that plan, and no other; in a contract, the lines of the plans that
/// run it.
#[test]
fn whatever_a_captured_graph_is_made_of_is_in_the_line_of_its_plan() {
    let built = plans(1).expect("the plans");
    let now = steps(built, &built.deployment);
    let q = now[3].0;
    let changed = |edit: Edit<'_>| -> Vec<usize> {
        let mut d = built.deployment.clone();
        edit(&mut d);
        now.iter()
            .zip(steps(built, &d))
            .filter(|((_, was), (_, is))| was != is)
            .map(|((q, _), _)| *q)
            .collect()
    };
    let of_the_plan: [(&str, Edit<'_>); 6] = [
        ("captured", &|d| d.plans[q].captured = None),
        ("streams", &|d| d.plans[q].streams += 1),
        ("a unit's stream", &|d| d.plans[q].units[5].stream.0 += 1),
        ("a unit's waits", &|d| {
            d.plans[q].units[5].waits.push(UnitIxWire(3))
        }),
        ("the frame", &|d| d.plans[q].frame.buffers[5].first += 1),
        ("the units' order", &|d| d.plans[q].units.swap(5, 6)),
    ];
    for (what, edit) in of_the_plan {
        assert_eq!(changed(edit), [q], "{what}");
    }
    let contracts = |q: usize| -> BTreeSet<usize> {
        built.deployment.plans[q]
            .units
            .iter()
            .map(|u| usize::try_from(u.contract.0).expect("a number"))
            .collect()
    };
    let on_a_gpu = |c: &usize| {
        built.deployment.contracts[*c]
            .events
            .iter()
            .any(|e| e.launches.iter().any(|l| l.device >= 1))
    };
    let c = contracts(q)
        .into_iter()
        .find(on_a_gpu)
        .expect("a contract that runs on the GPU");
    let run_it: Vec<usize> = now
        .iter()
        .map(|(q, _)| *q)
        .filter(|q| contracts(*q).contains(&c))
        .collect();
    fn launch(d: &mut DeploymentWire, c: usize) -> &mut LaunchWire {
        let mut of = d.contracts[c]
            .events
            .iter_mut()
            .flat_map(|e| &mut e.launches);
        of.find(|l| l.device >= 1).expect("its launch")
    }
    let of_the_contract: [(&str, Edit<'_>); 5] = [
        ("an event's predecessors", &|d| {
            d.contracts[c].events[0].preds.push(0)
        }),
        ("a launch's code", &|d| launch(d, c).digest[31] ^= 1),
        ("a launch's device", &|d| launch(d, c).device += 1),
        ("a launch's arguments", &|d| drop(launch(d, c).args.pop())),
        ("a launch's communicator", &|d| launch(d, c).comm = Some(0)),
    ];
    for (what, edit) in of_the_contract {
        assert_eq!(changed(edit), run_it, "{what}");
    }
}

/// The files that a start of `coral serve mi210` reads, each there, as stand-ins but for the
/// kernels' lists. `small` is the model with two of its 32 layers.
struct Files(PathBuf);

/// They are made and both models pinned once a process (`coral pin` is slow): no start writes any
/// of them.
static FILES: LazyLock<Files> = LazyLock::new(|| Files::new("mi210-replays"));

impl Files {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        for d in ["model", "small", "objects"] {
            std::fs::create_dir_all(dir.join(d)).expect("a directory");
        }
        let whole = coral_test_plans::llama::EIGHT_B;
        std::fs::write(dir.join("model/config.json"), whole).expect("written");
        let small = whole.replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":2");
        std::fs::write(dir.join("small/config.json"), small).expect("written");
        write_fake_files("rocm/closure-files", &dir.join("rocm"));
        write_fake_files("hipblaslt/library-files", &dir.join("lt"));
        stand_in_objects(&dir.join("objects"));
        for file in ["librccl.so.1", "coral_tuner.so"] {
            std::fs::write(dir.join(file), "a stand-in\n").expect("written");
        }
        let files = Files(dir);
        for model in ["model", "small"] {
            assert_eq!(coral(&["pin", "mi210", &files.path_of(model)]).0, 0);
        }
        files
    }

    fn path_of(&self, p: &str) -> String {
        self.0.join(p).to_str().expect("a path of text").to_string()
    }

    /// Why `coral serve` refuses `model` on `gpus` GPUs with the options `more`, and all that it
    /// printed.
    fn serve(&self, model: &str, gpus: usize, more: &[&str]) -> (String, String) {
        let kernels = KERNELS;
        let [model, objects, rocm, lt, rccl, tuner] = [
            model,
            "objects",
            "rocm",
            "lt",
            "librccl.so.1",
            "coral_tuner.so",
        ]
        .map(|p| self.path_of(p));
        let files = [
            "--kernels",
            kernels,
            "--objects",
            &objects,
            "--rocm",
            &rocm,
            "--lt-root",
            &lt,
        ];
        let group = ["--gpus", "0,1", "--rccl", &rccl, "--tuner", &tuner];
        let group = if gpus == 1 { &[][..] } else { &group };
        let words = [
            &["serve", "mi210", &model, "127.0.0.1:9"],
            &files[..],
            group,
            more,
        ]
        .concat();
        let (code, said) = coral(&words);
        assert_eq!(code, REFUSED, "{said}");
        let last = said.lines().last().unwrap_or_default().to_string();
        (
            last.strip_prefix("coral serve mi210: refused: ")
                .expect("a refusal")
                .to_string(),
            said,
        )
    }
}

/// The committed kernels tree.
const KERNELS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/mi210/kernels"
);

/// What a start says that got past every check before verified startup.
const READ: &str = "every file was read";

/// **A build that has the flag's feature does not start without the flag**, though no row is open:
/// it is a build for tests, whoever asked for the feature, and it says so before it looks at
/// anything. Any server that is built beside this test is one.
#[test]
fn a_build_with_the_flag_does_not_start_without_it() {
    let args: Vec<String> = ["serve", "mi210", "/nowhere", "127.0.0.1:9"]
        .map(str::to_string)
        .to_vec();
    let mut out = Vec::new();
    assert_eq!(run(&args, &[&NoGpu], &mut out).expect("written"), REFUSED);
    let said = String::from_utf8(out).expect("text");
    let why = "0 stand-ins, 0 open proof items, built for tests with --cfg feature=\"unverified-test-build\"";
    let end = format!("{FLAG} serves with it for tests and lists them");
    assert_eq!(
        said,
        format!("coral serve mi210: refused: this build is not verified ({why}); {end}\n")
    );
}

/// **A start without the flag asks for no list of plans**: with the served pages, with another
/// number of them, and with a model of two layers it reads every file and comes to verified
/// startup, which holds each contract of the plans against what its kernel declares
/// (`tests/served/declared_kernels.rs`).
fn any_plans_reach_the_startup_checks(gpus: usize) {
    for (model, more) in [
        ("model", &[][..]),
        ("model", &["--pages", "1025"]),
        ("small", &[]),
    ] {
        let (why, said) = FILES.serve(model, gpus, more);
        assert_eq!(why, READ, "{said}");
        assert!(
            !said.contains("for tests"),
            "the build without the flag names it: {said}"
        );
    }
}

#[test]
fn one_gpu_reaches_the_startup_checks_with_any_plans() {
    any_plans_reach_the_startup_checks(1);
}

#[test]
fn two_gpus_reach_the_startup_checks_with_any_plans() {
    any_plans_reach_the_startup_checks(2);
}

/// **The operators that a start names as not the model's, for Llama's real plans on the MI210**:
/// none on one GPU, whose operators are all the model's. On two, the split brings the slice and the
/// concatenation, each said to be exact, and the model's matmul and attention with other numbers,
/// each said to have no stated error bound. One line a id lists all its rows.
#[test]
fn llama_on_the_mi210_names_the_operators_that_are_not_the_models() {
    for gpus in [1, 2] {
        let d = &plans(gpus).expect("the plans").deployment;
        let row = |op: u64| &d.policy.ops[op as usize];
        // The plan's graph has the model's nodes.
        let models: Vec<_> = d.reference_graph.nodes.iter().map(|n| row(n.op)).collect();
        let id_in_model = |id: &str| models.iter().any(|m| m.id == id);
        assert!(id_in_model("coral/attention") && !id_in_model("coral/slice"));
        let other = |o: &RegisteredSpecWire| OtherOperator {
            id: o.id.clone(),
            words: o.attributes.clone(),
            id_in_model: id_in_model(&o.id),
        };
        let others: Vec<_> = d
            .policy
            .ops
            .iter()
            .filter(|o| !models.contains(o))
            .map(other)
            .collect();
        let lines = |other_operators| {
            MI210.opened_lines(OpenedWith {
                model: [0; 32],
                weights: vec![],
                files: vec![],
                devices: vec![0],
                other_operators,
                copies: HostCopyQueue::Unused,
            })
        };
        let plain = lines(vec![]).len();
        let said = lines(others.clone()).split_off(plain);
        let count = |id: &str, words: &str| {
            let line = said
                .iter()
                .find(|l| l.starts_with(&format!("{id}: {words}: [")));
            line.map_or(0, |l| l.matches('[').count())
        };
        let rows = |id: &str| others.iter().filter(|o| o.id == id).count();
        let known = [
            ("coral/slice", "not the model's operator, cuts a value for the GPUs of a split, exactly"),
            ("coral/concat", "not the model's operator, joins the parts of a split value, exactly"),
            ("coral/matmul", "the model's operator with other numbers, and nothing states how wide its error bound is"),
            (
                "coral/attention",
                "the model's operator with other numbers, and nothing states how wide its error bound is",
            ),
        ];
        for (id, words) in known {
            assert_eq!(
                (count(id, words), rows(id) > 0),
                (rows(id), gpus == 2),
                "{gpus} GPUs, {id}: {said:#?}"
            );
        }
        // Operators are named, not places: the sum that joins two halves is the operator of the
        // model's own residual sums.
        assert!(
            id_in_model("coral/add") && rows("coral/add") == 0,
            "{gpus} GPUs"
        );
        let ids: BTreeSet<_> = others.iter().map(|o| &o.id).collect();
        assert_eq!(said.len(), ids.len(), "a line an id: {said:#?}");
    }
}
