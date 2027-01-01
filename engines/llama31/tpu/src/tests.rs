//! Whole starts of the target on a host without a TPU, up to the opening of the mesh, and its plan
//! of eight ranks with merged units.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
use super::*;
use crate::plans::program_of;
use coral_kernel_tpu::launch_digests::LAUNCH_DIGESTS;
use coral_kernel_tpu::programs::{digest_for, question_of, PROGRAM_DIGESTS, V5E};
use coral_model_llama31::Llama31;
use coral_plan_schema::data::ContractWire;
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::planned::{BufferContent, CopyPages, Placement, PlanPurpose, PlannedDeployment};
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_server_startup::{Card, LoadedSession, NoSession, Root};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io::Error;
use std::path::{Path, PathBuf};

const FLAG: &str = "--unverified-test-build";
const LLAMA: &[u8] = include_bytes!("../../../../std/models/configs/llama31_8b.config.json");
const GEMMA: &[u8] = include_bytes!("../../../../std/models/configs/gemma3_27b.config.json");

const CARD_OF_TESTS: Card = tpu().card;

/// The target as it is, its checked startup too, but that it finds the mesh without looking and has
/// 1 TiB of host memory whatever this machine has.
const NO_MESH: Application = Application {
    card: Card {
        gpus: || Ok(coral_server_startup::Listed { own: 1, all: 1 }),
        host_memory: || Some(1 << 40),
        ..CARD_OF_TESTS
    },
    ..tpu()
};

/// A new directory of the test's own.
fn dir(name: &str) -> Result<PathBuf, Error> {
    let d = std::env::temp_dir().join(format!("coral-llama-tpu-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

/// What `coral serve` prints for the checkpoint in `root`, whose configuration is `config`, beside
/// a small weight file with a wrong pin. The target's files are looked for under `files`, in the
/// folders that `tools/tpubuild` makes.
fn serve(
    target: &Application,
    root: &Path,
    config: &[u8],
    files: &Path,
    more: &[&str],
) -> Result<String, Error> {
    std::fs::write(root.join("config.json"), config)?;
    std::fs::write(root.join("w.safetensors"), [0; 16])?;
    let pins = coral_server_command::pins_text([
        ("config.json", (CARD_OF_TESTS.root.file_digest)(config)),
        ("w.safetensors", [0; 32]),
    ]);
    std::fs::write(root.join(coral_server_command::PINS), pins)?;
    let [at, files, objects] =
        [root, files, &files.join("objects")].map(|p| p.display().to_string());
    let mut words = vec!["serve", target.name, &at, "127.0.0.1:0"];
    for (option, path) in [
        ("--kernels", &files),
        ("--objects", &objects),
        ("--programs", &files),
        ("--libtpu", &files),
    ] {
        words.extend([option, path]);
    }
    words.extend(more);
    let args: Vec<String> = words.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    coral_server_command::run(&args, &[target], &mut out)?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// A folder of programs for every name of the table: made-up texts, and manifests and lists that
/// fit them.
fn programs(at: &Path) -> Result<(), Error> {
    let hash = |bytes: &[u8]| coral_server_command::hex(&(CARD_OF_TESTS.root.sha256)(bytes));
    for folder in ["manifests", "objects", "programs"] {
        std::fs::create_dir_all(at.join(folder))?;
    }
    let mut list = String::new();
    for (name, _) in CARD_OF_TESTS.kernels.digests {
        let (text, program) = (format!("text of {name}"), format!("program of {name}"));
        let (of_text, of_program) = (hash(text.as_bytes()), hash(program.as_bytes()));
        std::fs::write(
            at.join(format!("manifests/{name}.manifest")),
            format!("{of_text} {of_program}\n{{\n \"mesh\": \"v5e-8\",\n \"temporary_bytes\": 1,\n \"code_bytes\": 1,\n}}\n"),
        )?;
        std::fs::write(at.join(format!("objects/{name}.mlir")), text)?;
        std::fs::write(at.join(format!("programs/{of_program}.pjrt")), program)?;
        list += &format!("programs/{of_program}.pjrt {of_program}\n");
    }
    std::fs::write(at.join("program-files"), list)?;
    std::fs::write(at.join("libtpu.so"), "a library")?;
    std::fs::write(
        at.join("libtpu-files"),
        format!("libtpu.so {}\n", hash(b"a library")),
    )
}

/// **It has what a served target has**: a pin that somebody filled in, a plan with a rank for each
/// chip of its card, and nothing in the place of a verified piece.
#[test]
fn it_has_what_a_served_target_has() {
    assert_ne!(pins::KERNEL_MANIFESTS, [0; 32], "the pin is a placeholder");
    // The target is frozen: its programs are one build of the texts of an earlier emitter, which is
    // not in this tree.
    let pin: String = (pins::KERNEL_MANIFESTS.iter().map(|b| format!("{b:02x}"))).collect();
    let frozen = "ec7333234504e20980063f1a72629a120041a9c04670d1672f16a389e25d5e98";
    assert_eq!(pin, frozen);
    assert_eq!(Tpu::STAND_INS, &[] as &[&str]);
    let target = tpu();
    let world = target.config.world;
    assert_eq!(world.ranks, world.devices * target.card.most_ranks);
}

/// **Another model's checkpoint is refused by its kind.** Control: Llama's own gets past that, to
/// the first missing file (the test below).
#[test]
fn a_checkpoint_of_another_model_is_refused_by_its_kind() -> Result<(), Error> {
    let root = dir("kinds")?;
    let said = serve(&NO_MESH, &root, GEMMA, &root, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let why = "config.json describes a model of the kind `gemma3`, and `coral serve tpu` serves Llama 3.1\n";
    assert!(
        said.ends_with(&format!("coral serve tpu: refused: {why}")),
        "{said}"
    );
    Ok(())
}

/// **Without programs it is refused by their names**: with no folder of manifests by its path, and
/// with an empty one by each kernel that the plans launch.
#[test]
fn without_programs_it_is_refused_by_their_names() -> Result<(), Error> {
    let root = dir("programs")?;
    let none = serve(&NO_MESH, &root, LLAMA, &root.join("none"), &[FLAG])?;
    assert!(
        none.contains("refused: ") && none.contains("none/manifests: "),
        "{none}"
    );
    programs(&root)?;
    // The library has other models' programs too, whose absence is no fault here: this one is of a
    // merged unit of Llama.
    let one = merged_program()?;
    std::fs::remove_file(root.join(format!("manifests/{one}.manifest")))?;
    let lacks = serve(&NO_MESH, &root, LLAMA, &root, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let why = "refused: kernels that the plans launch and no file brings (1): ";
    assert!(
        lacks.contains(&format!("{why}{one}: its object was left out")),
        "{lacks}"
    );
    Ok(())
}

/// Another set of programs than those of the folder.
struct OtherPrograms;

impl coral_server_device_tpu::PinsPrograms for OtherPrograms {
    const KIND: coral_server_device_tpu::MeshKind = coral_server_device_tpu::MeshKind::V5e;
    const KERNEL_MANIFESTS: [u8; 32] = [0xab; 32];
}

/// **Programs with another digest than the pinned one are refused before the mesh is opened**, by
/// the checked startup and by the group's name. Every file is there and fits the others, so nothing
/// else refuses it. The library's group is looked at after this one.
#[test]
fn programs_of_another_digest_are_refused_by_their_group() -> Result<(), Error> {
    const OTHER: Application = Application {
        card: Card {
            root: card::<OtherPrograms>().root,
            ..NO_MESH.card
        },
        ..NO_MESH
    };
    let root = dir("digest")?;
    programs(&root)?;
    let said = serve(&OTHER, &root, LLAMA, &root, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve tpu: refused: the TPU did not open: ")
            && last.contains("kernel manifests"),
        "{said}"
    );
    // By both digests: the pin of this model's programs, and that of the set given.
    let pin = format!("the pin is {}; ", "ab".repeat(32));
    assert!(
        last.contains("not the pinned one, but another model's or another build"),
        "{said}"
    );
    assert!(
        last.contains(&pin) && last.contains("the files given have the digest "),
        "{said}"
    );
    Ok(())
}

/// **A start whose programs need more of a chip than the plans leave is refused before the mesh is
/// opened**, with the fullest chip and what it lacks. One manifest here says that its program has
/// 16 GB of values inside itself. Control: with a byte in each the start goes on past that sum and
/// says it.
#[test]
fn programs_that_need_more_than_a_chip_has_are_refused() -> Result<(), Error> {
    let root = dir("inside")?;
    programs(&root)?;
    let said = serve(&NO_MESH, &root, LLAMA, &root, &[FLAG])?;
    assert!(said.contains("beside the plans a chip needs "), "{said}");
    assert!(!said.contains("do not fit on one chip"), "{said}");
    let (name, _) = CARD_OF_TESTS.kernels.digests[0];
    let one = root.join(format!("manifests/{name}.manifest"));
    let text = std::fs::read_to_string(&one)?;
    let more = "\"temporary_bytes\": 16000000000,";
    std::fs::write(&one, text.replace("\"temporary_bytes\": 1,", more))?;
    let said = serve(&NO_MESH, &root, LLAMA, &root, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.contains("refused: the plans do not fit on one chip: chip ")
            && last.ends_with("which the programs' code and inner values and the library need"),
        "{last}"
    );
    Ok(())
}

/// What the session is started with, as the mesh's root is given it.
fn opens(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let names: Vec<&str> = config.files.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "kernel manifests",
            "code objects",
            "compiled programs",
            "TPU runtime"
        ]
    );
    assert_eq!(config.devices, [0], "the mesh is one device");
    assert_eq!(session.max_request_tokens, 8_192, "64 pages of 128 tokens");
    assert_eq!(
        (session.request_slots, session.max_submissions_in_flight),
        (32, 1)
    );
    assert_eq!(session.stores.len(), 1);
    assert_eq!(
        (session.stores[0].units, session.stores[0].cells_per_unit),
        (2_048, 128)
    );
    Err(NoSession::Stopped)
}

/// **The longest request is 8,192 tokens, by the kernels' own block table**, and the root gets the
/// four groups of files. `opens` holds the numbers; that the start got there is the last line's
/// word.
#[test]
fn a_request_has_at_most_8192_tokens() -> Result<(), Error> {
    let to_the_root = Application {
        card: Card {
            root: Root {
                open: opens,
                ..CARD_OF_TESTS.root
            },
            ..NO_MESH.card
        },
        ..NO_MESH
    };
    let root = dir("longest")?;
    programs(&root)?;
    let said = serve(&to_the_root, &root, LLAMA, &root, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    assert!(
        said.ends_with("the devices did not come to rest: the TPU stopped as it opened\n"),
        "{said}"
    );
    Ok(())
}

/// The plans of `target` as a start gets them, on a host that has the mesh.
fn plans_of(target: Application) -> Result<PlannedDeployment, String> {
    let found = Application {
        card: Card {
            gpus: NO_MESH.card.gpus,
            ..target.card
        },
        ..target
    };
    let options = coral_server_startup::Options::default();
    let (_, plans) = found.sizing(LLAMA, &options, None)?.sized(&[])?;
    Ok(plans)
}

/// What a start counts that the host holds of the load of `plans` beside the checkpoint's files.
fn held_by(plans: &PlannedDeployment) -> Result<u64, String> {
    let load = &plans.deployment.plans[plans.uses.load_plan as usize];
    let most: Vec<i64> = load.frame.params.iter().map(|p| p.1).collect();
    let holds = CARD_OF_TESTS
        .load_holds
        .ok_or("the card says what it holds")?;
    coral_server_startup::load_held(&plans.deployment, &plans.uses, &most, &[1], holds)
}

/// **What a start asks of the host's memory, by the real plans** of both kinds of chip: the
/// checkpoint's 16.1 GB and what the device and the server hold beside them. It is over the highest
/// that a start with early sending was seen to have, 26.4 GB, and under a whole
/// second copy of the weights beside the files.
#[test]
fn a_start_asks_the_host_for_what_it_holds_at_once() -> Result<(), String> {
    let files = 16_100_000_000;
    for target in [tpu(), tpu_v6e()] {
        let name = target.name;
        let held = held_by(&plans_of(target)?)?;
        println!(
            "{name}: held beside the files {held}, together some {}",
            files + held
        );
        assert!((26_400_000_000..39_800_000_000).contains(&(files + held)));
    }
    Ok(())
}

/// **A long weight of which the load leaves bytes out is refused**, since the device would keep it
/// on the host and no sum counts that. Planted: the longest weight has 256 bytes more than its
/// uploads bring. Control: the test above, with the same plans.
#[test]
fn a_long_weight_that_the_load_does_not_bring_whole_is_refused() -> Result<(), String> {
    let mut plans = plans_of(tpu_v6e())?;
    let load = plans.uses.load_plan as usize;
    let frame = &mut plans.deployment.plans[load].frame;
    let weights = plans.uses.plans[load]
        .buffers
        .iter()
        .filter(|b| matches!(b.holds, BufferContent::Weight));
    let allocs = weights.map(|b| frame.buffers[b.buffer.0 as usize].alloc as usize);
    let longest = allocs
        .max_by_key(|a| frame.allocs[*a].tiles[0].constant)
        .ok_or("a weight")?;
    let tile = &mut frame.allocs[longest].tiles[0].constant;
    let brought = *tile;
    *tile += 256;
    let why = held_by(&plans).err().unwrap_or_default();
    let says = format!(
        "the load brings {brought} of the {} bytes of an array of weights",
        brought + 256
    );
    println!("REFUSED {why}");
    assert!(why.contains(&says), "{why}");
    Ok(())
}

/// **A start takes exactly the pages that its programs are made for**, and refuses fewer and more
/// before a file is read: without that a server of fewer would get to its first launch. Control:
/// the same number, said aloud, goes on to the first missing file.
#[test]
fn another_number_of_pages_than_the_programs_is_refused() -> Result<(), Error> {
    let root = dir("pages")?;
    let of = |pages: &str| {
        serve(
            &NO_MESH,
            &root,
            LLAMA,
            &root.join("none"),
            &["--pages", pages, FLAG],
        )
    };
    let (fewer, right) = (of("1024")?, of("2048")?);
    std::fs::remove_dir_all(&root)?;
    assert!(
        fewer.contains("refused: ")
            && fewer.contains("made for a pool of 2048 pages")
            && !fewer.contains("none/manifests"),
        "{fewer}"
    );
    assert!(right.contains("none/manifests: "), "{right}");
    let (m, kernels) = read().map_err(Error::other)?;
    for other in [vec![4_096], vec![2_047], vec![], vec![2_048, 2_048]] {
        let why = plans::<Tpu>(&m, &kernels, &at(other.clone())).err();
        assert!(
            why.is_some_and(|w| w.contains("take no other")),
            "{other:?}"
        );
    }
    Ok(())
}

fn at(pages: Vec<u64>) -> Placement {
    Placement {
        device_kind: "tpu:v5e:8".into(),
        backend: "tpu:v5e".into(),
        devices: vec![1; PARTS],
        rows_per_page: 128,
        pages,
        slots: 32,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    }
}

/// The model, and the kernels of the target.
fn read() -> Result<(TokenModel, KernelCatalogWire), String> {
    let source = read_config(LLAMA).map_err(|e| format!("{e:?}"))?;
    let m = Llama31.read(source).map_err(|e| format!("{e:?}"))?;
    Ok((m, (NO_MESH.catalog)()))
}

/// The plans that a start of the target makes.
fn planned() -> Result<PlannedDeployment, String> {
    let source = read_config(LLAMA).map_err(|e| format!("{e:?}"))?;
    let (m, kernels) = read()?;
    (NO_MESH.plans)(
        source,
        &m,
        &kernels,
        &at(vec![Tpu::PAGES]),
        &CopyPages::default(),
    )
}

/// The merged plans with the programs that `program_of` gives.
fn with_programs(program_of: ProgramOf<'_>) -> Result<Plans, String> {
    let (m, kernels) = read()?;
    merged_plans::<Tpu>(&m, &kernels, &at(vec![Tpu::PAGES]), program_of)
}

/// The name of the program of one merged unit that the plans launch.
fn merged_program() -> Result<&'static str, Error> {
    let p = planned().map_err(Error::other)?;
    let launched: BTreeSet<String> = p
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .map(|l| coral_server_command::hex(&l.digest))
        .collect();
    let mut rows = PROGRAM_DIGESTS
        .iter()
        .filter(|(_, digest)| launched.contains(*digest));
    rows.next()
        .map(|(name, _)| *name)
        .ok_or_else(|| Error::other("no merged program is launched"))
}

/// **The plan has eight ranks on one device, and every merged unit has its program in the mesh's
/// table.** Each kernel in it is one over all ranks. That the one which no unit was merged with has
/// a text is asked in `tests/plans/tests/merged_mesh.rs`. The pages are those of the uncut target,
/// and it takes no other number.
#[test]
fn the_plan_has_eight_ranks_on_one_device_and_a_program_for_each_unit() -> Result<(), String> {
    let world = NO_MESH.config.world;
    assert_eq!((world.devices, world.ranks), (1, 8));
    assert_eq!(world.max_pages, Some(2_048));
    let p = planned()?;
    assert_eq!(
        p.deployment.devices.len(),
        3,
        "a host, the mesh, the host that reads"
    );
    let steps = p
        .uses
        .plans
        .iter()
        .filter(|p| matches!(p.purpose, PlanPurpose::Steps(_)));
    assert_eq!(steps.count(), Tpu::STEPS.len());
    let own = p.origins.iter().flatten();
    let merged: Vec<_> = own.clone().filter_map(|o| o.join.as_ref()).collect();
    let parts = merged.iter().flat_map(|j| &j.parts).map(|p| &p.origin);
    let alone = own.filter(|o| o.join.is_none());
    let kernels: Vec<_> = parts.chain(alone).collect();
    let launched = |c: &ContractWire| c.events[0].launches[0].digest.clone();
    let of = p.deployment.contracts.iter().zip(&p.origins);
    let single = of.filter(|(_, o)| o.as_ref().is_some_and(|o| o.join.is_none()));
    let mut texts = 0;
    for (c, o) in single {
        let hex: String = launched(c).iter().map(|b| format!("{b:02x}")).collect();
        let row = LAUNCH_DIGESTS.iter().find(|(_, digest)| *digest == hex);
        assert!(row.is_some(), "{o:?}: no program with {hex}");
        texts += 1;
    }
    println!(
        "{} merged units and {texts} kernels alone, of {} kernels",
        merged.len(),
        kernels.len()
    );
    // A layer is a unit in each of the two steps, and the embedding with the first store is one
    // too.
    assert_eq!((merged.len(), texts), (66, 1));
    assert!(kernels.len() > 1_000, "{} kernels", kernels.len());
    let other = kernels.iter().find(|o| !o.name.starts_with("all_"));
    assert_eq!(
        other.map(|o| &o.name),
        None,
        "a kernel that is not over all ranks"
    );
    Ok(())
}

/// **A unit for which the mesh's table has no program ends the start**: with one of its six rows
/// taken out there is no plan, and no unit is left unmerged in its place.
#[test]
fn a_merged_unit_without_a_program_gives_no_plan() -> Result<(), String> {
    let asked = RefCell::new(BTreeSet::new());
    with_programs(&|unit, buffers| {
        asked.borrow_mut().insert(question_of(unit, buffers)?);
        program_of::<Tpu>(unit, buffers)
    })?;
    let asked = asked.into_inner();
    assert_eq!(asked.len(), 6);
    let out = asked.last().ok_or("no unit was asked for")?;
    let without = |unit: &JoinOriginWire, buffers| {
        let question = question_of(unit, buffers)?;
        (question != *out)
            .then(|| digest_for(V5E, &question))
            .flatten()
    };
    let why = with_programs(&without).err();
    assert!(why.is_some_and(|w| w.contains("the merge of units: Unknown")));
    Ok(())
}

/// **The target on v6e chips is asked for its programs by its own name**, and its pool holds a full
/// step of long requests because each takes its pages one by one: 256 with 6,000 tokens need 25
/// pages each. With eight at once each would hold 32.
#[test]
fn the_target_on_v6e_is_asked_for_its_programs_and_holds_a_full_step() -> Result<(), Error> {
    let v6e = Application {
        card: NO_MESH.card,
        ..tpu_v6e()
    };
    let root = dir("v6e")?;
    let said = serve(&v6e, &root, LLAMA, &root.join("none"), &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    assert!(said.contains("coral serve tpu-v6e: refused: "), "{said}");
    assert!(!said.contains("stand-in"), "{said}");
    let policy = TpuV6e::policy();
    assert_eq!(policy.pages_at_once(), 1);
    // Its numbers are said at each start, and the largest step beside writers is one that it has.
    assert_eq!(policy.describe(), [
        "prompts of at most 1536 unread tokens are read first, and who has waited for 2000 ms goes before all",
        "a prompt is cut behind any of its tokens, so that it fills the step",
        "while more than 4 requests write, a step that reads has at most 1024 rows",
        "a running request takes one page at a time",
    ]);
    assert!(policy.has_greedy_twins());
    let sizes = |rows| TpuV6e::STEPS.iter().any(|s| s.tokens == u64::from(rows));
    assert!(policy.most_beside_answers(5).is_some_and(sizes));
    let prompt = 6_000_u64.div_ceil(TpuV6e::PAGE_ROWS);
    let held = |at_once: u64| TpuV6e::REQUESTS * (prompt + at_once);
    assert!(held(1) <= TpuV6e::PAGES && TpuV6e::PAGES < held(8));
    Ok(())
}
