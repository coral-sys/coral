//! **The texts of V4's claimed form, from the target's own plans**: the three programs that a start
//! of all 43 layers asks for. Each is held to the digest that the kernel library's table has for it
//! and what it takes and gives to the vendor's row ([`the_texts_of_all_layers`]). With
//! `CORAL_MESH_TEXTS` set, that folder gets what `std/devices/tpu-vendor/make_wires.py` writes the
//! mesh's table from:
//! - `texts/<digest>.mlir`, each text by its SHA-256;
//! - `names`, a line `<program> <digest>`;
//! - `programs`, a line `<program> <what it takes and gives>`;
//! - `rows`, a line `<program> <digest> <question>` for each program of a merged unit: the question
//!   is what a start asks the table by.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[allow(dead_code, reason = "the walk asks more of it")]
#[path = "support/v4_arrays.rs"]
mod v4_arrays;
#[path = "../support/mesh_targets.rs"]
#[allow(dead_code, reason = "one target asks for its own line")]
mod mesh_targets;
use coral_device_tpu::{ProgramVendor, V6e};
use coral_device_tpu_vendor::TpuVendor;
use coral_deepseek4_tpu::{catalog, plans, MODEL, PAGES, PAGE_ROWS, PARTS, REQUESTS};
use coral_kernel_tpu::programs::{digest_for, question_of, DIGESTS};
use coral_lowering_stablehlo::calls::{pinned, Generation};
use coral_lowering_stablehlo::emit;
use coral_lowering_stablehlo::head::program_of;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{ArgWire, DeviceKindWire, LaunchWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramWire};
use coral_plan_schema::token_step::TokenFamily;
use coral_planner_lm::merge::{in_programs, merge, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::time::Instant;
use v4_arrays::{arrays, program, tables_beside};

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// The target's plans, a unit for each contract.
fn apart() -> Plans {
    // With CORAL_V4_LAYERS the first so many layers alone, for a quick look.
    let some = std::env::var("CORAL_V4_LAYERS").ok();
    let all = "\"num_hidden_layers\": 43";
    assert!(FLASH.contains(all));
    let flash = some.map(|n| {
        let few: usize = n.parse().expect("a number of layers");
        // The kinds of those layers, and of the drafter's three.
        let (front, kinds) = FLASH
            .split_once("\"compress_ratios\": [")
            .expect("the kinds");
        let (kinds, back) = kinds.split_once(']').expect("their end");
        let kinds: Vec<&str> = kinds.split(',').map(str::trim).collect();
        let kinds = [&kinds[..few], &kinds[kinds.len() - 3..]]
            .concat()
            .join(", ");
        let cut = format!("{front}\"compress_ratios\": [{kinds}]{back}");
        cut.replace(all, &format!("\"num_hidden_layers\": {few}"))
    });
    let config = coral_test_plans::config(flash.as_deref().unwrap_or(FLASH)).expect("JSON");
    let model = MODEL.read(config).unwrap_or_else(|e| panic!("{e:?}"));
    let at = Placement {
        device_kind: coral_deepseek4_tpu::KIND.target().to_owned() + ":8",
        backend: coral_deepseek4_tpu::KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    plans(&model, &catalog(), &at).unwrap_or_else(|e| panic!("{e}"))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// A program of the target: its name, the question that a start asks for it by where it is of a
/// merged unit, the digest of the text that the emitter writes for it, and what that text says that
/// it takes and gives.
#[derive(Clone)]
struct Made {
    name: String,
    question: Option<String>,
    digest: [u8; 32],
    wire: ProgramWire,
}

/// The names of those for which the table of `chips` has another digest, or none.
fn not_in_the_table(chips: &str, all: &[Made]) -> Vec<String> {
    let has = |p: &Made| match &p.question {
        Some(asked) => digest_for(chips, asked).map(|d| hex(&d)),
        None => {
            let row = DIGESTS.iter().find(|(name, _)| *name == p.name);
            row.map(|(_, digest)| digest.to_string())
        }
    };
    let wrong = all.iter().filter(|p| has(p) != Some(hex(&p.digest)));
    wrong.map(|p| p.name.clone()).collect()
}

/// Whether the vendor's table says of the program what its own text says: each argument and each
/// result with its format, its shape and its place, and which arguments are donated. A start holds
/// every launch to that row.
fn has_its_row(wire: &ProgramWire) -> bool {
    TpuVendor::<V6e>::wire_of(b"", &wire.text_sha256).as_ref() == Some(wire)
}

/// `wire` with one thing wrong, each that it has a place for: a result whose shape is turned round,
/// which has the same bytes; an argument of chip 1 that is said to lie on chip 0; a donated one
/// that is said to be only read.
fn wrong_in_one_thing(wire: &ProgramWire) -> Vec<(&'static str, ProgramWire)> {
    let turned = |shape: &[u64]| shape.iter().rev().copied().collect::<Vec<u64>>();
    let mut all = vec![];
    let is_other = |i: &usize| wire.gives[*i].array.shape != turned(&wire.gives[*i].array.shape);
    if let Some(i) = (0..wire.gives.len()).rev().find(is_other) {
        let mut wire = wire.clone();
        wire.gives[i].array.shape = turned(&wire.gives[i].array.shape);
        all.push(("shape", wire));
    }
    let on_chip_1 = ProgramPlaceWire::OnChip(1);
    if let Some(i) = wire.takes.iter().position(|t| t.array.place == on_chip_1) {
        let mut wire = wire.clone();
        wire.takes[i].array.place = ProgramPlaceWire::OnChip(0);
        all.push(("place", wire));
    }
    if let Some(i) = wire.takes.iter().position(|t| t.donated) {
        let mut wire = wire.clone();
        wire.takes[i].donated = false;
        all.push(("donation", wire));
    }
    all
}

/// **The emitter of this tree writes the three texts that the table names**, and a start opens
/// those alone. Planted: the texts of the two steps exchanged, and one digit of the head's; each is
/// named, and nothing else. The vendor's row of each program says what its text says; planted: each
/// of [`wrong_in_one_thing`], of which none may be the row.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn the_texts_of_all_layers() {
    let target = mesh_targets::target("tpu-deepseek4").expect("its line");
    assert_eq!(target.asks_this_tree(), Ok(true));
    let began = Instant::now();
    let took = |what: &str| println!("SET {:.0} s: {what}", began.elapsed().as_secs_f64());
    let to = std::env::var_os("CORAL_MESH_TEXTS").map(std::path::PathBuf::from);
    if let Some(to) = &to {
        std::fs::create_dir_all(to.join("texts")).expect("a folder");
    }
    let old = apart();
    took("the plans, a unit a contract");
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).expect("a merged unit has a launch")
    };
    let how = merge(apart(), &|_| Merging::WholeStep, &one);
    let how = how.unwrap_or_else(|e| panic!("{e:?}")).how;
    // Each merged unit under the digest of its question, which no text has.
    let digest = |unit: &_, buffers| Some(sha256(question_of(unit, buffers)?.as_bytes()));
    let now = in_programs(apart(), &|_| Merging::WholeStep, &digest);
    let now = now.unwrap_or_else(|e| panic!("{e:?}"));
    took("merged into whole steps");
    let d = &now.deployment;
    // The questions that the table has to answer, said before any text is made: they hang on the
    // plans alone, so a tree whose emitter knows less than the plans ask still says them.
    for (q, plan) in d.plans.iter().enumerate() {
        for (n, unit) in plan.units.iter().enumerate() {
            let origin = now.origins[unit.contract.0 as usize].as_ref();
            if let Some(join) = origin.and_then(|o| o.join.as_ref()) {
                let asked = question_of(join, plan.frame.buffers.len() as u64);
                let asked = asked.expect("each buffer at one place");
                println!(
                    "SET QUESTION plan {q} unit {n}: {}",
                    hex(&sha256(asked.as_bytes()))
                );
            }
        }
    }
    let (mut names, mut programs, mut rows) = (String::new(), String::new(), String::new());
    let mut made: Vec<Made> = vec![];
    for (q, out) in now.plans.iter().enumerate() {
        let PlanRole::Serving(size) = out.role else {
            continue;
        };
        // The arrays of the units before the merge, by the merged plan's own buffers.
        let mut all: BTreeMap<(u64, u64), ArrayAt> = BTreeMap::new();
        for unit in 0..old.deployment.plans[q].units.len() {
            let of = old.deployment.plans[q].units[unit].contract.0 as usize;
            let mut launches = old.deployment.contracts[of].events.iter();
            if !launches.any(|e| e.launches.iter().any(|l| program(l).is_some())) {
                continue;
            }
            let own = arrays(&old.deployment, q, unit).unwrap_or_else(|e| panic!("{e}"));
            for a in own.arrays {
                if let Some(buffer) = how[q].buffers[a.buffer.0 as usize] {
                    let a = ArrayAt { buffer, ..a };
                    let had = all.entry((buffer.0, a.offset)).or_insert_with(|| a.clone());
                    if had.array != a.array {
                        println!("SET plan {q} unit {unit}: two arrays in buffer {buffer:?}: {had:?} and {a:?}");
                    }
                }
            }
        }
        for (n, unit) in d.plans[q].units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            let mut launches = d.contracts[c].events.iter().flat_map(|e| &e.launches);
            let launch = launches.find(|l| {
                let kind = &d.devices[l.device as usize].kind;
                l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
            });
            let Some(launch) = launch else { continue };
            // Those that the unit is given: an array of another unit, which lies over a table that
            // no program is given, would hide it.
            let args = d.contracts[c].events.iter().flat_map(|e| &e.launches);
            let args = args.flat_map(|l| &l.args).filter_map(|a| match a {
                ArgWire::Ptr { buffer, offset } => Some((buffer.0, offset.linear.constant as u64)),
                _ => None,
            });
            let args: BTreeSet<(u64, u64)> = args.collect();
            let mut given: Vec<ArrayAt> =
                args.iter().filter_map(|at| all.get(at).cloned()).collect();
            if given.len() < args.len() {
                let none: Vec<_> = args.iter().filter(|at| !all.contains_key(at)).collect();
                println!(
                    "SET plan {q} unit {n}: no array at {} places: {none:?}",
                    none.len()
                );
            }
            let beside = tables_beside(&d.contracts[c], &given, size);
            given.extend(beside);
            let given = BufferArrays { arrays: given };
            let calls = pinned(Generation::V6e).with_norms_of(target.norms);
            let mesh = MeshShape { chips: 8 };
            let text = emit(d, q as u64, n as u64, &given, mesh, &calls);
            let text = text.unwrap_or_else(|e| {
                let said = format!("{e:?}");
                let of = said
                    .split("buffer: ")
                    .nth(1)
                    .and_then(|b| b.split(',').next());
                let of: Option<u64> = of.and_then(|b| b.parse().ok());
                for a in given.arrays.iter().filter(|a| Some(a.buffer.0) == of) {
                    println!("SET the array {a:?}");
                }
                for p in &d.contracts[c].inputs {
                    if p.view.cells.iter().any(|x| Some(x.buffer.0) == of) {
                        println!("SET the port {p:?}");
                    }
                }
                for (b, new) in how[q].buffers.iter().enumerate() {
                    if new.map(|b| b.0) == of {
                        println!("SET it was buffer {b}");
                    }
                }
                panic!("plan {q} unit {n}: {e:?}")
            });
            let text = String::from_utf8(text.text()).expect("a text is UTF-8");
            let of = sha256(text.as_bytes());
            let join = now.origins[c].as_ref().and_then(|o| o.join.as_ref());
            let name = match join {
                Some(_) => format!("merged_{}", &hex(&of)[..12]),
                None => program(launch).expect("a kernel's program").entry.into(),
            };
            let question = join.map(|join| {
                let asked = question_of(join, d.plans[q].frame.buffers.len() as u64);
                asked.expect("each buffer at one place")
            });
            if let Some(asked) = &question {
                writeln!(rows, "{name} {} {asked}", hex(&of)).expect("memory");
            }
            let wire = program_of(&text, of).expect("its own head");
            writeln!(names, "{name} {}", hex(&of)).expect("memory");
            writeln!(programs, "{name} {wire:?}").expect("memory");
            if let Some(to) = &to {
                let file = to.join("texts").join(format!("{}.mlir", hex(&of)));
                std::fs::write(file, &text).expect("room for a text");
            }
            let bytes = text.len();
            took(&format!(
                "{} rows: {name}, {bytes} bytes, {}",
                size.tokens,
                hex(&of)
            ));
            made.push(Made {
                name,
                question,
                digest: of,
                wire,
            });
        }
    }
    assert_eq!(
        made.len(),
        3,
        "a step, and a step with prompts and its head"
    );
    if let Some(to) = &to {
        std::fs::write(to.join("names"), names).expect("the names");
        std::fs::write(to.join("programs"), programs).expect("the programs");
        std::fs::write(to.join("rows"), rows).expect("the questions");
    }
    if std::env::var_os("CORAL_V4_LAYERS").is_some() {
        println!("SET fewer layers: no table has their texts");
        return;
    }
    let wrong = not_in_the_table(target.chips, &made);
    println!(
        "SET TABLE: {} of {} programs have the digest of their text",
        made.len() - wrong.len(),
        made.len()
    );
    let steps: Vec<usize> = (0..3).filter(|i| made[*i].question.is_some()).collect();
    let [one, two] = steps[..] else {
        panic!("two steps and a head");
    };
    let mut exchanged = made.clone();
    (exchanged[one].digest, exchanged[two].digest) = (made[two].digest, made[one].digest);
    let both = [made[one].name.clone(), made[two].name.clone()];
    let mut changed = made.clone();
    let head = (0..3)
        .find(|i| made[*i].question.is_none())
        .expect("a head");
    changed[head].digest[31] ^= 1;
    let planted = [
        not_in_the_table(target.chips, &exchanged),
        not_in_the_table(target.chips, &changed),
    ];
    println!("SET PLANTED: refused {planted:?}");
    let other_rows = made.iter().filter(|p| !has_its_row(&p.wire));
    let other_rows: Vec<&str> = other_rows.map(|p| p.name.as_str()).collect();
    println!(
        "SET ROWS: {} of {} programs take and give what the vendor's row says",
        made.len() - other_rows.len(),
        made.len()
    );
    let mut taken = vec![];
    for (i, p) in made.iter().enumerate() {
        let wrong = wrong_in_one_thing(&p.wire);
        let kinds: Vec<&str> = wrong.iter().map(|(kind, _)| *kind).collect();
        println!("SET PLANTED in the row of {}: {kinds:?}", p.name);
        // The head may have nothing of one kind; a step has each.
        if i != head {
            assert_eq!(kinds, ["shape", "place", "donation"], "{}", p.name);
        }
        let as_the_row = wrong.iter().filter(|(_, wire)| has_its_row(wire));
        taken.extend(as_the_row.map(|(kind, _)| format!("{}: {kind}", p.name)));
    }
    assert_eq!(other_rows, Vec::<&str>::new(), "another row than the text");
    assert_eq!(taken, Vec::<String>::new(), "a wrong row that is taken");
    assert_eq!(wrong, Vec::<String>::new(), "texts that no start opens");
    assert_eq!(planted, [both.to_vec(), vec![made[head].name.clone()]]);
}
