//! **A start of V4's target without chips**: `coral serve` over made-up files, with a root that
//! notes what it is given and opens nothing. Each merged unit has the digest of no program, so what
//! a start says here is said of the plans, the sizes and the files' form.
use crate::v4_eight_stand_ins::{whole_steps, V4MeshLibrary};
use coral_deepseek4_tpu::{plans, tpu_deepseek4, MODEL, PAGES};
use coral_plan_schema::contract_form::with_digest;
use coral_plan_schema::data::{ArgWire, LinearWire, VarWire};
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_plan_schema::planned::PlannedDeployment;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire, ProgramWire,
};
use coral_plan_schema::token_step::TokenFamily;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_planner_lm::plan::{PlanRole, Plans, PARAMS};
use coral_server_startup::{
    Application, Card, CardKernels, ChipMemory, Listed, LoadedSession, NoSession, Root,
};
use coral_test_plans::read::checked;
use std::io::Error;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const TARGET: Application = tpu_deepseek4();

/// What a start gave the root, in words.
static GIVEN: Mutex<Vec<String>> = Mutex::new(vec![]);

/// The plans of the first start, which a second one of the same model takes again.
static PLANNED: Mutex<Option<PlannedDeployment>> = Mutex::new(None);

/// Prints how long `what` took, and the most memory that the process has had.
pub fn took(what: &str, since: Instant) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let most = status.lines().find(|l| l.starts_with("VmHWM"));
    println!(
        "TOOK {what}: {:.1} s, {}",
        since.elapsed().as_secs_f64(),
        most.unwrap_or("?").replace('\t', " ")
    );
}

/// A root that notes what it is given and opens nothing.
fn notes(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let stores: Vec<_> = session
        .stores
        .iter()
        .map(|s| (s.units, s.cells_per_unit))
        .collect();
    let mut given = GIVEN.lock().expect("no test failed with it");
    given.push(format!(
        "devices {:?}, load plan {}",
        config.devices, config.load_plan
    ));
    given.push(format!(
        "longest {}, slots {}, in flight {}",
        session.max_request_tokens, session.request_slots, session.max_submissions_in_flight
    ));
    given.push(format!("stores {stores:?}"));
    Err(NoSession::Stopped)
}

/// The kernels of the table of such a start: the step with a row a request, and the two programs of
/// a step with prompts. Each has a digest of one byte over and over, which no copy has.
const MADE_UP: [(&str, &str); 3] = [
    (
        "step-32",
        "7070707070707070707070707070707070707070707070707070707070707070",
    ),
    (
        "step-1024",
        "7171717171717171717171717171717171717171717171717171717171717171",
    ),
    (
        "head-1024",
        "7272727272727272727272727272727272727272727272727272727272727272",
    ),
];

/// The data of these programs, which the start reads to add up a chip's memory.
static DATA: Mutex<Vec<ProgramWire>> = Mutex::new(vec![]);

fn data_of(text: &[u8; 32]) -> Option<ProgramWire> {
    let data = DATA.lock().expect("no test failed with it");
    data.iter().find(|p| p.text_sha256 == *text).cloned()
}

/// Gives each unit that computes something a program of [`MADE_UP`], and the program its data: each
/// pointer of the launch is an array of as many bytes as its buffer has, on the chip whose rank has
/// the buffer. An array that begins inside a buffer, a table of the host's, counts nothing beside
/// the one at its beginning. Every result lies in an argument's place.
fn with_programs(made: &mut Plans) {
    let mut data = vec![];
    for (plan, out) in made.deployment.plans.iter().zip(&made.plans) {
        // The plan that loads the weights computes too, on the host, and launches copies alone.
        if !matches!(out.role, PlanRole::Serving(_)) {
            continue;
        }
        // The most of each size that the frame allows; of pages, which it does not bound, those of
        // the store: the first number, and those behind `prev`, which follows the named ones.
        let mut most: Vec<i64> = plan.frame.params.iter().map(|(_, most)| *most).collect();
        let places = [0, PARAMS.len() + 1, PARAMS.len() + 2];
        for (at, pages) in places.into_iter().zip(PAGES) {
            if let Some(n) = most.get_mut(at) {
                *n = pages as i64;
            }
        }
        let bytes = |buffer: usize| -> u64 {
            let b = &plan.frame.buffers[buffer];
            let tiles = &plan.frame.allocs[b.alloc as usize].tiles;
            let of = &tiles[b.first as usize..][..b.count as usize];
            let value = |t: &LinearWire| {
                let terms = t.terms.iter().map(|(k, v)| match v {
                    VarWire::Param(p) => k * most[p.0 as usize],
                    _ => 0,
                });
                t.constant + terms.sum::<i64>()
            };
            of.iter().map(|t| value(t) as u64).sum()
        };
        for u in &plan.units {
            let k = &mut made.deployment.contracts[u.contract.0 as usize];
            let computes = !u.binding.body_nodes.is_empty();
            let Some(launch) = k.events.first().and_then(|e| e.launches.first()) else {
                continue;
            };
            if !computes {
                continue;
            }
            let digest = [0x70 + data.len() as u8; 32];
            let takes = (0..).zip(&launch.args).filter_map(|(slot, a)| match a {
                ArgWire::Ptr { buffer, offset } => {
                    let rank = out.homes.iter().find(|(_, _, b)| b == buffer);
                    let begins = offset.linear.constant == 0 && offset.linear.terms.is_empty();
                    Some(ProgramTakesWire {
                        slot,
                        array: ProgramArrayWire {
                            element: ElementWire::U8,
                            shape: vec![if begins { bytes(buffer.0 as usize) } else { 0 }],
                            place: rank.map_or(ProgramPlaceWire::Whole, |(rank, _, _)| {
                                ProgramPlaceWire::OnChip(*rank as u32)
                            }),
                        },
                        donated: false,
                    })
                }
                _ => None,
            });
            data.push(ProgramWire {
                text_sha256: digest,
                mesh: 8,
                takes: takes.collect(),
                gives: vec![],
            });
            with_digest(k, &digest);
        }
    }
    assert_eq!(
        data.len(),
        MADE_UP.len(),
        "one program, and two with prompts"
    );
    *DATA.lock().expect("no test failed with it") = data;
}

/// What the compiler would say of a step's program: the bytes of its code, and of the values that
/// it has inside itself.
#[derive(Clone, Copy)]
pub struct Program {
    pub code: u64,
    pub inside: u64,
}

/// The files that a start reads, under `at`: a manifest for each program, a text in the place of
/// each, and lists of made-up files that fit them.
fn files_of_a_start(at: &Path, programs: [Program; 3]) -> Result<(), Error> {
    let hash = |text: &str| coral_server_command::hex(&(TARGET.card.root.sha256)(text.as_bytes()));
    let library = "a library";
    for folder in ["manifests", "objects", "programs"] {
        std::fs::create_dir_all(at.join(folder))?;
    }
    let mut list = String::new();
    for ((name, _), says) in MADE_UP.iter().zip(programs) {
        let (text, program) = (format!("text of {name}"), format!("program of {name}"));
        let (of_text, of_program) = (hash(&text), hash(&program));
        let (code, inside) = (says.code, says.inside);
        let sizes = format!("{{\n \"temporary_bytes\": {inside},\n \"code_bytes\": {code},\n}}");
        std::fs::write(
            at.join(format!("manifests/{name}.manifest")),
            format!("{of_text} {of_program}\n{sizes}\n"),
        )?;
        std::fs::write(at.join(format!("objects/{name}.mlir")), text)?;
        let built = format!("programs/{of_program}.pjrt");
        std::fs::write(at.join(&built), program)?;
        list += &format!("{built} {of_program}\n");
    }
    std::fs::write(at.join("program-files"), list)?;
    std::fs::write(at.join("libtpu.so"), library)?;
    std::fs::write(
        at.join("libtpu-files"),
        format!("libtpu.so {}\n", hash(library)),
    )
}

/// The target with the root [`notes`]. It keeps every line that says what it lacks.
const WITHOUT_CHIPS: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 1, all: 1 }),
        host_memory: || Some(1 << 40),
        root: Root {
            open: notes,
            ..TARGET.card.root
        },
        kernels: CardKernels {
            digests: &MADE_UP,
            ..TARGET.card.kernels
        },
        chips: match TARGET.card.chips {
            Some(of) => Some(ChipMemory {
                program: data_of,
                ..of
            }),
            None => None,
        },
        ..TARGET.card
    },
    plans: |_, m, kernels, at, copies| {
        if let Some(had) = PLANNED.lock().expect("no test failed with it").as_ref() {
            assert_eq!(at.pages, PAGES);
            return Ok(had.clone());
        }
        let since = Instant::now();
        let made = plans(m, kernels, at)?;
        took("the plans, a unit an operator or a contract", since);
        let since = Instant::now();
        let mut made = whole_steps(made).plans;
        with_programs(&mut made);
        took("merged", since);
        let since = Instant::now();
        let told = made.planned(copies)?;
        took("told as a start takes them", since);
        *PLANNED.lock().expect("no test failed with it") = Some(told.clone());
        Ok(told)
    },
    ..TARGET
};

/// What the plan verifier says against the plans of the first start, by the lists of the mesh. A
/// start leaves that to the root, which opens nothing here.
#[allow(dead_code, reason = "the small model's test asks the verifier itself")]
pub fn refused(config: &str) -> Option<String> {
    let source = coral_test_plans::config(config).expect("JSON");
    let model = MODEL.read(source).unwrap_or_else(|e| panic!("{e:?}"));
    let of = model_of(model.reference.data);
    let planned = PLANNED.lock().expect("no test failed with it");
    let deployment = checked(&planned.as_ref().expect("a start before").deployment);
    let since = Instant::now();
    let said = verify_plan::<V4MeshLibrary>(&of, &deployment).err();
    took("the plan verifier, both sizes", since);
    said.map(|e| format!("{e:?}"))
}

/// What a start says and what it gave the root.
pub struct Said {
    /// All that it prints.
    pub text: String,
    /// What the root was given; nothing where the start was refused before.
    pub given: Vec<String>,
}

/// Starts the target over `config`, with programs that say `programs`. One start at a time: the
/// root notes for all of them. The plans are made once for the process, so each process starts one
/// model.
pub fn start(config: &str, programs: [Program; 3]) -> Result<Said, Error> {
    static TURN: Mutex<u32> = Mutex::new(0);
    let mut turn = TURN.lock().expect("no test failed with it");
    *turn += 1;
    let name = format!("coral-v4-start-{}-{}", std::process::id(), *turn);
    let root = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), config)?;
    std::fs::write(root.join("w.safetensors"), [0; 16])?;
    let digest = (TARGET.card.root.file_digest)(config.as_bytes());
    let pins = [("config.json", digest), ("w.safetensors", [0; 32])];
    let pins = coral_server_command::pins_text(pins);
    std::fs::write(root.join(coral_server_command::PINS), pins)?;
    files_of_a_start(&root, programs)?;
    let at = root.display().to_string();
    let objects = root.join("objects").display().to_string();
    let words = [
        "serve",
        TARGET.name,
        &at,
        "127.0.0.1:0",
        "--kernels",
        &at,
        "--objects",
        &objects,
        "--programs",
        &at,
        "--libtpu",
        &at,
        "--unverified-test-build",
    ];
    GIVEN.lock().expect("no test failed with it").clear();
    let (mut out, since) = (vec![], Instant::now());
    let end = coral_server_command::run(&words.map(String::from), &[&WITHOUT_CHIPS], &mut out)?;
    took("the whole start up to the root", since);
    std::fs::remove_dir_all(&root)?;
    let text = String::from_utf8_lossy(&out).into_owned();
    let given = GIVEN.lock().expect("no test failed with it").clone();
    println!("SAID {end:?}\n{text}\nGIVEN {given:#?}");
    Ok(Said { text, given })
}
