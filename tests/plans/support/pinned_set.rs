//! **The check of a target's pinned texts**, a tool beside the server: of each program that the
//! server's plans launch, whether the text whose digest the launch names is that of a module which
//! meets the launch's contract (`coral_lowering_stablehlo::checked::unit::text`).
//!
//! The plans are those of a start: the application's own constant, its sizing and its planner, with
//! no option. The texts and the manifests are those of the folder that `tpubuild` built, which
//! `CORAL_PINNED_PROGRAMS` names; its manifests have to have the digest that the application pins
//! and that a start prints. What each program takes and gives is read from its own text's head, and
//! where that lies from the launch.
//!
//! **The emitter is told where each array lies**, those that the program takes by its text's head,
//! and the tables by which a contract speaks of a window, which no program takes, by the words of
//! the contract itself. That is no part of the check's yes: what a unit's module takes is compared
//! with the text, and what a table has in it is asked of the contract's facts.
//!
//! The answer is a count over **every unit that launches a program, of every plan**, so of all step
//! sizes and of both choices of the token. A unit that is not shown is named with the cause. A
//! yes says what `module_checked` says, the contract's facts about whole numbers among it.
use coral_lowering_stablehlo::calls::PinnedCalls;
use coral_lowering_stablehlo::checked::unit::text::{check_pinned, check_text, TextRefusal};
use coral_backend_compiled_texts::witness::{check_witness, MadeProgram, PlanWalks};
use coral_lowering_stablehlo::checked::unit::Unchecked;
use coral_lowering_stablehlo::emit_with_notes;
use coral_lowering_stablehlo::head::program_of;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_plan_schema::data::{
    ArgWire, ContractWire, DeploymentWire, LaunchWire, OperandWire, OutputWire, PortWire, VarWire,
    WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::{PlanPurpose, PlanUses, PlannedDeployment, StepLimits};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramResultWire, ProgramWire,
};
use coral_server_startup::{Application, Options};
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
#[path = "drawing_units.rs"]
mod drawing_units;
use drawing_units::{bounds, drawing_beside_f32, draws, settings_of};

/// The folder that `tpubuild` built.
const PROGRAMS: &str = "CORAL_PINNED_PROGRAMS";

/// The operators by which the host's slice code cuts a weight for the ranks
/// (`std/kernels/host/src/contract.rs`).
const HOST_CUTS: [&str; 2] = ["coral/slice", "coral/section-slice"];

/// A target whose programs are asked.
pub struct PinnedTarget {
    /// The application's constant.
    pub application: Application,
    /// The model's published configuration.
    pub config: &'static str,
    /// The digest of the manifests' list that the application pins.
    pub pin: [u8; 32],
    /// The kernels that its texts may call, and the words of the target that change a text: by
    /// these the emitter writes the texts that the pinned ones are held against.
    pub calls: fn() -> PinnedCalls,
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

// ------------------------------------------------------------------------------- The folder
/// The texts by their digests, each with its program's name, and the digest of the manifests' list.
#[derive(Clone)]
struct Built {
    texts: BTreeMap<Vec<u8>, (String, Vec<u8>)>,
    manifests: [u8; 32],
}

/// The files of a folder, by their names.
fn files(at: &Path) -> BTreeMap<String, Vec<u8>> {
    let all = std::fs::read_dir(at).unwrap_or_else(|e| panic!("{}: {e}", at.display()));
    let one = |entry: std::io::Result<std::fs::DirEntry>| {
        let entry = entry.expect("a file");
        let name = entry.file_name().into_string().expect("a name");
        (name, std::fs::read(entry.path()).expect("its bytes"))
    };
    all.map(one).collect()
}

/// Reads the folder. Each manifest begins with the digest of its program's text, which has to lie
/// in `objects` under the same name.
fn read(folder: &Path) -> Built {
    let (mut texts, mut list) = (BTreeMap::new(), String::new());
    let mut objects = files(&folder.join("objects"));
    for (file, bytes) in files(&folder.join("manifests")) {
        let name = file.strip_suffix(".manifest").expect("a manifest's name");
        let text = objects
            .remove(&format!("{name}.mlir"))
            .unwrap_or_else(|| panic!("{name}: a manifest without a text"));
        let digest = sha256(&text);
        assert!(
            bytes.starts_with(hex(&digest).as_bytes()),
            "{name}: its manifest names another text"
        );
        list += &format!("{file} {}\n", hex(&sha256(&bytes)));
        texts.insert(digest.to_vec(), (name.to_owned(), text));
    }
    assert!(
        objects.is_empty(),
        "texts without a manifest: {:?}",
        objects.keys()
    );
    Built {
        texts,
        manifests: sha256(list.as_bytes()),
    }
}

// ------------------------------------------------------------------------------- A launch
/// The fixed place of the pointer in this slot of the launch.
fn place(l: &LaunchWire, slot: u32) -> Result<(BufferIxWire, u64), String> {
    match l.args.get(slot as usize) {
        Some(ArgWire::Ptr { buffer, offset })
            if offset.words.is_empty()
                && offset.linear.terms.is_empty()
                && offset.linear.stride_terms.is_empty() =>
        {
            let at = u64::try_from(offset.linear.constant);
            Ok((*buffer, at.map_err(|_| "a place before a buffer")?))
        }
        other => Err(format!(
            "slot {slot} of the launch is no fixed place: {other:?}"
        )),
    }
}

/// The arrays of a program where the launch says that they lie. A result in place lies where its
/// argument does.
fn arrays_of(
    c: &ContractWire,
    purpose: PlanPurpose,
    l: &LaunchWire,
    p: &ProgramWire,
) -> Result<BufferArrays, String> {
    let taken = p.takes.iter().map(|t| (t.slot, &t.array));
    let fresh = p.gives.iter().filter_map(|g| match g.into {
        ProgramResultWire::Fresh(slot) => Some((slot, &g.array)),
        ProgramResultWire::InPlace(_) => None,
    });
    let mut arrays: Vec<ArrayAt> = vec![];
    for (slot, array) in taken.chain(fresh) {
        let (buffer, offset) = place(l, slot)?;
        let one = ArrayAt {
            buffer,
            offset,
            array: array.clone(),
        };
        if !arrays.contains(&one) {
            arrays.push(one);
        }
    }
    // A table that the program is given is told by the text's head, and has to have the rows that
    // the plan's use says: the rows' places in the step have one entry more than it has requests.
    let taken = arrays.len();
    for one in tables_of_a_window(c, purpose, &arrays)? {
        let begins = |a: &&ArrayAt| (a.buffer, a.offset) == (one.buffer, one.offset);
        match arrays[..taken].iter().find(begins) {
            Some(a) => {
                let (has, most) = (&a.array, one.array.shape[0]);
                let fits = [vec![most], vec![most + 1]].contains(&has.shape);
                if has.element != ElementWire::I32 || !fits {
                    return Err(format!(
                        "a table of {most} rows that the program takes as {has:?}"
                    ));
                }
            }
            None if arrays.contains(&one) => {}
            None => arrays.push(one),
        }
    }
    Ok(BufferArrays { arrays })
}

/// The word is of the row's own.
fn by_row(w: &WordWire) -> bool {
    w.index.terms == [(1, VarWire::Dim(0))]
}

/// The port reads a request's positions through a window: they begin at one of the row's own.
fn is_window(port: &PortWire) -> bool {
    port.pin.is_some() && port.members.words.iter().any(|(_, w)| by_row(w))
}

/// The positions a page of the pool that the port reads: the pool has [pages, positions, ..].
fn page_of(port: &PortWire, arrays: &[ArrayAt]) -> Result<i64, String> {
    let pool = port.view.cells[0].buffer;
    let pool = arrays.iter().find(|a| a.buffer == pool);
    let page = pool.and_then(|a| a.array.shape.get(1)).copied();
    let page = i64::try_from(page.ok_or("a pool that the program does not take")?);
    page.map_err(|e| e.to_string())
}

/// **The tables by which a contract speaks of a window, which no program is given**: all lengths,
/// the first listed page of each request, and the first position of each row, by where their words
/// stand in the ports of the unit. The emitter is told where they lie, since the contract's words
/// name them; what a program takes is the text's own head, and is compared as a whole.
fn tables_of_a_window(
    c: &ContractWire,
    purpose: PlanPurpose,
    arrays: &[ArrayAt],
) -> Result<Vec<ArrayAt>, String> {
    let mut all = vec![];
    for port in &c.inputs {
        if !is_window(port) {
            continue;
        }
        // The tables of a step have room for the most rows and the most requests that it may have.
        let PlanPurpose::Steps(most) = purpose else {
            return Err("a window in a plan that runs no steps".into());
        };
        let page = page_of(port, arrays)?;
        let counted = port.members.words.iter();
        let counted = counted.filter(|(n, w)| *n == 1 || by_row(w));
        let firsts = port.view.guards.iter().flat_map(|g| &g.words);
        for (_, w) in counted.chain(firsts.filter(|(n, _)| *n == -page)) {
            let rows = if by_row(w) { most.steps } else { most.requests };
            let offset = u64::try_from(w.index.constant * 4);
            all.push(ArrayAt {
                buffer: w.buffer,
                offset: offset.map_err(|_| "a word before its buffer")?,
                array: ProgramArrayWire {
                    element: ElementWire::I32,
                    shape: vec![rows],
                    place: ProgramPlaceWire::Whole,
                },
            });
        }
    }
    Ok(all)
}

// ------------------------------------------------------------------------------- The count
/// One unit that launches a program.
struct Asked {
    plan: usize,
    unit: usize,
    /// The program's name, where its text is in the folder.
    name: Option<String>,
    /// The outputs that copy a port, each with its port: what the contract's `copy_source` names.
    copied: Vec<(usize, u64)>,
    /// What is not shown; empty: the yes.
    against: Vec<String>,
}

/// What the check says against a unit, a line for each cause with how often. `op` names the
/// operator of a node.
fn said(all: &[TextRefusal], op: impl Fn(usize) -> String) -> Vec<String> {
    let mut lines = vec![];
    for one in all {
        match one {
            TextRefusal::Checked(all) => {
                let mut seen = BTreeMap::<String, usize>::new();
                for u in all {
                    let why = match u {
                        Unchecked::Unit(why) => format!("the unit: {why}"),
                        Unchecked::Node(b, why) => format!("a node of {}: {why}", op(*b)),
                        Unchecked::Output(_, why) => format!("an output: {why}"),
                        Unchecked::Rest(_, why) => format!("the rest of a result: {why}"),
                        Unchecked::Fact(n, why) => {
                            format!("fact {n} that the contract promises afterwards: {why}")
                        }
                    };
                    *seen.entry(why).or_default() += 1;
                }
                lines.extend(seen.into_iter().map(|(why, n)| format!("{n} times {why}")));
            }
            TextRefusal::Unlisted(k) => lines.push(format!(
                "call {k} of the module is of a kernel that is not on the signed list"
            )),
            TextRefusal::OtherText(at) => lines.push(format!("another text from byte {at} on")),
            other => lines.push(format!("{other:?}")),
        }
    }
    lines
}

/// The functions beside `@main` that the text has and the emitter's list of pinned kernels has not.
fn unknown_kernels(text: &str, calls: &PinnedCalls) -> Vec<String> {
    let named = text.split("func.func private @").skip(1);
    let names = named.filter_map(|rest| rest.split_once('(').map(|(name, _)| name));
    let unknown = names.filter(|name| calls.all().iter().all(|c| c.name != *name));
    unknown
        .map(|name| format!("a call of {name}, a kernel that the check does not know"))
        .collect()
}

/// Asks one launch.
fn ask(
    (uses, d): (&PlanUses, &DeploymentWire),
    (plan, unit): (usize, usize),
    l: &LaunchWire,
    text: &[u8],
    calls: &PinnedCalls,
) -> Result<Vec<String>, String> {
    let words = std::str::from_utf8(text).map_err(|e| e.to_string())?;
    let program = program_of(words, sha256(text)).map_err(|e| format!("its head: {e:?}"))?;
    let contract = &d.contracts[d.plans[plan].units[unit].contract.0 as usize];
    let arrays = arrays_of(contract, uses.plans[plan].purpose, l, &program)?;
    let mesh = MeshShape {
        chips: u64::from(program.mesh),
    };
    let which = (plan as u64, unit as u64);
    let op = |b: usize| d.policy.ops[contract.body[b].op as usize].id.clone();
    let mut against = unknown_kernels(words, calls);
    against.extend(said(
        &check_pinned(d, which, &arrays, mesh, calls, text),
        op,
    ));
    Ok(against)
}

/// The outputs of a contract that copy a port.
fn copied_ports(c: &ContractWire) -> Vec<(usize, u64)> {
    let port = |(o, out): (usize, &OutputWire)| match out.source {
        OperandWire::Input(p) => Some((o, p)),
        _ => None,
    };
    c.outputs.iter().enumerate().filter_map(port).collect()
}

/// All units of the plans.
struct Counted {
    /// Those that launch a program, asked.
    programs: Vec<Asked>,
    /// Those that copy and compute nothing, by their plans: no node, and each launch is a copy's.
    copies: Vec<usize>,
    /// Those in which the host cuts a weight for the ranks, by their plans: one node, a slice, and
    /// one launch, of the host's own slice code. No chip runs them.
    cuts: Vec<usize>,
    /// Those that are neither, by name.
    neither: Vec<String>,
}

/// **Every unit of the plans**: one with nodes has to launch a program, which has to have a text,
/// and is asked, or is a slice by the host's own code; one without has to be a copy. The copies and
/// the slice are known by the digests that the target's constants give them.
fn count(t: &PinnedTarget, uses: &PlanUses, d: &DeploymentWire, built: &Built) -> Counted {
    let fixed = (t.application.card.root.constants)();
    let of_copies = [
        fixed.copy_digest.clone(),
        fixed.host_copy_digest.to_vec(),
        fixed.host_read_digest.to_vec(),
    ];
    let calls = (t.calls)();
    let (mut programs, mut copies, mut neither) = (vec![], vec![], vec![]);
    let mut cuts = vec![];
    for (plan, p) in d.plans.iter().enumerate() {
        for (unit, u) in p.units.iter().enumerate() {
            let contract = &d.contracts[u.contract.0 as usize];
            let launches: Vec<_> = contract.events.iter().flat_map(|e| &e.launches).collect();
            let copied = launches.iter().filter(|l| of_copies.contains(&l.digest));
            let copied = copied.count();
            if contract.body.is_empty() && copied == launches.len() && copied > 0 {
                copies.push(plan);
                continue;
            }
            if let ([node], [l]) = (&contract.body[..], &launches[..]) {
                let op = &d.policy.ops[node.op as usize].id;
                if HOST_CUTS.contains(&op.as_str()) && l.digest == fixed.host_slice_digest {
                    cuts.push(plan);
                    continue;
                }
            }
            let (Some(first), false, 0) = (launches.first(), contract.body.is_empty(), copied)
            else {
                neither.push(format!(
                    "plan {plan}, unit {unit}: {} nodes and {} launches, {copied} of them copies",
                    contract.body.len(),
                    launches.len()
                ));
                continue;
            };
            let found = built.texts.get(&first.digest);
            let against = match (&launches[..], found) {
                ([l], Some((_, text))) => {
                    ask((uses, d), (plan, unit), l, text, &calls).unwrap_or_else(|why| vec![why])
                }
                ([l], None) => vec![format!("no text has the digest {}", hex(&l.digest))],
                (more, _) => vec![format!("{} launches in one unit", more.len())],
            };
            programs.push(Asked {
                plan,
                unit,
                name: found.map(|(name, _)| name.clone()),
                copied: copied_ports(contract),
                against,
            });
        }
    }
    Counted {
        programs,
        copies,
        cuts,
        neither,
    }
}

/// The start's plans, of the published configuration, without an option.
fn planned(t: &PinnedTarget) -> PlannedDeployment {
    let options = Options::default();
    let sizing = t.application.sizing(t.config.as_bytes(), &options, None);
    let (_, plans) = sizing.and_then(|s| s.sized(&[])).expect("a start's plans");
    plans
}

/// The folder that the variable names.
fn built() -> Built {
    let folder = std::env::var_os(PROGRAMS);
    read(Path::new(
        &folder.unwrap_or_else(|| panic!("{PROGRAMS} is not set")),
    ))
}

/// **How many of the served programs are shown**, and what is missing of each other one. It fails
/// where a digest is not what it has to be, where a text is another one than the emitter writes,
/// and where no unit was asked. Units that the check does not take yet are told and counted alone.
pub fn the_pinned_texts_are_right(t: &PinnedTarget) {
    let built = built();
    println!("PINNED manifests {}", hex(&built.manifests));
    assert_eq!(
        hex(&built.manifests),
        hex(&t.pin),
        "the folder is not the one that the application pins, whose digest a start prints"
    );
    println!(
        "PINNED manifests are those that the application pins, and a start prints this digest"
    );
    let planned = planned(t);
    let d = &planned.deployment;
    let plans = hex(&sha256(format!("{d:?}").as_bytes()));
    println!(
        "PINNED plans {plans}: the SHA-256 of the deployment as Rust writes its data out. Nothing that the server prints stands against it."
    );
    let Counted {
        programs: all,
        copies,
        cuts,
        neither,
    } = count(t, &planned.uses, d, &built);
    for a in &all {
        let name = a.name.as_deref().unwrap_or("a program without a text");
        let purpose = match planned.uses.plans[a.plan].purpose {
            PlanPurpose::Steps(most) => format!("{} rows", most.steps),
            other => format!("{other:?}"),
        };
        let (plan, unit) = (a.plan, a.unit);
        let answer = if a.against.is_empty() {
            "right"
        } else {
            "NOT SHOWN"
        };
        println!("PINNED plan {plan} ({purpose}) unit {unit}, {name}: {answer}");
        for why in &a.against {
            println!("PINNED     {why}");
        }
        for (output, port) in &a.copied {
            println!("PINNED PORT COPIED in plan {plan} unit {unit}, {name}: output {output} is port {port}");
        }
    }
    let shown = all.iter().filter(|a| a.against.is_empty()).count();
    let launched: BTreeSet<_> = all.iter().filter_map(|a| a.name.as_ref()).collect();
    for (name, _) in built.texts.values() {
        if !launched.contains(name) {
            println!("PINNED no plan launches {name}");
        }
    }
    println!(
        "PINNED {shown} of {} units right; {} of {} texts launched, of the plans {plans} and the pin {}",
        all.len(),
        launched.len(),
        built.texts.len(),
        hex(&built.manifests)
    );
    println!(
        "PINNED {} of {} units have an output that copies a port, {} outputs in all",
        all.iter().filter(|a| !a.copied.is_empty()).count(),
        all.len(),
        all.iter().map(|a| a.copied.len()).sum::<usize>()
    );
    let steps = |plan: &&usize| matches!(planned.uses.plans[**plan].purpose, PlanPurpose::Steps(_));
    println!(
        "PINNED {} units copy and compute nothing, {} of them in the plans that run steps; their facts are the session's (plan/devices/src/copy.rs)",
        copies.len(),
        copies.iter().filter(steps).count()
    );
    println!(
        "PINNED in {} units the host cuts a weight for the ranks, by its own code, which is proved to meet the contract (std/kernels/host); no text has them",
        cuts.len()
    );
    for one in &neither {
        println!("PINNED NEITHER A PROGRAM NOR A COPY: {one}");
    }
    let units: usize = d.plans.iter().map(|p| p.units.len()).sum();
    let told = all.len() + copies.len() + cuts.len() + neither.len();
    assert_eq!(told, units, "each unit of the start is of one kind");
    assert_eq!(neither, Vec::<String>::new());
    println!(
        "PINNED all {units} units of the start: {} programs checked, {} copies, {} host cuts",
        all.len(),
        copies.len(),
        cuts.len()
    );
    assert!(!all.is_empty(), "no unit was asked");
    let wrong: Vec<_> = all
        .iter()
        .flat_map(|a| &a.against)
        .filter(|why| why.starts_with("another text") || why.starts_with("no text"))
        .collect();
    assert_eq!(wrong, Vec::<&String>::new());
}

/// **No unit that draws gives back an f32**, but for those of `but_for`, each by its plan and unit.
/// The check's promise reads every f32 as its format is where a module draws. A result of real
/// numbers in such an array leaves next to no run with exact numbers, and the half about numbers
/// says nothing of the unit. So whoever adds a unit to `but_for` says on the target's page that its
/// numbers are not covered. The list is exact: a unit of it that gives back no f32 is an error too.
pub fn no_drawing_unit_gives_back_an_f32(t: &PinnedTarget, but_for: &[(usize, usize)]) {
    let with = drawing_beside_f32(&planned(t).deployment);
    assert_eq!(with, but_for, "the units that draw and give back an f32");
}

/// **Where nobody draws the contract says so of each row, and the text needs it**: without that
/// fact the emitter writes one that draws, so the pinned text of each unit that chooses a token and
/// draws none is refused as another text, and no other unit is.
pub fn a_greedy_unit_without_its_fact_is_refused(t: &PinnedTarget) {
    let built = built();
    let PlannedDeployment {
        deployment: d,
        uses,
        ..
    } = planned(t);
    let whole = count(t, &uses, &d, &built).programs;
    let greedy = |a: &Asked| {
        let c = &d.contracts[d.plans[a.plan].units[a.unit].contract.0 as usize];
        settings_of(&d, c).is_some() && !draws(&d, c)
    };
    let why = "another text from byte";
    assert!(!whole
        .iter()
        .any(|a| a.against.iter().any(|w| w.contains(why))));
    let mut without = d.clone();
    for (c, of) in without.contracts.iter_mut().zip(&d.contracts) {
        let Some(of) = settings_of(&d, of) else {
            continue;
        };
        for e in &mut c.events {
            e.int_pre.retain(|f| !bounds(f, of, 0, -1));
        }
    }
    let mut refused = 0;
    for a in count(t, &uses, &without, &built).programs {
        let told = a.against.iter().any(|w| w.contains(why));
        assert_eq!(
            told,
            greedy(&a),
            "plan {} unit {}: {:?}",
            a.plan,
            a.unit,
            a.against
        );
        refused += usize::from(told);
    }
    let many = whole.iter().filter(|a| greedy(a)).count();
    println!("GREEDY {many} of {} units choose a token that nobody draws; without the fact that says so {refused} of {many} are refused as another text", whole.len());
    assert!(many > 0 && refused == many);
}

/// **What the check asks of a unit that draws, it asks of the served ones**: without one of the
/// three bounds of the settings in its contract each such unit is refused by the bound's name, and
/// without a row for f32 in the table of codecs each such text. A unit in which nobody draws, by a
/// fact of its contract, needs none of them.
pub fn a_drawing_unit_without_a_bound_is_refused(t: &PinnedTarget) {
    let built = built();
    let PlannedDeployment {
        deployment: d,
        uses,
        ..
    } = planned(t);
    let draws = |a: &Asked| {
        let c = &d.contracts[d.plans[a.plan].units[a.unit].contract.0 as usize];
        draws(&d, c)
    };
    let drawing = |all: &[Asked]| all.iter().filter(|a| draws(a)).count();
    let whole = count(t, &uses, &d, &built).programs;
    println!("DRAWN {} of {} units draw", drawing(&whole), whole.len());
    assert!(drawing(&whole) > 0, "no unit draws");
    for (column, times, name) in [
        (2, 1, "does not say that top-p is above 0"),
        (2, -1, "does not say that top-p is at most 1"),
        (3, -1, "does not say that min-p is at most 1"),
    ] {
        let mut without = d.clone();
        let mut gone = 0;
        for (c, of) in without.contracts.iter_mut().zip(&d.contracts) {
            let Some(of) = settings_of(&d, of) else {
                continue;
            };
            for e in &mut c.events {
                let before = e.int_pre.len();
                e.int_pre.retain(|f| !bounds(f, of, column, times));
                gone += before - e.int_pre.len();
            }
        }
        let mut refused = 0;
        for a in count(t, &uses, &without, &built).programs {
            let told = a.against.iter().any(|why| why.contains(name));
            assert_eq!(told, draws(&a), "{name}: {} {:?}", a.unit, a.against);
            refused += usize::from(told);
        }
        println!("DRAWN PLANTED {gone} facts gone, {name}: refused in {refused} units");
        assert!(gone > 0 && refused == drawing(&whole), "{name}");
    }
    let mut refused = 0;
    let mut codecs = d.policy.codecs.clone();
    for row in codecs.iter_mut().filter(|row| row.id == "coral/f32") {
        row.id = "coral/none".into();
    }
    for a in whole.iter().filter(|a| draws(a)) {
        let c = &d.contracts[d.plans[a.plan].units[a.unit].contract.0 as usize];
        let launch = &c.events[0].launches[0];
        let (_, text) = &built.texts[&launch.digest];
        let words = std::str::from_utf8(text).expect("a text");
        let program = program_of(words, sha256(text)).expect("its head");
        let arrays =
            arrays_of(c, uses.plans[a.plan].purpose, launch, &program).expect("its arrays");
        let mesh = MeshShape {
            chips: u64::from(program.mesh),
        };
        let calls = (t.calls)();
        let which = (a.plan as u64, a.unit as u64);
        let (made, who) =
            emit_with_notes(&d, which.0, which.1, &arrays, mesh, &calls).expect("a module");
        let said = check_text(text, made, &who, c, &d.policy.ops, &codecs);
        assert!(said.contains(&TextRefusal::NoFloats), "{said:?}");
        refused += 1;
    }
    println!("DRAWN PLANTED no row for f32: refused in {refused} units");
}

/// How the emitter writes a constant, and how the pinned kernels' texts do.
const CONSTANTS: [(&str, &str); 2] = [
    (
        "the emitter's part",
        "\"stablehlo.constant\"() <{value = dense<",
    ),
    ("the pinned kernel", " = stablehlo.constant dense<"),
];

/// **One constant changed in one pinned text**, whose digest is made anew in the launches and whose
/// manifest and pin would be too: that program is refused at the changed byte, and no other one is
/// told so. Once in the part that the emitter writes, once in the pinned kernel.
pub fn a_changed_constant_is_refused(t: &PinnedTarget) {
    let built = built();
    let PlannedDeployment {
        deployment: d,
        uses,
        ..
    } = planned(t);
    let before = count(t, &uses, &d, &built).programs;
    let another = |a: &Asked| a.against.iter().any(|w| w.starts_with("another text"));
    let of = |name: &String| built.texts.iter().find(|(_, (n, _))| n == name);
    let has_both = |a: &&Asked| {
        let text = a.name.as_ref().and_then(&of).map(|(_, (_, text))| text);
        let words = text.map(|text| std::str::from_utf8(text).expect("a text"));
        words.is_some_and(|w| CONSTANTS.iter().all(|(_, constant)| w.contains(constant)))
    };
    let own = before.iter().filter(|a| !another(a)).find(has_both);
    let name = own.and_then(|a| a.name.clone());
    let name = name.expect("a program whose text is the emitter's and calls a pinned kernel");
    let old = of(&name).expect("its text").0;
    for (part, constant) in CONSTANTS {
        let (mut built, mut d) = (built.clone(), d.clone());
        let (_, mut text) = built.texts.remove(old).expect("the text");
        let words = std::str::from_utf8(&text).expect("a text");
        let from = words.find(constant).expect("a constant") + constant.len();
        let digit = text[from..].iter().position(u8::is_ascii_digit);
        let at = from + digit.expect("a digit");
        text[at] = if text[at] == b'7' { b'8' } else { b'7' };
        let new = sha256(&text).to_vec();
        built.texts.insert(new.clone(), (name.clone(), text));
        let events = d.contracts.iter_mut().flat_map(|c| &mut c.events);
        let launches = events.flat_map(|e| &mut e.launches);
        for l in launches.filter(|l| l.digest == *old) {
            l.digest.clone_from(&new);
        }
        let (mut refused, told) = (0, format!("another text from byte {at} on"));
        for a in count(t, &uses, &d, &built).programs {
            let changed = a.name.as_ref() == Some(&name);
            let is_told = a.against.contains(&told);
            assert_eq!(is_told, changed, "plan {}, unit {}", a.plan, a.unit);
            refused += usize::from(changed);
        }
        println!(
            "PINNED PLANTED {name}, a constant in {part} changed at byte {at}: refused in {refused} units"
        );
        assert!(refused > 0, "no launch has the changed text");
    }
}

/// **A window that is found by the next request's first page**: in each unit that reads through a
/// window, the word for the first listed page of a request is that of the request after it. The
/// text and the arrays are as they were, since no program takes that table; so only what the
/// contract says of its tables can refuse it, and each such unit has to be refused as one whose
/// view is no window's.
pub fn a_window_by_another_requests_page_is_refused(t: &PinnedTarget) {
    let built = built();
    let PlannedDeployment {
        deployment: mut d,
        uses,
        ..
    } = planned(t);
    let calls = (t.calls)();
    let (mut asked, mut refused) = (0, 0);
    for plan in 0..d.plans.len() {
        let purpose = uses.plans[plan].purpose;
        for unit in 0..d.plans[plan].units.len() {
            let which = d.plans[plan].units[unit].contract.0 as usize;
            let own = &d.contracts[which];
            if !own.inputs.iter().any(is_window) {
                continue;
            }
            let launch = &own.events[0].launches[0];
            let (name, text) = &built.texts[&launch.digest];
            let words = std::str::from_utf8(text).expect("a text");
            let program = program_of(words, sha256(text)).expect("its head");
            let arrays = arrays_of(own, purpose, launch, &program).expect("its arrays");
            let mesh = MeshShape {
                chips: u64::from(program.mesh),
            };
            let (mut moved, mut words) = (own.clone(), 0);
            for port in moved.inputs.iter_mut().filter(|p| is_window(p)) {
                let page = page_of(port, &arrays.arrays).expect("a page");
                let all = port.view.guards.iter_mut().flat_map(|g| &mut g.words);
                for (_, w) in all.filter(|(n, _)| *n == -page) {
                    w.index.constant += 1;
                    words += 1;
                }
            }
            assert!(words > 0, "{name}: a window without a first page");
            let ask = |d: &_| ask_with((d, &calls), (plan, unit), (&arrays, mesh), text, None);
            let clean = ask(&d);
            assert_eq!(clean, Vec::<String>::new(), "{name}, nothing planted");
            let own = std::mem::replace(&mut d.contracts[which], moved);
            let why = ask(&d);
            d.contracts[which] = own;
            let reason = "no view of a request's positions up to the row's own";
            let by_it = why.len() == 1 && why[0].contains(reason);
            println!(
                "WINDOW PLANTED the first page of the next request, {words} words of plan {plan} unit {unit}, {name}: {why:?}, by its reason: {by_it}"
            );
            asked += 1;
            refused += usize::from(by_it);
        }
    }
    println!("WINDOW {refused} of {asked} units refused by their reason");
    assert!(
        asked > 0 && refused == asked,
        "a window by another's page is taken"
    );
}

/// A start's data that differs from what a program was made for, each as a change of the plans or
/// of the arrays that the emitter is told.
enum Differs<'a> {
    /// The launch names this other text, which is in the folder.
    Text(&'a [u8]),
    /// This array of the told ones becomes this one.
    Array(usize, ProgramArrayWire),
    /// The launch's pointers in the two slots of each pair change places.
    Slots(Vec<(u32, u32)>),
    /// This word of this operator of the table is one more.
    Word(usize, usize),
}

/// What the check says of the unit `of` of the plans, whose program is `text`, with one difference,
/// or with none.
fn ask_with(
    (d, calls): (&DeploymentWire, &PinnedCalls),
    of: (usize, usize),
    (arrays, mesh): (&BufferArrays, MeshShape),
    text: &[u8],
    differs: Option<&Differs<'_>>,
) -> Vec<String> {
    let which = (of.0 as u64, of.1 as u64);
    let contract = d.plans[of.0].units[of.1].contract.0 as usize;
    let all = match differs {
        None => check_pinned(d, which, arrays, mesh, calls, text),
        Some(Differs::Text(other)) => check_pinned(d, which, arrays, mesh, calls, other),
        Some(Differs::Array(n, array)) => {
            let mut arrays = arrays.clone();
            arrays.arrays[*n].array = array.clone();
            check_pinned(d, which, &arrays, mesh, calls, text)
        }
        Some(Differs::Slots(pairs)) => {
            let mut d = d.clone();
            let launch = &mut d.contracts[contract].events[0].launches[0];
            for (a, b) in pairs {
                launch.args.swap(*a as usize, *b as usize);
            }
            check_pinned(&d, which, arrays, mesh, calls, text)
        }
        Some(Differs::Word(op, word)) => {
            let mut d = d.clone();
            d.policy.ops[*op].attributes[*word] += 1;
            check_pinned(&d, which, arrays, mesh, calls, text)
        }
    };
    let op = |b: usize| {
        let node = &d.contracts[contract].body[b];
        d.policy.ops[node.op as usize].id.clone()
    };
    said(&all, op)
}

/// **A word of the target that the texts were written by is asked of them**: with the words
/// of `other` in place of its own the emitter writes other texts for the units that have an
/// operator of `changed`, and each of these is refused as another text. The others are right as
/// before.
pub fn a_text_by_another_word_is_refused(t: &PinnedTarget, other: &PinnedTarget, changed: &[&str]) {
    let built = built();
    let PlannedDeployment {
        deployment: d,
        uses,
        ..
    } = planned(t);
    let (mut with, mut refused) = (0, 0);
    for a in count(other, &uses, &d, &built).programs {
        let c = &d.contracts[d.plans[a.plan].units[a.unit].contract.0 as usize];
        let has = |op: usize| changed.contains(&d.policy.ops[op].id.as_str());
        let has = c.body.iter().any(|node| has(node.op as usize));
        let told = a
            .against
            .iter()
            .any(|why| why.starts_with("another text from byte"));
        println!(
            "WORD PLANTED plan {} unit {}: has such an operator {has}, {:?}",
            a.plan, a.unit, a.against
        );
        assert!(
            has || a.against.is_empty(),
            "a unit without one is right as before"
        );
        with += usize::from(has);
        refused += usize::from(has && told && a.against.len() == 1);
    }
    println!("WORD {refused} of {with} units with {changed:?} refused as another text");
    assert!(with > 0 && refused == with);
}

/// The slots of one chip's weights, in the order of its layers.
struct OfLayers(Vec<u32>);

/// The weights that a program takes once a layer, on each chip in the order of its layers, by the
/// slots of the launch: of the shapes that several weights have on a chip, the one that the fewest
/// have.
fn a_weight_of_each_layer(p: &ProgramWire) -> Vec<OfLayers> {
    let mut alike = BTreeMap::<Vec<u64>, Vec<Vec<u32>>>::new();
    for t in &p.takes {
        let ProgramPlaceWire::OnChip(chip) = t.array.place else {
            continue;
        };
        if t.array.element == ElementWire::Bf16 && t.array.shape.len() == 2 {
            let chips = alike.entry(t.array.shape.clone()).or_default();
            chips.resize(p.mesh as usize, vec![]);
            chips[chip as usize].push(t.slot);
        }
    }
    let several = alike
        .into_values()
        .filter(|chips| chips.iter().all(|c| c.len() > 1));
    several
        .min_by_key(|chips| chips[0].len())
        .expect("weights of layers")
        .into_iter()
        .map(OfLayers)
        .collect()
}

/// **A start whose data is other than the program was made for is refused**, in the smallest step:
/// the text of another step under the launch, and that of the same step that chooses its tokens
/// otherwise; a table of the rows' places one entry short; a weight on another chip; a weight in
/// another format of the same width; and a layer's weight where the next one's lies. Each is asked
/// by itself, and the step without any of them is right.
pub fn a_start_that_differs_is_refused(t: &PinnedTarget) {
    let built = built();
    let PlannedDeployment {
        deployment: d,
        uses,
        ..
    } = planned(t);
    let calls = (t.calls)();
    // Each launch of a step's program: its unit, the most rows of its step, and its text.
    let mut steps = vec![];
    for (plan, p) in d.plans.iter().enumerate() {
        let PlanPurpose::Steps(most) = uses.plans[plan].purpose else {
            continue;
        };
        for (unit, u) in p.units.iter().enumerate() {
            let c = &d.contracts[u.contract.0 as usize];
            let mut launches = c.events.iter().flat_map(|e| &e.launches);
            if let Some((name, text)) = launches.find_map(|l| built.texts.get(&l.digest)) {
                steps.push(((plan, unit), most, name, text));
            }
        }
    }
    let (of, most, name, text) = steps[0];
    let c = &d.contracts[d.plans[of.0].units[of.1].contract.0 as usize];
    let words = std::str::from_utf8(text).expect("a text");
    let program = program_of(words, sha256(text)).expect("its head");
    let purpose = PlanPurpose::Steps(most);
    let arrays = arrays_of(c, purpose, &c.events[0].launches[0], &program).expect("its arrays");
    let mesh = MeshShape {
        chips: u64::from(program.mesh),
    };

    // Each with the words by which it has to be refused.
    let mut planted: Vec<(String, Differs<'_>, String)> = vec![];
    let another_text = || "another text from byte ".to_owned();
    let others = || steps.iter().filter(|s| s.2 != name);
    let alike = others().find(|s| s.1.steps == most.steps);
    for other in [others().next(), alike].into_iter().flatten() {
        let what = format!("the text of {}, of up to {} rows", other.2, other.1.steps);
        planted.push((what, Differs::Text(other.3), another_text()));
    }
    let told = || arrays.arrays.iter().enumerate();
    let named = |a: &ArrayAt, why: &str| format!("buffer: {}, why: \"{why}\"", a.buffer.0);
    let places =
        |a: &ArrayAt| a.array.element == ElementWire::I32 && a.array.shape == [most.requests + 1];
    for (n, a) in told().filter(|(_, a)| places(a)) {
        let mut short = a.array.clone();
        short.shape = vec![most.requests];
        let what = format!("the rows' places at byte {} one entry short", a.offset);
        let why = "the tables of a step are not for one number of requests";
        planted.push((what, Differs::Array(n, short), named(a, why)));
    }
    let layers = a_weight_of_each_layer(&program);
    let at = place(&c.events[0].launches[0], layers[0].0[0]).expect("its place");
    let mut first = None;
    for (n, a) in arrays.arrays.iter().enumerate() {
        if first.is_none() && (a.buffer, a.offset) == at {
            first = Some(n);
        }
    }
    let n = first.expect("the weight");
    let weight = &arrays.arrays[n];
    let on = |chip| ProgramArrayWire {
        place: ProgramPlaceWire::OnChip(chip),
        ..weight.array.clone()
    };
    planted.push((
        "a weight of chip 0 on chip 1".into(),
        Differs::Array(n, on(1)),
        "an operator over the values of several chips".into(),
    ));
    planted.push((
        format!("a weight of chip 0 on chip {}", program.mesh),
        Differs::Array(n, on(program.mesh)),
        named(weight, "it lies on a chip that the mesh has not"),
    ));
    let half = ProgramArrayWire {
        element: ElementWire::F16,
        ..weight.array.clone()
    };
    planted.push((
        "a weight as f16".into(),
        Differs::Array(n, half),
        named(weight, "the array's elements are of another format"),
    ));
    let pairs: Vec<_> = layers.iter().map(|chip| (chip.0[0], chip.0[1])).collect();
    let what = format!(
        "the weight {:?} of the first layer and of the next, of {}, exchanged on each chip, slots {pairs:?}",
        weight.array.shape,
        layers[0].0.len()
    );
    planted.push((what, Differs::Slots(pairs), another_text()));

    let ask = |differs| ask_with((&d, &calls), of, (&arrays, mesh), text, differs);
    println!("DIFFERS asked of plan {} unit {}, {name}", of.0, of.1);
    let clean = ask(None);
    println!("DIFFERS nothing planted: {clean:?}");
    assert_eq!(clean, Vec::<String>::new());
    let mut refused = 0;
    for (what, differs, reason) in &planted {
        let why = ask(Some(differs));
        let by_it = why.len() == 1 && why[0].contains(reason);
        println!("DIFFERS {what}: {why:?}, by its reason: {by_it}");
        // Where the texts part, the line of the unit's own one.
        let from = why.first().and_then(|w| w.strip_prefix(&another_text()));
        if let Some(at) = from.and_then(|w| w.split(' ').next()?.parse::<usize>().ok()) {
            let begins = words[..at].rfind('\n').map_or(0, |n| n + 1);
            let line = words[begins..].lines().next().unwrap_or("");
            let some: String = line
                .chars()
                .skip((at - begins).saturating_sub(80))
                .collect();
            println!(
                "DIFFERS     there its text has: {}",
                some.chars().take(160).collect::<String>()
            );
        }
        refused += usize::from(by_it);
    }
    println!(
        "DIFFERS {refused} of {} refused by their reason",
        planted.len()
    );
    assert!(planted.len() >= 7 && refused == planted.len());
}

/// **Words and stores that the text was not made for**, in the first step that `is_step` takes:
/// each word of each operator of `words` one more, by itself, and the first array that `is_store`
/// takes for one entry less than it has. Each has to be refused, and the step without them is
/// right. What the refusal says is printed, and is read by a person: it has to be of that operator
/// or array.
pub fn another_word_or_store_is_refused(
    t: &PinnedTarget,
    is_step: fn(&StepLimits) -> bool,
    words: &[&str],
    is_store: fn(&ProgramArrayWire) -> bool,
) {
    let built = built();
    let PlannedDeployment {
        deployment: d,
        uses,
        ..
    } = planned(t);
    let calls = (t.calls)();
    let of_step = |plan: usize, unit: usize| {
        let c = &d.contracts[d.plans[plan].units[unit].contract.0 as usize];
        let mut launches = c.events.iter().flat_map(|e| &e.launches);
        let found = launches.find_map(|l| Some((l, built.texts.get(&l.digest)?)));
        let has = |op: usize| words.contains(&d.policy.ops[op].id.as_str());
        let all = c.body.iter().any(|node| has(node.op as usize));
        found
            .filter(|_| all)
            .map(|(l, (name, text))| (c, l, name, text))
    };
    let steps = uses
        .plans
        .iter()
        .enumerate()
        .filter_map(|(plan, u)| match u.purpose {
            PlanPurpose::Steps(most) if is_step(&most) => Some(plan),
            _ => None,
        });
    let mut units = steps.flat_map(|p| (0..d.plans[p].units.len()).map(move |u| (p, u)));
    let found = units.find_map(|of| Some((of, of_step(of.0, of.1)?)));
    let (of, (c, launch, name, text)) = found.expect("a step with such an operator");
    let program = program_of(std::str::from_utf8(text).expect("a text"), sha256(text));
    let program = program.expect("its head");
    let purpose = uses.plans[of.0].purpose;
    let arrays = arrays_of(c, purpose, launch, &program).expect("its arrays");
    let mesh = MeshShape {
        chips: u64::from(program.mesh),
    };

    let mut planted: Vec<(String, Differs<'_>)> = vec![];
    let used: BTreeSet<usize> = c.body.iter().map(|node| node.op as usize).collect();
    for id in words {
        let op = used.iter().find(|op| d.policy.ops[**op].id == *id);
        let op = *op.unwrap_or_else(|| panic!("{id}: the step has none"));
        for (n, had) in d.policy.ops[op].attributes.iter().enumerate() {
            planted.push((
                format!("{id}, word {n} of {had} one more"),
                Differs::Word(op, n),
            ));
        }
    }
    let mut stores = vec![];
    for (n, a) in arrays.arrays.iter().enumerate() {
        if is_store(&a.array) {
            stores.push(n);
        }
    }
    let n = stores[0];
    let store = &arrays.arrays[n];
    let mut less = store.array.clone();
    less.shape[0] -= 1;
    let what = format!(
        "buffer {}, {:?}, for one entry less",
        store.buffer.0, store.array
    );
    planted.push((what, Differs::Array(n, less)));

    let ask = |differs| ask_with((&d, &calls), of, (&arrays, mesh), text, differs);
    println!("WORDS asked of plan {} unit {}, {name}", of.0, of.1);
    assert_eq!(ask(None), Vec::<String>::new(), "nothing planted");
    let mut refused = 0;
    for (what, differs) in &planted {
        let why = ask(Some(differs));
        println!("WORDS {what}: {why:?}");
        refused += usize::from(!why.is_empty());
    }
    println!("WORDS {refused} of {} refused", planted.len());
    assert_eq!(refused, planted.len());
}

/// By what a session knows the compiled file of each program: the second digest of its manifest.
fn compiled(folder: &Path) -> BTreeMap<String, Vec<u8>> {
    let of = |(file, bytes): (String, Vec<u8>)| {
        let name = file.strip_suffix(".manifest").expect("a manifest's name");
        let words = String::from_utf8(bytes).expect("a manifest is text");
        let line = words.lines().next().expect("its first line");
        let digest = line.split(' ').nth(1).expect("the file's digest");
        (name.to_owned(), digest.as_bytes().to_vec())
    };
    files(&folder.join("manifests"))
        .into_iter()
        .map(of)
        .collect()
}

/// **All premises of the theorem over a plan's texts hold together for the served plan**, with a
/// run for every launch: what a yes means is proved (`check_witness`), and this run gives it. It is
/// no part of a start, and says what it costs, and of which plan and which list of programs it is.
pub fn the_premises_hold_together_for_the_served_plan(t: &PinnedTarget) {
    let (built, planned) = (built(), planned(t));
    let folder = std::env::var_os(PROGRAMS).expect("the folder");
    let known_by = compiled(Path::new(&folder));
    let d = planned.deployment;
    println!("PINNED manifests {}", hex(&built.manifests));
    println!("PINNED plans {}", hex(&sha256(format!("{d:?}").as_bytes())));
    let calls = (t.calls)();
    let began = std::time::Instant::now();
    let mut programs: Vec<MadeProgram> = vec![];
    let mut walks: Vec<PlanWalks> = vec![];
    let mut launches = 0;
    for (plan, p) in d.plans.iter().enumerate() {
        let mut own = vec![];
        for (unit, u) in p.units.iter().enumerate() {
            let contract = &d.contracts[u.contract.0 as usize];
            let l = match &contract.events[..] {
                [e] if e.launches.len() == 1 => &e.launches[0],
                _ => {
                    own.push(None);
                    continue;
                }
            };
            let Some((name, text)) = built.texts.get(&l.digest) else {
                own.push(None);
                continue;
            };
            let words = std::str::from_utf8(text).expect("a text");
            let data = program_of(words, sha256(text)).expect("its head");
            let arrays = arrays_of(contract, planned.uses.plans[plan].purpose, l, &data)
                .expect("the launch's arrays");
            let mesh = MeshShape {
                chips: u64::from(data.mesh),
            };
            let made = emit_with_notes(&d, plan as u64, unit as u64, &arrays, mesh, &calls);
            let (made, who) = made.expect("a unit that is emitted");
            launches += 1;
            own.push(Some(who));
            if programs.iter().all(|p| p.text != *text) {
                programs.push(MadeProgram {
                    data,
                    file: known_by[name].clone(),
                    text: text.clone(),
                    made,
                });
            }
        }
        walks.push(PlanWalks { units: own });
    }
    let (many, emitted) = (programs.len(), began.elapsed());
    let said = check_witness(d, programs, &walks);
    println!(
        "PINNED WITNESS {many} programs, {launches} launches: {}; {:.1} s to emit, {:.1} s to check",
        if said.is_ok() { "all premises hold together" } else { "NO" },
        emitted.as_secs_f64(),
        (began.elapsed() - emitted).as_secs_f64()
    );
    assert!(launches > 0 && said.is_ok(), "{:?}", said.err());
}
