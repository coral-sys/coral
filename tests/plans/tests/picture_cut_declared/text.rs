//! **The text of the cut encoder**, from the mesh's own contracts: the encoder as one unit, written
//! by the StableHLO lowering for eight chips, out of the plans of the target with pictures.
//!
//! With `CORAL_PICTURE_TEXT` set to a folder, `encoder-<layers>.mlir` is the text there and
//! `encoder-<layers>.args` its arguments, a line each: what it does, slot, chip, what the array
//! holds, element and shape. A chip has its own run of the positions' rows, so of these the arrays
//! of two chips are not the same. Nothing here judges a number.
use super::*;
use coral_gemma3_tpu::pictures::picture_plans_that_choose;
use coral_kernel_tpu::catalog::HeadChoice;
use coral_kernel_tpu::binaries::ranks::picture;
use coral_kernel_tpu::launch_digests::LAUNCH_DIGESTS;
use coral_lowering_stablehlo::calls::plain;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_lowering_stablehlo::{emit, Module};
use coral_model_gemma3::pictures::WithPictures;
use coral_model_gemma3::vision::tensors;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::{ArgWire, DeploymentWire, UnitWire};
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};
use coral_planner_lm::plan::frame::Home;
use std::fmt::Write as _;

/// The place of an array: its buffer, and its first byte there.
type At = (BufferIxWire, u64);

/// The program of a unit's launch, if it is one of the encoder's.
fn program<'a>(d: &'a DeploymentWire, u: &UnitWire) -> Option<(&'static Binary, &'a LaunchWire)> {
    let events = &d.contracts[u.contract.0 as usize].events;
    let l = events.iter().flat_map(|e| &e.launches).next()?;
    let digest: String = l.digest.iter().map(|b| format!("{b:02x}")).collect();
    let name = LAUNCH_DIGESTS.iter().find(|n| n.1 == digest)?.0;
    let mut all = picture::ALL.iter().flat_map(|l| l.iter());
    Some((all.find(|b| b.entry == name)?, l))
}

/// The array of the argument `name` of the program `b`, and the chip that has it.
fn array(b: &Binary, name: &str) -> ProgramArrayWire {
    let n = |of: &str| {
        let found = b.consts.iter().find(|c| c.0 == of);
        found.unwrap_or_else(|| panic!("{} has no {of}", b.entry)).1 as u64
    };
    let chip = name.chars().last().and_then(|c| c.to_digit(10));
    let slot = name.trim_end_matches(|c: char| c.is_ascii_digit());
    let stem = b.entry.trim_start_matches("all8_picture_");
    let of = |s: &str| stem.starts_with(s);
    let row = |width: u64| (ElementWire::U16, vec![1, width]);
    let weight = |shape: &[u64]| (ElementWire::Bf16, shape.to_vec());
    let pixels = || 3 * (n("GRID") * n("PATCH")).pow(2);
    let (element, shape) = match slot {
        "picture" => (ElementWire::U8, vec![1, pixels()]),
        "all" if of("patches_cut") => row(pixels()),
        "y" if of("patches_cut") => row(n("PLACES") * n("K")),
        "all" => row(n("RANKS") * n("PLACES") * n("WIDTH")),
        "x" if of("product") || of("projection") => row(n("PLACES") * n("K")),
        "w" if of("product") => weight(&[n("N"), n("K")]),
        "y" if of("product") => row(n("PLACES") * n("N")),
        "w" if of("projection") => weight(&[n("K"), n("N")]),
        "y" if of("projection") => (ElementWire::U16, vec![n("PLACES"), n("N")]),
        "p" => weight(&[n("PLACES"), n("WIDTH")]),
        "b" | "w" | "c" => weight(&[n("WIDTH")]),
        "q" | "out" if of("attend_rows") => row(n("OWN") * n("HEADS") * n("HEAD")),
        "k" | "v" if of("attend_rows") => row(n("PLACES") * n("HEADS") * n("HEAD")),
        "x" if of("mean") => row((n("SIDE") * n("BLOCK")).pow(2) * n("WIDTH")),
        "y" if of("mean") => row(n("SIDE").pow(2) * n("WIDTH")),
        "x" | "y" | "a" => row(n("PLACES") * n("WIDTH")),
        _ => panic!("{}: no array is known for {name}", b.entry),
    };
    let place = chip.map_or(ProgramPlaceWire::Whole, ProgramPlaceWire::OnChip);
    ProgramArrayWire {
        element,
        shape,
        place,
    }
}

/// The place that an argument points at.
fn place(a: &ArgWire) -> At {
    match a {
        ArgWire::Ptr { buffer, offset } if offset.words.is_empty() => {
            let l = &offset.linear;
            assert!(l.terms.is_empty() && l.stride_terms.is_empty(), "{a:?}");
            (*buffer, u64::try_from(l.constant).expect("a place"))
        }
        other => panic!("no fixed address: {other:?}"),
    }
}

/// **The target's own plans**, a unit an operator, of a text that samples: the encoder is the same
/// beside a greedy one.
fn of_the_target() -> Plans {
    let at = Placement {
        device_kind: TARGET_V6E.into(),
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PICTURE_PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    let source = config(&TEXT).expect("a config");
    let of = &kernels_without_picture();
    let made = picture_plans_that_choose(HeadChoice::Sampled, source, &MODEL, of, &at);
    made.unwrap_or_else(|e| panic!("the target's plans: {e}"))
}

/// The encoder as one unit, with the arrays that its operators' programs have.
struct Joined {
    plans: Plans,
    at: usize,
    unit: usize,
    /// How many programs it was made of.
    parts: usize,
    arrays: BTreeMap<At, ProgramArrayWire>,
}

impl Joined {
    fn of(p: Plans) -> Self {
        let at = encoder_of(&p);
        let d = &p.deployment;
        let mut before: BTreeMap<At, ProgramArrayWire> = BTreeMap::new();
        let mut programs = vec![];
        for (n, u) in d.plans[at].units.iter().enumerate() {
            let Some((b, l)) = program(d, u) else {
                continue;
            };
            programs.push(n);
            assert_eq!(b.params.len(), l.args.len(), "{}", b.entry);
            for (p, a) in b.params.iter().zip(&l.args) {
                let own = array(b, p.name);
                let has = before.entry(place(a)).or_insert_with(|| own.clone());
                assert_eq!(*has, own, "{}: {} has two arrays", b.entry, p.name);
            }
        }
        let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
            as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
        };
        let made = merge(p, &picture_merging, &one).unwrap_or_else(|e| panic!("{e:?}"));
        let how = &made.how[at];
        let units: BTreeSet<usize> = programs.iter().map(|n| how.now_in[*n]).collect();
        assert_eq!(units.len(), 1, "the encoder is cut: {:?}", how.cuts);
        let now = |((b, at), a): (At, _)| Some(((how.buffers[b.0 as usize]?, at), a));
        Joined {
            arrays: before.into_iter().filter_map(now).collect(),
            unit: units.into_iter().next().expect("a unit"),
            parts: programs.len(),
            plans: made.plans,
            at,
        }
    }

    fn unit(&self) -> &UnitWire {
        &self.plans.deployment.plans[self.at].units[self.unit]
    }

    fn module(&self) -> Module {
        let arrays = self.arrays.iter().map(|((b, at), a)| ArrayAt {
            buffer: *b,
            offset: *at,
            array: a.clone(),
        });
        let arrays = BufferArrays {
            arrays: arrays.collect(),
        };
        let mesh = MeshShape {
            chips: PARTS as u64,
        };
        let (d, plan, unit) = (&self.plans.deployment, self.at as u64, self.unit as u64);
        let made = emit(d, plan, unit, &arrays, mesh, &plain());
        made.unwrap_or_else(|why| panic!("no text: {why:?}"))
    }

    fn question(&self) -> String {
        let origin = self.plans.origins[self.unit().contract.0 as usize].as_ref();
        let join = origin.and_then(|o| o.join.as_ref()).expect("a joined unit");
        let buffers = self.plans.deployment.plans[self.at].frame.buffers.len();
        question_of(join, buffers as u64).expect("a question")
    }

    /// What argument `slot` of the launch holds: a weight's tensor, the picture or its rows.
    fn holds(&self, v: &WithPictures, slot: usize) -> String {
        let c = &self.plans.deployment.contracts[self.unit().contract.0 as usize];
        let at = place(&c.events[0].launches[0].args[slot]);
        if self.arrays[&at].element == ElementWire::U8 {
            return "picture".into();
        }
        let homes = &self.plans.plans[self.at].homes;
        let home = homes.iter().find(|h| h.2 == at.0).map(|h| &h.1);
        let Some(Home::Value(n, _)) = home else {
            panic!("argument {slot} holds {home:?}")
        };
        if *n == v.vision.rows.0 {
            return "rows".into();
        }
        let mut all = v.vision.weights.iter().zip(tensors(&v.vision.config));
        let named = all.find(|(w, _)| w.0 == *n);
        let named = named.unwrap_or_else(|| panic!("argument {slot} is node {n}"));
        named.1.name
    }
}

/// **One text for eight chips**, with one gather for the keys and one for the values of a layer and
/// one for the last rows, and one sum over the chips, by which chip 0's patches go to all.
#[test]
fn the_cut_encoder_has_one_text() {
    let layers = LAYERS.1 as usize;
    let mut read = config(&TEXT).expect("a config");
    let v = WithPictures::read(&mut read).unwrap_or_else(|e| panic!("{e:?}"));
    let j = Joined::of(of_the_target());
    let module = j.module();
    let text = String::from_utf8(module.text()).expect("a text");
    let count = |op: &str| text.matches(&format!("stablehlo.{op}")).count();
    println!(
        "TEXT {layers} layers: {} programs, {} gathers, {} sums, {} products, {} letters",
        j.parts,
        count("all_gather"),
        count("all_reduce"),
        count("dot_general"),
        text.len()
    );
    assert_eq!(count("all_gather"), 2 * layers + 1);
    assert_eq!(count("all_reduce"), 1);
    // Six products a layer, two of them for each of the two runs of an attention, and the two outer
    // ones: as many as in the text whose cut the lowering makes.
    assert_eq!(count("dot_general"), layers * (6 + 4) + 2);
    let mut said = String::new();
    let gives = module.gives.iter().map(|g| match g.into {
        ProgramResultWire::Fresh(slot) => ("gives", slot, &g.array),
        ProgramResultWire::InPlace(at) => ("gives", module.takes[at as usize].slot, &g.array),
    });
    let takes = module.takes.iter().map(|t| ("takes", t.slot, &t.array));
    for (does, slot, a) in takes.chain(gives) {
        let chip = match a.place {
            ProgramPlaceWire::OnChip(c) => c.to_string(),
            _ => "all".into(),
        };
        let shape: Vec<String> = a.shape.iter().map(u64::to_string).collect();
        let mut of = j.holds(&v, slot as usize);
        if (does, &of[..]) == ("takes", "rows") {
            of = "kept".into();
        }
        let shape = shape.join(",");
        writeln!(said, "{does} {slot} {chip} {of} {:?} {shape}", a.element).expect("words");
    }
    // Chip 0 has the picture, the store and each weight once, and leaves the rows.
    let mine = |l: &&str| matches!(l.split(' ').nth(2), Some("0" | "all"));
    let mut has: Vec<&str> = said
        .lines()
        .filter(mine)
        .filter_map(|l| l.split(' ').nth(3))
        .collect();
    has.sort_unstable();
    let mut wanted: Vec<String> = tensors(&v.vision.config)
        .into_iter()
        .map(|t| t.name)
        .collect();
    wanted.extend(["kept".into(), "picture".into(), "rows".into()]);
    wanted.sort();
    assert_eq!(has, wanted);
    let Some(folder) = std::env::var_os("CORAL_PICTURE_TEXT") else {
        return;
    };
    let folder = std::path::Path::new(&folder);
    for (end, what) in [
        ("mlir", &text),
        ("args", &said),
        ("question", &j.question()),
    ] {
        std::fs::write(folder.join(format!("encoder-{layers}.{end}")), what).expect("a file");
    }
}
