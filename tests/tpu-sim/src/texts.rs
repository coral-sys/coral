//! **The program of every launch of a small model's plans** ([`all_of`]): the emitter's own text of
//! each unit, for eight chips. The plans are built once with a stand-in for each digest, the units
//! are given to the emitter, and from then on a launch names the SHA-256 of its text
//! ([`digest_in`]).
//!
//! A launch goes by its program's name, so units of one name have to have one text.
use crate::small::SmallModel;
use crate::table::KIND;
use coral_lowering_stablehlo::emit;
use coral_lowering_stablehlo::head::program_of;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::{
    ArgWire, ContractWire, DeploymentWire, DeviceKindWire, FrameWire, LaunchWire, OperandWire,
    RewriteWire, UnitWire, VarWire, ViewWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_plan_schema::program::ProgramPlaceWire::{OnChip, Whole};
use coral_plan_schema::program::{
    ProgramPlaceWire, ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramResultWire,
    ProgramWire,
};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::Plans;
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};

/// The chips of the mesh.
pub const CHIPS: u32 = 8;

/// A program: its name in the table, the emitter's text, and what it takes and gives.
#[derive(Clone, Debug)]
pub struct Emitted {
    /// Its name.
    pub name: &'static str,
    /// The StableHLO text.
    pub text: String,
    /// The text's SHA-256.
    pub sha256: [u8; 32],
    /// What a launch of it takes and gives.
    pub wire: ProgramWire,
    /// The merged units that it is the program of, each by its question
    /// (`coral_kernel_tpu::programs::question`); none for the program of one kernel.
    pub asked: Vec<String>,
    /// Which of the results that a chip has are copies of one value, one on each chip (`copies`).
    pub copies: Vec<usize>,
    /// The tables of a step that it takes, by the names that kernels have for them, and which of a
    /// chip's arguments each is.
    pub tables: Vec<(&'static str, usize)>,
}

/// Every program of `M`, in the order of their names.
///
/// # Panics
/// The emitter refuses a unit, or gives two units of one program two texts: with the words of each.
pub fn all_of<M: SmallModel>() -> &'static [Emitted] {
    M::emitted()
        .get_or_init(|| M::made().unwrap_or_else(|e| panic!("no programs:\n{}", e.join("\n"))))
}

/// The digest that a launch of `M`'s program `name` has. Before [`all_of`] was asked it is a
/// stand-in, which no text has.
#[must_use]
pub fn digest_in<M: SmallModel>(name: &str) -> Option<[u8; 32]> {
    let listed = M::PROGRAMS.iter().flat_map(|l| *l).any(|b| b.entry == name);
    match M::emitted().get() {
        Some(all) if !never_alone::<M>(name) => {
            all.iter().find(|p| p.name == name).map(|p| p.sha256)
        }
        _ => listed.then(|| stand_in(name)),
    }
}

/// Whether no unit has the program `name` alone ([`SmallModel::NEVER_ALONE`]).
fn never_alone<M: SmallModel>(name: &str) -> bool {
    M::NEVER_ALONE.iter().any(|stem| name.starts_with(stem))
}

pub(crate) fn stand_in(name: &str) -> [u8; 32] {
    sha256(format!("no text yet: {name}").as_bytes())
}

/// The plans of `M`, as a start of it makes them. A launch names the digest of its text, or the
/// stand-in for one where none was made yet.
///
/// # Panics
/// The builder makes none, with its word.
#[must_use]
pub fn plans<M: SmallModel>() -> Plans {
    let at = Placement {
        device_kind: KIND.into(),
        backend: "tpu:v5e".into(),
        devices: vec![1; M::RANKS],
        rows_per_page: M::PAGE_ROWS,
        pages: [M::PAGES]
            .into_iter()
            .chain(M::WINDOW.iter().flat_map(|w| vec![w.0; M::WINDOWS]))
            .collect(),
        slots: M::SLOTS,
        recurrent_states: M::STATES,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    M::plans_at(&M::model(), &M::catalog(), &at).unwrap_or_else(|e| panic!("no plans: {e}"))
}

/// The plans of `model`, cut as `cut` says, as the served targets have them made: on a device of
/// whole arrays. The served function takes no other number of pages than Llama's programs have, so
/// the call stands here once more.
///
/// # Errors
/// The builder's own word.
pub fn plans_cut(
    cut: &Parallelism<'_>,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(model, &cut.on_whole_arrays(), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// The outputs of `c` that lie in `buffer`: the graph's node of each, as the plan check holds the
/// binding of the unit, and its place in the buffer.
fn stored(d: &DeploymentWire, u: &UnitWire, buffer: BufferIxWire) -> BTreeSet<(String, ViewWire)> {
    let c = &d.contracts[u.contract.0 as usize];
    let of = c.outputs.iter().filter_map(|o| {
        let mut view = o.view.clone();
        if view.cells.iter().all(|x| x.buffer != buffer) {
            return None;
        }
        let cells = view.cells.iter_mut().chain(&mut view.write_units);
        cells.for_each(|x| x.buffer = BufferIxWire(0));
        // A node that the certificate has once for each rank is one value, whichever of them it is.
        // A part of a node keeps its number.
        let node = |body: u64| {
            let of = &u.binding.body_nodes[body as usize];
            let copied = matches!(d.cert[of.base.0 as usize], RewriteWire::Replicate { .. });
            (of.base, (!copied).then_some(of.sub))
        };
        let source = match &o.source {
            OperandWire::Input(at) => format!("{:?}", u.binding.inputs[*at as usize]),
            OperandWire::Body(at) => format!("{:?}", node(*at)),
            OperandWire::Carry { init, body, cont } => format!(
                "{:?} {:?} {cont:?}",
                u.binding.inputs[*init as usize],
                node(*body)
            ),
            OperandWire::Extended {
                init,
                body,
                count,
                own,
            } => format!(
                "{:?} {:?} up to {count:?} by {own:?}",
                u.binding.inputs[*init as usize],
                node(*body)
            ),
        };
        Some((source, view))
    });
    of.collect()
}

/// **Which of the results that a chip has are copies of one value**, by their places among them:
/// each chip's lies in a buffer of its own, and all of these buffers have copies of the same nodes
/// of the model's graph at the same places, by the certificate that the plan check holds. `wire` is
/// what the program of unit `unit` of plan `plan` gives.
pub(crate) fn copies(
    d: &DeploymentWire,
    plan: usize,
    unit: usize,
    wire: &ProgramWire,
) -> Vec<usize> {
    let u = &d.plans[plan].units[unit];
    let args = &d.contracts[u.contract.0 as usize].events[0].launches[0].args;
    let on = |chip: u32| -> Vec<&ProgramGivesWire> {
        let of = wire.gives.iter();
        of.filter(|g| !matches!(g.array.place, OnChip(other) if other != chip))
            .collect()
    };
    let chips: Vec<_> = (0..wire.mesh).map(on).collect();
    let is_copy = |at: &usize| {
        let whole = chips.iter().all(|of| of[*at].array.place == Whole);
        let of_rank = |of: &Vec<&ProgramGivesWire>| {
            let slot = match of[*at].into {
                ProgramResultWire::InPlace(argument) => wire.takes[argument as usize].slot,
                ProgramResultWire::Fresh(slot) => slot,
            };
            // Parts of one buffer, each behind the one before, are no copies.
            match (of[*at].array.place, place(&args[slot as usize])) {
                (OnChip(_), Some((buffer, offset))) => (offset, stored(d, u, buffer)),
                _ => (0, BTreeSet::new()),
            }
        };
        let first = of_rank(&chips[0]);
        whole || !first.1.is_empty() && chips.iter().all(|of| of_rank(of) == first)
    };
    (0..chips[0].len()).filter(is_copy).collect()
}

/// The program and the launch of a unit. `None`: a copy between host and device, or the host's own
/// work.
fn runs<M: SmallModel>(
    d: &DeploymentWire,
    plan: usize,
    unit: usize,
) -> Option<(&'static Binary, &LaunchWire)> {
    let contract = d.plans[plan].units[unit].contract.0 as usize;
    let mut launches = d.contracts[contract]
        .events
        .iter()
        .flat_map(|e| &e.launches);
    let l = launches.find(|l| {
        let kind = &d.devices[l.device as usize].kind;
        l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
    })?;
    let programs: Vec<&'static Binary> = M::PROGRAMS.concat();
    let named = programs
        .iter()
        .find(|b| digest_in::<M>(b.entry).is_some_and(|own| own[..] == l.digest[..]));
    Some((*named.expect("a program of the table"), l))
}

/// The bytes of a buffer where every count is at its most.
fn bytes_of(f: &FrameWire, b: BufferIxWire) -> i64 {
    let b = &f.buffers[b.0 as usize];
    let tiles = &f.allocs[b.alloc as usize].tiles;
    let own = tiles.iter().skip(b.first as usize).take(b.count as usize);
    own.map(|t| {
        let term = |(n, v): &(i64, VarWire)| match v {
            VarWire::Param(p) => n * f.params[p.0 as usize].1,
            other => panic!("a size by {other:?}"),
        };
        t.constant + t.terms.iter().map(term).sum::<i64>()
    })
    .sum()
}

/// What the host writes for a step, by the names that the programs have for it: its rows' tokens
/// and positions, or the row of a picture that each stands for and the end of what it reads, their
/// places in the pool and what each is to be sampled by; the lengths and first
/// rows of its requests, how many places a request has on the pages that a store with a window
/// still lists, and their states.
const OF_THE_HOST: [&str; 15] = [
    "leaf",
    "src",
    "tok",
    "at",
    "high",
    "pos",
    "slots",
    "words",
    "pick_rows",
    "lens",
    "listed",
    "starts",
    "from",
    "to",
    "has",
];

/// Whether the argument `name` with the array `a` is the page table of a step. A weight may be
/// called a table too.
fn is_page_table(name: &str, a: &ProgramArrayWire) -> bool {
    name == "table" && a.element == ElementWire::I32
}

/// The name of each table that a program of plan `plan` is given of the host, by its buffer and its
/// first byte there.
pub(crate) fn table_names<M: SmallModel>(
    d: &DeploymentWire,
    plan: usize,
) -> BTreeMap<(BufferIxWire, u64), &'static str> {
    let units = 0..d.plans[plan].units.len();
    let runs = units.filter_map(|unit| runs::<M>(d, plan, unit));
    let given = runs.flat_map(|(b, l)| {
        let begins = |stems: &[&str]| stems.iter().any(|stem| b.entry.starts_with(stem));
        let feeds = begins(&["all8_feed_", "dealt8_feed_"]);
        let slid = begins(&[
            "all8_attend_slid_",
            "all8_attend_group_slid_",
            "all8_keep_slid_",
        ]);
        let of = l.args.iter().zip(b.params).zip(M::arrays(b));
        of.map(move |((arg, p), a)| ((feeds, slid), arg, p, a))
    });
    let tables =
        given.filter(|(_, _, p, a)| OF_THE_HOST.contains(&p.name) || is_page_table(p.name, a));
    // The words that say which rows are fed have the name that a recurrent step has for others, and
    // a store with a window has tables of its own.
    let named = tables.filter_map(|((feeds, slid), arg, p, _)| {
        let name = match (feeds, slid, p.name) {
            (true, _, "leaf") | (_, _, "at") => "tok",
            (true, _, "has") => "fed",
            (_, true, "table") => "window_table",
            (_, true, "slots") => "window_slots",
            (_, false, "listed") => "lens",
            (_, _, name) => name,
        };
        Some((place(arg)?, name))
    });
    named.collect()
}

/// The buffer of a pointer, and the byte that it names there.
fn place(arg: &ArgWire) -> Option<(BufferIxWire, u64)> {
    let ArgWire::Ptr { buffer, offset } = arg else {
        return None;
    };
    Some((*buffer, u64::try_from(offset.linear.constant).ok()?))
}

/// Which of a chip's arguments are tables of the host, of the program of unit `unit`, by `names`
/// ([`table_names`]).
pub(crate) fn tables(
    d: &DeploymentWire,
    (plan, unit): (usize, usize),
    wire: &ProgramWire,
    names: &BTreeMap<(BufferIxWire, u64), &'static str>,
) -> Vec<(&'static str, usize)> {
    let contract = d.plans[plan].units[unit].contract.0 as usize;
    let args = &d.contracts[contract].events[0].launches[0].args;
    let own = wire.takes.iter();
    let own = own.filter(|t| !matches!(t.array.place, OnChip(chip) if chip != 0));
    let named = own.enumerate().filter_map(|(at, t)| {
        let name = names.get(&place(&args[t.slot as usize])?)?;
        Some((*name, at))
    });
    named.collect()
}

/// The tables by which the contract `c` of the program `b` speaks of a window, which no program is
/// given: all lengths, the first page that each request still lists, and the first position that
/// each row sees. Each by where its words stand in the ports.
fn tables_of_a_window(
    c: &ContractWire,
    b: &Binary,
) -> BTreeMap<(BufferIxWire, u64), ProgramArrayWire> {
    let number = |name: &str| {
        let of = b.consts.iter().find(|c| c.0 == name);
        of.unwrap_or_else(|| panic!("{} has no {name}", b.entry)).1
    };
    let by_row = |w: &WordWire| w.index.terms == [(1, VarWire::Dim(0))];
    let mut all = BTreeMap::new();
    for port in c.inputs.iter().filter(|p| p.pin.is_some()) {
        let members = &port.members.words;
        if !members.iter().any(|(_, w)| by_row(w)) {
            continue;
        }
        let page = i64::try_from(number("PAGE")).expect("a size");
        let counted = members.iter().filter(|(n, w)| *n == 1 || by_row(w));
        let firsts = port.view.guards.iter().flat_map(|g| &g.words);
        for (_, w) in counted.chain(firsts.filter(|(n, _)| *n == -page)) {
            let at = u64::try_from(w.index.constant * 4).expect("a place in the buffer");
            let rows = if by_row(w) { "ROWS" } else { "REQUESTS" };
            let array = ProgramArrayWire {
                element: ElementWire::I32,
                shape: vec![number(rows) as u64],
                place: Whole,
            };
            all.insert((w.buffer, at), array);
        }
    }
    all
}

/// Where an array lies whose place the programs' slots name so: each has a chip's number, or none.
/// One that the slots of all chips name, or none but slots without a number, is one value, whole on
/// every chip. One that a single chip's slots name is that chip's, though another program takes it
/// without a number: a choice that each chip gives and that is read once. That program has no text
/// alone. `None`: the slots of some chips have it and not those of others.
fn lies(slots: &[ProgramPlaceWire]) -> Option<ProgramPlaceWire> {
    let mut numbered = slots.iter().filter(|s| **s != Whole);
    let Some(first) = numbered.next() else {
        return slots.first().copied();
    };
    if numbered.all(|s| s == first) {
        return Some(*first);
    }
    let all = (0..CHIPS).all(|chip| slots.contains(&OnChip(chip)));
    (all && slots.iter().all(|s| matches!(s, Whole | OnChip(_)))).then_some(Whole)
}

/// The array under every pointer that a program of plan `plan` is given, or why there is none:
/// another program has another array there, or it is no whole value. The tables of a step lie side
/// by side in one buffer, the chips' parts of a pool that is dealt to them one behind the other,
/// and every other array is all of its own.
pub(crate) fn buffer_arrays<M: SmallModel>(
    d: &DeploymentWire,
    plan: usize,
) -> Result<BufferArrays, String> {
    let mut all: BTreeMap<(BufferIxWire, u64), ProgramArrayWire> = BTreeMap::new();
    let mut slots: BTreeMap<(BufferIxWire, u64), Vec<ProgramPlaceWire>> = BTreeMap::new();
    for unit in 0..d.plans[plan].units.len() {
        if let Some((b, launch)) = runs::<M>(d, plan, unit) {
            for (arg, a) in launch.args.iter().zip(M::arrays(b)) {
                if let Some(at) = place(arg) {
                    slots.entry(at).or_default().push(a.place);
                }
            }
        }
    }
    for unit in 0..d.plans[plan].units.len() {
        let Some((b, launch)) = runs::<M>(d, plan, unit) else {
            continue;
        };
        for ((arg, p), mut a) in launch.args.iter().zip(b.params).zip(M::arrays(b)) {
            let no = |why: String| format!("plan {plan} unit {unit} ({}): {why}", b.entry);
            let (buffer, offset) = match arg {
                ArgWire::Ptr { buffer, offset }
                    if offset.words.is_empty()
                        && offset.linear.terms.is_empty()
                        && offset.linear.constant >= 0 =>
                {
                    (*buffer, offset.linear.constant as u64)
                }
                other => return Err(no(format!("no array at one place: {other:?}"))),
            };
            let long = a.shape.iter().product::<u64>() * a.element.bytes();
            let bytes = bytes_of(&d.plans[plan].frame, buffer) as u64;
            // What the host writes for a step, and nothing else, lies beside others. Its page table
            // is alone in a buffer, and a step of few requests has the first rows of it.
            let beside = OF_THE_HOST.contains(&p.name) || is_page_table(p.name, &a);
            let dealt = match a.place {
                OnChip(chip) => {
                    (offset, long * u64::from(CHIPS)) == (u64::from(chip) * long, bytes)
                }
                _ => false,
            };
            let beside = beside || dealt;
            let named = slots.get(&(buffer, offset)).and_then(|s| lies(s));
            a.place = named.ok_or_else(|| {
                no(format!(
                    "{}: buffer {} is some chips' alone",
                    p.name, buffer.0
                ))
            })?;
            if offset + long > bytes || !beside && (offset, long) != (0, bytes) {
                return Err(no(format!(
                    "{} is {a:?} at {offset} of {bytes} bytes",
                    p.name
                )));
            }
            let has = all.entry((buffer, offset)).or_insert_with(|| a.clone());
            if *has != a {
                return Err(no(format!(
                    "buffer {} at {offset}: {has:?} and {a:?}",
                    buffer.0
                )));
            }
        }
        let contract = &d.contracts[d.plans[plan].units[unit].contract.0 as usize];
        for (at, a) in tables_of_a_window(contract, b) {
            let has = all.entry(at).or_insert_with(|| a.clone());
            if *has != a {
                return Err(format!(
                    "plan {plan} unit {unit} ({}): {at:?} is {has:?} and {a:?}",
                    b.entry
                ));
            }
        }
    }
    let arrays = all.into_iter().map(|((buffer, offset), array)| ArrayAt {
        buffer,
        offset,
        array,
    });
    Ok(BufferArrays {
        arrays: arrays.collect(),
    })
}

/// The program of every launch, or every reason why there is none.
pub(crate) fn emitted<M: SmallModel>() -> Result<Vec<Emitted>, Vec<String>> {
    let plans = plans::<M>();
    let d = &plans.deployment;
    let mesh = MeshShape {
        chips: u64::from(CHIPS),
    };
    let (mut made, mut wrong) = (BTreeMap::<&str, Emitted>::new(), BTreeSet::new());
    for q in 0..d.plans.len() {
        let arrays = match buffer_arrays::<M>(d, q) {
            Ok(arrays) => arrays,
            Err(why) => {
                wrong.insert(why);
                continue;
            }
        };
        let names = table_names::<M>(d, q);
        for unit in 0..d.plans[q].units.len() {
            let Some((b, _)) = runs::<M>(d, q, unit) else {
                continue;
            };
            match emit(d, q as u64, unit as u64, &arrays, mesh, &M::calls()) {
                Ok(_) if never_alone::<M>(b.entry) => {
                    wrong.insert(format!("{}: a text of its own", b.entry));
                }
                Err(_) if never_alone::<M>(b.entry) => {}
                Ok(module) => {
                    let text = String::from_utf8(module.text()).expect("a text is UTF-8");
                    let sha256 = sha256(text.as_bytes());
                    let wire = program_of(&text, sha256).expect("its own head");
                    let copies = copies(d, q, unit, &wire);
                    let one = made.entry(b.entry).or_insert_with(|| Emitted {
                        name: b.entry,
                        asked: vec![],
                        copies: copies.clone(),
                        tables: tables(d, (q, unit), &wire, &names),
                        wire,
                        text,
                        sha256,
                    });
                    if one.sha256 != sha256 {
                        wrong.insert(format!("{}: two texts", b.entry));
                    }
                    // Another layer may give a value to one rank that this one gives to all: what
                    // all layers have as copies is compared.
                    one.copies.retain(|at| copies.contains(at));
                }
                Err(why) => {
                    wrong.insert(format!("{}: {why:?}", b.entry));
                }
            }
        }
    }
    for b in M::PROGRAMS.iter().flat_map(|l| *l) {
        let is_wanted = M::launches_all() && !never_alone::<M>(b.entry);
        if is_wanted && !made.contains_key(b.entry) {
            wrong.insert(format!("{}: no text", b.entry));
        }
    }
    if wrong.is_empty() {
        Ok(made.into_values().collect())
    } else {
        Err(wrong.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::DeepSeekInRanks;
    use crate::small::LlamaInRanks;

    /// One value for all chips where the slots of all chips name it, or slots without a number
    /// alone; a chip's own where no other chip's slot does; and no array where some chips' slots
    /// do.
    #[test]
    fn a_value_that_all_chips_name_is_one() {
        let all: Vec<_> = (0..CHIPS).map(OnChip).collect();
        assert_eq!(lies(&all), Some(Whole));
        assert_eq!(lies(&[&all[..], &[Whole]].concat()), Some(Whole));
        assert_eq!(lies(&[Whole, Whole]), Some(Whole));
        assert_eq!(lies(&[OnChip(0), Whole]), Some(OnChip(0)));
        assert_eq!(lies(&[OnChip(3), OnChip(3)]), Some(OnChip(3)));
        assert_eq!(lies(&all[1..]), None);
        assert_eq!(lies(&[]), None);
    }

    /// Every program of the table of `M` has a text, one, and a launch names it; one that no unit
    /// has alone has a stand-in.
    fn each_has_its_text<M: SmallModel>(alone: usize) {
        let all = all_of::<M>();
        let listed = M::PROGRAMS.iter().map(|l| l.len()).sum::<usize>();
        println!("{}: {} texts of {listed} programs", M::NAME, all.len());
        assert_eq!((all.len(), all.is_empty()), (listed - alone, false));
        for p in all {
            assert_eq!(digest_in::<M>(p.name), Some(sha256(p.text.as_bytes())));
            assert_eq!(p.wire.mesh, CHIPS);
        }
        let mut names = M::PROGRAMS.iter().flat_map(|l| *l).map(|b| b.entry);
        let stands_in = |name: &&str| digest_in::<M>(name) == Some(stand_in(name));
        assert_eq!(names.by_ref().filter(stands_in).count(), alone);
        // Planted: a program of the served table.
        assert_eq!(digest_in::<M>("all8_add_w4096_r32_bf16"), None);
    }

    #[test]
    fn every_program_has_its_text() {
        each_has_its_text::<LlamaInRanks>(0);
        // The experts alone, for each step size.
        each_has_its_text::<DeepSeekInRanks>(14);
    }
}
