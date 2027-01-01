//! **The texts of the programs that a model's plans launch on a mesh of chips**, counted: each unit
//! goes through the StableHLO lowering, for the eight chips of a mesh. A model brings its plans
//! ([`Mesh`]), cut into eight ranks: each buffer lies on the chip of its rank ([`Ranks`]), and the
//! arrays follow from the programs' own lists. Nothing here judges a number: a text that is there
//! may still compute a wrong word.
//!
//! With `CORAL_MESH_TEXTS` set to a folder each count has a folder in it: `order-<rows>`, the
//! launches of a step plan and its arrays, `texts/<sha256>.mlir`, `names` (a line
//! `<program> <sha256>`, as `tpubuild --names` reads it; `names-incomplete` where a program has no
//! text), `slots`, the names of each program's arguments, and `programs`, what each takes and
//! gives. A count of merged units has `chains` too: how the parts of each are wired, which
//! `run_merged.py` of the lowering's `tests/run` holds the merged text against, and `contracts`,
//! the joined contract of each unit.
#[path = "mesh_contracts.rs"]
mod mesh_contracts;
#[path = "mesh_fit.rs"]
mod mesh_fit;
#[path = "mesh_texts_controls.rs"]
mod mesh_texts_controls;
#[path = "mesh_targets.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_targets;

use crate::mesh_rank_texts::{operator_of, slot_of, Ranks};
use coral_kernel_tpu::binaries::ALL;
use coral_kernel_tpu::declared::{all_codes, table_digest_of};
use coral_kernel_tpu::pools::{dealt, v6e, MAX_SLOTS, SLOTS_4_2};
use coral_kernel_tpu::programs::{digest_for, question_of, V5E, V6E};
use coral_lowering_stablehlo::calls::{pinned, plain, plain_on, CallRole, Generation, PinnedCalls};
use coral_lowering_stablehlo::emit::NormInput;
use coral_lowering_stablehlo::head::program_of;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_lowering_stablehlo::builder::finished::NotedModule;
use coral_lowering_stablehlo::checked::unit::text::{refused_by_its_lines, TextRefusal};
use coral_lowering_stablehlo::checked::unit::{refusals as unit_refusals, Unchecked, WhoHasWhat};
use coral_lowering_stablehlo::ir::{BinaryOperation, Element, Instruction, Operation, Type, Val};
use coral_lowering_stablehlo::meaning::readings::{
    byte_bounds, is_power_format, is_weight_format, word_bounds,
};
use coral_lowering_stablehlo::{emit, emit_with_notes, Module, EmitError};
use coral_plan_program_head::check_head;
use coral_device_tpu::ProgramVendor;
use coral_plan_schema::binary::{Binary, BinaryParam, BinaryParamKind};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{
    ArgWire, AssertWire, BodyNodeWire, ContractWire, DeviceKindWire, FrameWire, LaunchWire,
    LinearWire, OperandWire, VarWire, DeploymentWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::program::ProgramPlaceWire::Whole;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramWire};
use coral_planner_lm::merge::{merge, HowFar, PlanMerged};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_tcb::digest::sha256;
use coral_test_plans::read::checked;
use coral_device_tpu_vendor::TpuVendor;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use mesh_fit::Fit;

/// A String takes all that is written to it.
const TAKES_ALL: &str = "a String takes all";

/// A model's plans on the mesh.
pub struct Mesh {
    /// The plans.
    pub plans: Plans,
    /// The program of a launch: [`listed`], but for a test's own.
    pub launched: fn(&LaunchWire) -> Option<&'static Binary>,
    /// The chips that the plans are for, by the word of the kernel library.
    pub chips: &'static str,
    /// What the target's norms compute on behind a rounded sum.
    pub norms: NormInput,
}

/// What the norms of target `name` compute on behind a rounded sum.
pub fn norms_of(name: &str) -> NormInput {
    let of = mesh_targets::target(name).unwrap_or_else(|why| panic!("{why}"));
    of.norms
}

/// How many norms of `m` square a sum in f32, and how many one that was rounded and taken to f32
/// again: by the steps of the text alone, whatever the builder noted.
fn norms_of_sums(m: &Module) -> (usize, usize) {
    let mut made: Vec<Option<&Instruction>> = m.inputs.iter().map(|_| None).collect();
    for s in &m.steps {
        made.extend(s.results.iter().map(|_| Some(s)));
    }
    let of = |v: &Val| made[v.0 as usize];
    let is = |s: &Instruction, op: &Operation| s.op == *op;
    let (sum, times) = (BinaryOperation::Add, BinaryOperation::Multiply);
    let (sum, times) = (Operation::Binary(sum), Operation::Binary(times));
    let (mut before, mut rounded) = (0, 0);
    let squares = m
        .steps
        .iter()
        .filter(|s| is(s, &times) && s.operands[0] == s.operands[1]);
    for square in squares {
        // A row of several places is squared as so many lines.
        let squared = match of(&square.operands[0]) {
            Some(s) if is(s, &Operation::Reshape) => of(&s.operands[0]),
            other => other,
        };
        let Some(rows) = squared else {
            continue;
        };
        let under = |s: &Instruction| of(&s.operands[0]).filter(|_| is(s, &Operation::Convert));
        if is(rows, &sum) {
            before += 1;
        } else if under(rows).and_then(under).is_some_and(|s| is(s, &sum)) {
            rounded += 1;
        }
    }
    (before, rounded)
}

/// An array's place in a plan: its buffer, and its first byte there.
pub(crate) type At = (BufferIxWire, u64);
/// The arrays of a plan by their places.
pub(crate) type Arrays = BTreeMap<At, ProgramArrayWire>;

fn hex(digest: &[u8]) -> String {
    digest.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").expect(TAKES_ALL);
        s
    })
}

/// What a unit is to a chip.
pub(crate) enum Runs<'a> {
    /// The program, and its launch.
    Program(&'static Binary, &'a LaunchWire),
    /// A copy between host and device, or the host's own work: no program.
    NoProgram,
}

/// The program that a launch names by the digest that the kernel library has for its name.
pub fn listed(l: &LaunchWire) -> Option<&'static Binary> {
    let name = all_codes().find(|c| c.1[..] == l.digest[..])?.0;
    let all = ALL.iter().flat_map(|l| l.iter()).copied();
    all.into_iter().find(|b| b.entry == name)
}

/// Whether a unit launches a program, and which.
pub(crate) fn runs(mesh: &Mesh, plan: usize, unit: usize) -> Runs<'_> {
    let d = &mesh.plans.deployment;
    let contract = &d.contracts[d.plans[plan].units[unit].contract.0 as usize];
    let launches = || contract.events.iter().flat_map(|e| &e.launches);
    let on_device = |l: &&LaunchWire| {
        let kind = &d.devices[l.device as usize].kind;
        l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
    };
    let Some(l) = launches().find(on_device) else {
        return Runs::NoProgram;
    };
    assert_eq!(launches().count(), 1, "plan {plan} unit {unit}: one launch");
    let none = || panic!("plan {plan} unit {unit}: no program {}", hex(&l.digest));
    Runs::Program((mesh.launched)(l).unwrap_or_else(none), l)
}

/// The operators of the programs, as their names begin.
const STEMS: &[&str] = &[
    "add",
    "angles",
    "attend",
    "attend_latent",
    "attend_group",
    "attend_group_slid",
    "attend_own_heads",
    "attend_scaled",
    "attend_slid",
    "attention_gate",
    "cut_gates",
    "embed",
    "embed_auxiliary",
    "embed_none_auxiliary",
    "embed_by_rows",
    "embed_fed",
    "embed_fed_by_rows",
    "experts",
    "experts_shared",
    "feed_once",
    "gate",
    "gelu_gate",
    "head_norm",
    "heads_greedy",
    "heads_greedy_unfed",
    "heads_once",
    "heads_sampled",
    "keep",
    "keep_own_head",
    "keep_slid",
    "last_norm",
    "latent_in",
    "norm",
    "norm_plus_one",
    "norm_queries",
    "picked_heads_greedy",
    "picked_heads_greedy_unfed",
    "picked_heads_once",
    "picked_heads_sampled",
    "product",
    "products",
    "products_summed",
    "routes",
    "scale",
    "turn",
    "turn_first",
];

/// How many picks a plan keeps from step to step, at every step size.
const KEPT: u64 = v6e::REQUESTS as u64;

/// The operator of a program: the longest that its name begins with.
fn stem(b: &Binary) -> &'static str {
    let name = operator_of(b.entry);
    let is = |s: &&&str| {
        name.strip_prefix(**s)
            .is_some_and(|rest| rest.starts_with('_'))
    };
    let found = STEMS.iter().filter(is).max_by_key(|s| s.len());
    found.unwrap_or_else(|| panic!("{}: no arrays are known", b.entry))
}

/// The number that a program was made for.
pub fn number(b: &Binary, name: &str) -> u64 {
    let of = b.consts.iter().find(|c| c.0 == name);
    of.unwrap_or_else(|| panic!("{} has no {name}", b.entry)).1 as u64
}

/// How many picks chip 0 keeps of a step for the next one, by the width of the model whose head it
/// is: as many as the target has requests.
fn kept(b: &Binary) -> u64 {
    match number(b, "K") {
        5376 => SLOTS_4_2 as u64,
        _ => KEPT,
    }
}

/// The shape of a program's argument, or of a rank's in a program over ranks, as the lists of the
/// kernel library say it, but that a row has its numbers in one dimension: the programs that share
/// a value cut it into heads differently.
fn shape(b: &Binary, name: &str) -> Vec<u64> {
    let n = |name: &str| number(b, name);
    let r = n("ROWS");
    let row = |width| vec![r, width];
    let heads = |head: &str| row(n("HEADS") * n(head));
    // Where chip 0 alone has the token, the arrays are the same.
    let of = match stem(b) {
        "embed_fed" => "embed",
        "heads_once" | "heads_greedy" => "heads_sampled",
        "picked_heads_once" | "picked_heads_greedy" => "picked_heads_sampled",
        // Each chip gets the token, as from the sampler.
        "heads_greedy_unfed" => "heads_sampled",
        "picked_heads_greedy_unfed" => "picked_heads_sampled",
        // Each chip has the token there, in an array of its own.
        "embed_fed_by_rows" => "embed_by_rows",
        // A step with a picture: the text's arrays, and the ends of its groups.
        "attend_group" | "attend_group_slid" => "attend_slid",
        of => of,
    };
    let unfed = stem(b).ends_with("_unfed");
    match (of, slot_of(name).0) {
        ("feed_once", "leaf" | "has" | "src" | "tok") => vec![r],
        // The picks that chip 0 keeps for the next step, of which a step writes the first, and what
        // the other chips have in their place.
        ("feed_once", "last") => vec![n("KEPT")],
        ("heads_sampled" | "picked_heads_sampled", "out") if of != stem(b) && !unfed => {
            vec![kept(b)]
        }
        // The head with its choice, and one whose rows a table names, which keeps them.
        ("heads_sampled" | "picked_heads_sampled", "w") => vec![n("N"), n("K")],
        ("heads_sampled" | "picked_heads_sampled", "words") => row(7),
        ("heads_sampled" | "picked_heads_sampled", "pos" | "out") => vec![r],
        ("heads_sampled", "x") | ("picked_heads_sampled", "k") => row(n("K")),
        ("picked_heads_sampled", "pick_rows") => vec![r],
        ("picked_heads_sampled", "x") => vec![n("OF_ROWS"), n("K")],
        ("products_summed", "x") => row(n("K")),
        ("products_summed", "w") => vec![n("N"), n("K")],
        ("products_summed", "y") => row(n("N")),
        ("embed" | "embed_by_rows", "tok")
        | ("angles", "pos")
        | ("keep" | "keep_slid" | "keep_own_head", "slots") => vec![r],
        ("embed_auxiliary" | "embed_none_auxiliary", "tok" | "at") => vec![r],
        ("embed_auxiliary" | "embed_none_auxiliary", "out") => row(n("WIDTH")),
        ("embed_auxiliary", "kept") => vec![n("UNITS") * n("AUXILIARY"), n("WIDTH")],
        ("attend_slid", "high") => vec![r],
        ("embed" | "embed_auxiliary" | "embed_none_auxiliary", "table") => {
            vec![n("VOCAB"), n("WIDTH")]
        }
        // The rows that one chip has.
        ("embed_by_rows", "held") => vec![n("HELD"), n("WIDTH")],
        ("scale" | "gelu_gate", _) => row(n("WIDTH")),
        ("embed" | "embed_by_rows", "out") | ("norm", "x" | "y") => row(n("WIDTH")),
        ("angles", "table") => vec![n("TABLE_ROWS"), 2 * n("HALF")],
        // Where the turn is by pairs, each angle stands there once.
        ("angles", "cos" | "sin") if b.entry.starts_with("dealt8_") => row(n("HALF")),
        ("angles", "cos" | "sin") => row(2 * n("HALF")),
        ("norm" | "last_norm", "w") => vec![n("WIDTH")],
        ("last_norm", "a" | "b" | "y") => row(n("WIDTH")),
        ("norm_plus_one" | "norm_queries" | "head_norm", "w") => vec![n("HEAD")],
        ("norm_queries" | "cut_gates", "x") => row(2 * n("HEADS") * n("HEAD")),
        ("norm_plus_one" | "head_norm" | "turn" | "turn_first", "x" | "y") => heads("HEAD"),
        ("norm_queries", "y") | ("head_norm" | "cut_gates", "gate") => heads("HEAD"),
        ("add", _) | ("gate", _) | ("attention_gate", _) => row(n("WIDTH")),
        ("product" | "products", "x") => row(n("K")),
        ("product" | "products", "w") => vec![n("N"), n("K")],
        ("product" | "products", "y") => row(n("N")),
        ("turn", "cos" | "sin") => row(n("HEAD")),
        ("turn_first", "cos" | "sin") => row(n("TURNED")),
        ("keep" | "keep_own_head" | "keep_slid", "k" | "v") => row(n("KV_HEADS") * n("HEAD")),
        ("keep" | "keep_slid" | "attend" | "attend_scaled" | "attend_slid", "pool") => {
            vec![n("PAGES"), n("PAGE"), 2, n("KV_HEADS"), n("HEAD")]
        }
        // A rank has one of the key heads.
        ("keep_own_head" | "attend_own_heads", "pool") => {
            vec![n("PAGES"), n("PAGE"), 2, 1, n("HEAD")]
        }
        ("attend" | "attend_scaled" | "attend_slid" | "attend_own_heads", "q" | "out") => {
            heads("HEAD")
        }
        ("attend" | "attend_scaled" | "attend_slid" | "attend_own_heads", "table") => {
            vec![n("REQUESTS"), n("TABLE_ROW")]
        }
        ("attend" | "attend_scaled" | "attend_slid" | "attend_own_heads", "lens" | "listed") => {
            vec![n("REQUESTS")]
        }
        ("attend" | "attend_scaled" | "attend_slid" | "attend_own_heads", "starts") => {
            vec![n("REQUESTS") + 1]
        }
        ("latent_in" | "attend_latent", own) => latent_shape(b, own),
        ("routes", "x") => row(n("K")),
        ("routes", "w") => vec![n("N"), n("K")],
        ("routes", "weights" | "ids") => row(n("TOP_K")),
        ("experts" | "experts_shared", "weights" | "ids") => row(n("TOP_K")),
        ("experts" | "experts_shared", "x" | "out") => row(n("HIDDEN")),
        // The shared block has another inner width and arrays of its own.
        ("experts_shared", "gate_up") => vec![n("EXPERTS"), 2, n("INNER"), n("HIDDEN")],
        ("experts_shared", "down") => vec![n("EXPERTS"), n("HIDDEN"), n("INNER")],
        ("experts_shared", "shared_gate" | "shared_up") => vec![n("SHARED"), n("HIDDEN")],
        ("experts_shared", "shared_down") => vec![n("HIDDEN"), n("SHARED")],
        // The shared expert is the last. Gate rows stand before up rows, so a cut of the inner
        // numbers is one of dimension 2.
        ("experts", "gate_up") => vec![n("EXPERTS") + 1, 2, n("INNER"), n("HIDDEN")],
        ("experts", "down") => vec![n("EXPERTS") + 1, n("HIDDEN"), n("INNER")],
        ("experts", "share") => vec![n("HIDDEN")],
        _ => panic!("{}: no array is known for {name}", b.entry),
    }
}

/// [`shape`] of what stands around an attention over latents. The positions of the pool lie in
/// pairs, as the pinned kernel takes them: laid one by one they would be copied in front of it.
fn latent_shape(b: &Binary, name: &str) -> Vec<u64> {
    let n = |name: &str| number(b, name);
    let (r, heads) = (n("ROWS"), n("HEADS"));
    match (stem(b), slot_of(name).0) {
        (_, "pool") => vec![n("PAGES"), n("PAGE") / 2, 2, n("CELL")],
        (_, "q") | ("latent_in", "out") => vec![r, heads * (n("NOPE") + n("ROPE"))],
        ("latent_in", "kv") => vec![r, n("LATENT") + n("ROPE")],
        ("latent_in", "w") => vec![n("LATENT")],
        ("latent_in", "freq") => vec![n("ROPE") / 2],
        ("latent_in", "cos" | "sin") => vec![r, n("ROPE") / 2],
        ("latent_in", "pos" | "slots") => vec![r],
        ("attend_latent", "w") => vec![heads * (n("NOPE") + n("VALUE")), n("LATENT")],
        ("attend_latent", "table") => {
            // The table has a row for each request that a server holds, not only for the step's.
            let dealt = b.entry.starts_with("dealt8_");
            let held = if dealt { dealt::REQUESTS } else { MAX_SLOTS };
            vec![held as u64, n("TABLE_ROW")]
        }
        ("attend_latent", "lens") => vec![n("REQUESTS")],
        ("attend_latent", "starts") => vec![n("REQUESTS") + 1],
        ("attend_latent", "out") => vec![r, heads * n("VALUE")],
        _ => panic!("{}: no array is known for {name}", b.entry),
    }
}

/// The arguments that are weights or tables of the model. Only they are floats at a program's
/// border: some programs copy rows, and the chips change bits of floats that nobody computed.
/// `held`, the embedding cut by its rows, is the head's weight too, and what a look-up gives of it
/// is scaled before it is kept anywhere.
const FLOATS: &[&str] = &[
    "a_log",
    "conv_weight",
    "down",
    "dt_bias",
    "gate_up",
    "held",
    "share",
    "shared_down",
    "shared_gate",
    "shared_up",
    "table",
    "w",
];

/// The arrays of a program's first `args` arguments, in their order. `on`: the chips that have the
/// so-and-so-manieth.
fn arrays_of(
    b: &Binary,
    args: usize,
    on: impl Fn(usize) -> ProgramPlaceWire,
) -> Vec<ProgramArrayWire> {
    let array = |(at, p): (usize, &BinaryParam)| {
        let BinaryParamKind::PtrTo(f) = p.kind else {
            panic!("{}: {} is no address", b.entry, p.name)
        };
        let (name, rank) = slot_of(p.name);
        // A lookup only moves the numbers of its table. As floats a chip may change their bits.
        // Where the same program scales the row, no kept array has the table's bits.
        let scaled = matches!(stem(b), "embed_auxiliary" | "embed_none_auxiliary");
        let on_a_mesh = rank.is_some() || b.entry.starts_with("dealt8_");
        let moved = on_a_mesh && name == "table" && !scaled;
        let element = match (f.name(), FLOATS.contains(&name) && !moved) {
            ("bf16", true) => ElementWire::Bf16,
            ("bf16", false) => ElementWire::U16,
            ("f32", false) => ElementWire::U32,
            ("i32", _) => ElementWire::I32,
            ("i64", _) => ElementWire::I64,
            ("u32", _) => ElementWire::U32,
            (f, _) => panic!("{}: {} of {f}", b.entry, p.name),
        };
        ProgramArrayWire {
            element,
            shape: shape(b, p.name),
            place: on(at),
        }
    };
    b.params.iter().take(args).enumerate().map(array).collect()
}

/// What outlives a step: the load plan's homes. Each has one number in all plans.
fn lasting(plans: &Plans) -> BTreeSet<(u64, Home, BufferIxWire)> {
    let load = |p: &&PlanOut| matches!(p.role, PlanRole::Load);
    let homes = plans.plans.iter().filter(load).flat_map(|p| &p.homes);
    homes.cloned().collect()
}

/// The buffers that a unit copies from or to, or stores a part of: an output's source is an input
/// port, or not every item stores it.
fn copied(c: &ContractWire) -> BTreeSet<BufferIxWire> {
    let mut all = BTreeSet::new();
    for o in &c.outputs {
        let from = match o.source {
            OperandWire::Input(i) => Some(&c.inputs[i as usize].view),
            _ => None,
        };
        let stores = (from.is_some() || !o.live.is_empty()).then_some(&o.view);
        let cells = from.into_iter().chain(stores).flat_map(|v| &v.cells);
        all.extend(cells.map(|c| c.buffer));
    }
    all
}

/// The buffers of floats, by `arrays`, that a unit of a plan copies: by a program, which is wrong,
/// and by a copy between host and device.
fn floats_copied(mesh: &Mesh, plan: usize, arrays: &Arrays) -> (usize, usize) {
    let d = &mesh.plans.deployment;
    let is_float = |a: &ProgramArrayWire| matches!(a.element, ElementWire::Bf16 | ElementWire::F32);
    let floats: BTreeSet<BufferIxWire> = arrays
        .iter()
        .filter(|(_, a)| is_float(a))
        .map(|(at, _)| at.0)
        .collect();
    let mut by = (BTreeSet::new(), BTreeSet::new());
    for (n, u) in d.plans[plan].units.iter().enumerate() {
        let of = match runs(mesh, plan, n) {
            Runs::Program(..) => &mut by.0,
            Runs::NoProgram => &mut by.1,
        };
        let all = copied(&d.contracts[u.contract.0 as usize]);
        of.extend(all.into_iter().filter(|b| floats.contains(b)));
    }
    (by.0.len(), by.1.len())
}

/// Gives the place `at` the array `a`.
///
/// # Errors
/// It has another one.
fn lay(all: &mut Arrays, at: At, a: ProgramArrayWire) -> Result<(), String> {
    let has = all.entry(at).or_insert_with(|| a.clone());
    if *has == a {
        Ok(())
    } else {
        Err(format!("buffer {}: {has:?} and {a:?}", at.0 .0))
    }
}

/// The bytes of a buffer where every count is at its most.
fn bytes_of(f: &FrameWire, b: BufferIxWire) -> u64 {
    let b = &f.buffers[b.0 as usize];
    let tiles = &f.allocs[b.alloc as usize].tiles;
    let own = tiles.iter().skip(b.first as usize).take(b.count as usize);
    let most = own.map(|t| {
        assert!(t.stride_terms.is_empty());
        let term = |(n, v): &(i64, VarWire)| match v {
            VarWire::Param(p) => n * f.params[p.0 as usize].1,
            other => panic!("a size by {other:?}"),
        };
        t.constant + t.terms.iter().map(term).sum::<i64>()
    });
    most.sum::<i64>().try_into().expect("a size")
}

/// The place of a launch's argument.
pub(crate) fn place(a: &ArgWire) -> Result<At, String> {
    match a {
        ArgWire::Ptr { buffer, offset }
            if offset.words.is_empty()
                && offset.linear.terms.is_empty()
                && offset.linear.stride_terms.is_empty() =>
        {
            Ok((
                *buffer,
                offset
                    .linear
                    .constant
                    .try_into()
                    .map_err(|_| "a place before a buffer")?,
            ))
        }
        other => Err(format!("no fixed place: {other:?}")),
    }
}

/// The tables by which a contract speaks of a window, which no program is given: all lengths, the
/// first listed page of each request, and the first position of each row. Each with its place, by
/// where its words stand in the ports of the unit.
fn tables_of_a_window(c: &ContractWire, b: &Binary) -> BTreeMap<At, ProgramArrayWire> {
    let mut all = BTreeMap::new();
    for port in c.inputs.iter().filter(|p| p.pin.is_some()) {
        let by_row = |w: &WordWire| w.index.terms == [(1, VarWire::Dim(0))];
        if !port.members.words.iter().any(|(_, w)| by_row(w)) {
            continue;
        }
        let page = i64::try_from(number(b, "PAGE")).expect("a size");
        let counted = port
            .members
            .words
            .iter()
            .filter(|(n, w)| *n == 1 || by_row(w));
        let firsts = port.view.guards.iter().flat_map(|g| &g.words);
        let firsts = firsts.filter(|(n, _)| *n == -page);
        for (_, w) in counted.chain(firsts) {
            let bytes = w.index.constant * 4;
            let at = (w.buffer, bytes.try_into().expect("a place in the buffer"));
            let rows = if by_row(w) { "ROWS" } else { "REQUESTS" };
            let array = ProgramArrayWire {
                element: ElementWire::I32,
                shape: vec![number(b, rows)],
                place: Whole,
            };
            all.insert(at, array);
        }
    }
    all
}

/// The tables that a contract's facts name, and that `had` has no array for: the words that a step
/// with a picture says of a row and that no program is given. Each is as long as the longest run of
/// items or requests that a fact names it for.
fn tables_of_facts(
    f: &FrameWire,
    c: &ContractWire,
    had: &Arrays,
) -> BTreeMap<At, ProgramArrayWire> {
    let most = |l: &LinearWire| -> i64 {
        let by = |(k, v): &(i64, VarWire)| match v {
            VarWire::Param(p) => k * f.params[p.0 as usize].1,
            other => panic!("a bound by {other:?}"),
        };
        l.constant + l.terms.iter().map(by).sum::<i64>()
    };
    let mut long: BTreeMap<At, u64> = BTreeMap::new();
    for fact in c.events.iter().flat_map(|e| &e.int_pre) {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = fact
        else {
            continue;
        };
        for (_, w) in guards.iter().chain([conclusion]).flat_map(|s| &s.words) {
            let [(1, VarWire::Dim(k))] = w.index.terms[..] else {
                continue;
            };
            let at = (
                w.buffer,
                (w.index.constant * 4).try_into().expect("a place"),
            );
            let n = u64::try_from(most(&bounds[k as usize])).expect("a length");
            let own = long.entry(at).or_default();
            *own = n.max(*own);
        }
    }
    // A fact may speak of the row behind a row (`pos[t + 1]`): that is the same table, named from
    // its second entry on. So runs that overlap are one.
    let mut whole: BTreeMap<At, u64> = BTreeMap::new();
    for (at, n) in long {
        let end = at.1 + 4 * n;
        match whole.last_entry() {
            Some(mut last) if last.key().0 == at.0 && at.1 < last.key().1 + 4 * *last.get() => {
                let first = last.key().1;
                let own = last.get_mut();
                *own = (*own).max((end - first).div_ceil(4));
            }
            _ => {
                whole.insert(at, n);
            }
        }
    }
    let covered = |at: &At| {
        let before = had.range((at.0, 0)..=*at).next_back();
        before
            .is_some_and(|(o, a)| at.1 < o.1 + a.shape.iter().product::<u64>() * a.element.bytes())
    };
    let array = |(at, n)| {
        let array = ProgramArrayWire {
            element: ElementWire::I32,
            shape: vec![n],
            place: Whole,
        };
        (at, array)
    };
    whole
        .into_iter()
        .filter(|(at, _)| !covered(at))
        .map(array)
        .collect()
}

/// The arrays that the programs of a plan touch. They fill their buffers: one after another, each
/// up to less than 256 bytes before the next or the buffer's end, as the tables of an upload block
/// lie, and a lone one exactly.
pub(crate) fn buffer_arrays(mesh: &Mesh, plan: usize) -> Result<Arrays, String> {
    let d = &mesh.plans.deployment;
    let p = &d.plans[plan];
    let mut all = Arrays::new();
    // The encoder's plan has a writer of its own.
    if matches!(mesh.plans.plans[plan].role, PlanRole::Value(_)) {
        return Ok(all);
    }
    let ranks = Ranks::whose(mesh, plan);
    let mut facts_of = vec![];
    for unit in 0..p.units.len() {
        let Runs::Program(b, launch) = runs(mesh, plan, unit) else {
            continue;
        };
        let said = |e: String| format!("{} unit {unit}: {e}", b.entry);
        let places: Vec<At> = launch
            .args
            .iter()
            .map(place)
            .collect::<Result<_, _>>()
            .map_err(said)?;
        assert!(places.len() <= b.params.len(), "{}", b.entry);
        ranks.holds(b, &places).map_err(said)?;
        let of = |n: usize| ranks.of_slot(b.params[n].name, places[n].0);
        let mut made = arrays_of(b, places.len(), |n| of(n).0);
        for (n, a) in made.iter_mut().enumerate() {
            // A dealt pool has its pages in equal parts.
            a.shape[0] /= of(n).1;
        }
        for (at, a) in places.iter().zip(made) {
            lay(&mut all, *at, a).map_err(said)?;
        }
        for (at, a) in tables_of_a_window(&d.contracts[p.units[unit].contract.0 as usize], b) {
            lay(&mut all, at, a).map_err(said)?;
        }
        facts_of.extend(
            ["embed_auxiliary", "attend_group", "attend_group_slid"]
                .contains(&stem(b))
                .then_some(unit),
        );
    }
    for unit in facts_of {
        let c = &d.contracts[p.units[unit].contract.0 as usize];
        for (at, a) in tables_of_facts(&p.frame, c, &all) {
            lay(&mut all, at, a).map_err(|e| format!("the facts of unit {unit}: {e}"))?;
        }
    }
    let mut allocations = BTreeSet::new();
    let buffers: BTreeSet<BufferIxWire> = all.keys().map(|at| at.0).collect();
    for b in buffers {
        let own: Vec<(u64, u64)> = all
            .range((b, 0)..=(b, u64::MAX))
            .map(|(at, a)| {
                (
                    at.1,
                    at.1 + a.shape.iter().product::<u64>() * a.element.bytes(),
                )
            })
            .collect();
        let ends = own
            .iter()
            .skip(1)
            .map(|o| o.0)
            .chain([bytes_of(&p.frame, b)]);
        let spare = if own.len() == 1 { 1 } else { 256 };
        let fills = own
            .iter()
            .zip(ends)
            .all(|(o, end)| o.1 <= end && end - o.1 < spare);
        let rows = |a: &ProgramArrayWire| a.element == ElementWire::I32 && a.shape.len() == 2;
        // A page table has a row a request of its step, and its buffer the rows of the largest.
        let table = own.len() == 1
            && all.get(&(b, 0)).is_some_and(rows)
            && own[0].1 < bytes_of(&p.frame, b)
            && bytes_of(&p.frame, b).is_multiple_of(own[0].1);
        if !(fills || table) || (own.len() == 1 && own[0].0 != 0) {
            return Err(format!(
                "buffer {} has {} bytes, and its arrays lie at {own:?}",
                b.0,
                bytes_of(&p.frame, b)
            ));
        }
        if !allocations.insert(p.frame.buffers[b.0 as usize].alloc) {
            return Err(format!("buffer {} lies in the allocation of another", b.0));
        }
    }
    Ok(all)
}

/// Holds the arrays of what outlives a step against each other over all plans, and gives those
/// arrays.
fn same_in_all_plans(plans: &Plans, arrays: &[Arrays]) -> Result<Arrays, String> {
    let lasting = lasting(plans);
    let mut one = Arrays::new();
    for (q, own) in arrays.iter().enumerate() {
        for h in plans.plans[q].homes.iter().filter(|h| lasting.contains(h)) {
            for (at, a) in own.range((h.2, 0)..=(h.2, u64::MAX)) {
                // The page table: each step reads the rows of its own requests.
                let row =
                    |x: &ProgramArrayWire| (x.element, x.shape.len(), x.shape.last().copied());
                if a.element == ElementWire::I32 && a.shape.len() == 2 {
                    if let Some(had) = one.get_mut(at) {
                        if row(had) == row(a) && had.place == a.place {
                            had.shape[0] = had.shape[0].max(a.shape[0]);
                            continue;
                        }
                    }
                }
                lay(&mut one, *at, a.clone()).map_err(|e| format!("plan {q}: {e}"))?;
            }
        }
    }
    Ok(one)
}

/// The arrays of each plan, and those of what outlives a step.
///
/// # Errors
/// A place has two arrays, in one plan or in two.
pub(crate) fn all_arrays(mesh: &Mesh) -> Result<(Vec<Arrays>, Arrays), String> {
    let of = |q| buffer_arrays(mesh, q).map_err(|e| format!("plan {q}: {e}"));
    let plans = 0..mesh.plans.deployment.plans.len();
    let arrays: Vec<Arrays> = plans.map(of).collect::<Result<_, _>>()?;
    let outlive = same_in_all_plans(&mesh.plans, &arrays)?;
    Ok((arrays, outlive))
}

/// What the lowering says of the first launch of each program of a plan whose arrays are `arrays`:
/// nothing, or why it refuses.
pub(crate) fn refusals(mesh: &Mesh, plan: usize, arrays: Arrays) -> BTreeMap<&'static str, String> {
    let d = &mesh.plans.deployment;
    let (given, chips) = (given(arrays), MeshShape { chips: 8 });
    let calls = plain();
    let mut all = BTreeMap::new();
    for unit in 0..d.plans[plan].units.len() {
        let Runs::Program(b, _) = runs(mesh, plan, unit) else {
            continue;
        };
        all.entry(b.entry).or_insert_with(|| {
            let made = emit(d, plan as u64, unit as u64, &given, chips, &calls);
            made.err().map_or(String::new(), |w| reason(&w))
        });
    }
    all
}

/// What the chips would do wrong with a text, though it compiles. A product of f32 numbers has to
/// ask for all digits: without that they multiply with fewer. A program that only copies has to
/// name no float: they change bits of floats that nobody wrote.
fn unfit(program: &str, text: &str) -> Option<String> {
    for line in text.lines().filter(|l| l.contains("dot_general")) {
        let (_, types) = line.rsplit_once(" : (").expect("a product with its types");
        let (operands, _) = types.split_once(") -> ").expect("operands");
        let asked = line.matches("<precision HIGHEST>").count() == 2;
        if operands.contains("f32>") && !asked {
            return Some("a product of f32 numbers that does not ask for all digits".into());
        }
    }
    let copies = ["keep_", "take_", "cut_gates_"]
        .iter()
        .any(|c| program.starts_with(c));
    let float = |f: &&str| text.contains(&format!("x{f}>")) || text.contains(&format!("<{f}>"));
    let float = ["bf16", "f16", "f32"].into_iter().find(float);
    float
        .filter(|_| copies)
        .map(|f| format!("a copy that has {f} numbers"))
}

/// The kernels that a server takes, among which each beginning of `named` has to have one: those
/// are the kernels that these programs call. None if nothing is named, and none with
/// `CORAL_MESH_PLAIN`: the processor's simulated chips run no such kernel. The text has the forms
/// for these chips all the same.
fn pinned_calls(chips: &str, named: &[&str]) -> PinnedCalls {
    let generation = match chips {
        V5E => Generation::V5e,
        V6E => Generation::V6e,
        other => panic!("no such chips: {other}"),
    };
    if named.is_empty() || std::env::var_os("CORAL_MESH_PLAIN").is_some() {
        return plain_on(generation);
    }
    let calls = pinned(generation);
    for begins in named {
        let has = calls.all().iter().any(|c| c.name.starts_with(begins));
        assert!(has, "no kernel is listed as {begins}..");
    }
    calls
}

/// The text of `module`, for what is searched or read in it.
fn shown(module: &Module) -> String {
    String::from_utf8(module.text()).expect("a text is UTF-8")
}

/// The operator of `parts` that has a kernel among `calls` and does not call it in `module` as
/// often as it has to: once an operator, since each chip reads one pool.
fn without_its_kernel(
    parts: &[&'static Binary],
    module: &Module,
    calls: &PinnedCalls,
) -> Option<&'static str> {
    let text = shown(module);
    // How often the kernels of a role are called, and how often the operators ask for one.
    let called = |role: CallRole| -> usize {
        // The kernel that stores the step's rows too is an attention's as well.
        let is = |own: CallRole| {
            own == role || (own, role) == (CallRole::AttendPaged, CallRole::AttendPagedRead)
        };
        let of = module.calls.iter().filter(|c| is(c.role));
        of.map(|c| text.matches(&format!("callee = @{}", c.name)).count())
            .sum()
    };
    let asks = |role: CallRole| -> usize {
        let of = parts.iter().map(|b| match (stem(b), role) {
            (
                "attend" | "attend_own_heads" | "attend_scaled" | "attend_slid",
                CallRole::AttendPagedRead,
            ) => 1,
            ("attend_latent", CallRole::AttendLatentPart) => 1,
            ("attend_group" | "attend_group_slid", CallRole::AttendRunsRead) => 1,
            _ => 0,
        });
        of.sum()
    };
    let roles = [
        (CallRole::AttendPagedRead, "attention"),
        (CallRole::AttendLatentPart, "attention over latents"),
        (CallRole::AttendRunsRead, "attention over a picture"),
    ];
    let known = roles
        .into_iter()
        .filter(|(role, _)| calls.all().iter().any(|c| c.role == *role));
    let mut wrong = known.filter(|(role, _)| called(*role) != asks(*role));
    wrong.next().map(|(_, of)| of)
}

/// What stands between a text and its arrays: its head says others than the program has, or lays
/// them elsewhere. A start that looks a program's arrays up by its text would take those.
fn told_apart(was: &ProgramWire, now: &ProgramWire) -> Result<(), String> {
    if was == now {
        Ok(())
    } else {
        Err(format!(
            "one text with two sets of arrays: {was:?} and {now:?}"
        ))
    }
}

/// A refusal without the numbers of its unit and buffer, so that equal ones count as one.
fn reason(w: &EmitError) -> String {
    match w {
        EmitError::Operator { id, .. } => format!("no lowering of {id:?}"),
        EmitError::View { why, .. } => format!("view: {why}"),
        EmitError::NoArray(_) => "a buffer without an array".into(),
        other => {
            let said = format!("{other:?}");
            let kind = said.split("unit: ").next().unwrap_or_default();
            kind.to_string() + said.split_once("why: ").map_or("", |s| s.1)
        }
    }
}

/// What the units that launch one program gave: how many got each text, and how many each refusal.
#[derive(Default)]
struct Gave {
    /// The names of the program's arguments, in their order.
    slots: Vec<&'static str>,
    texts: BTreeMap<String, u64>,
    refused: BTreeMap<String, u64>,
}

/// Counts of one kind of plan: units with a text, units that launch a program, and the others.
#[derive(Default)]
struct Count {
    good: u64,
    programs: u64,
    others: u64,
}

fn write_texts(folder: &Path, gave: &BTreeMap<&str, Gave>, made: &BTreeMap<String, Module>) {
    write_modules(folder, made);
    let (mut names, mut programs, mut slots) = (String::new(), String::new(), String::new());
    for (name, g) in gave {
        writeln!(slots, "{name} {}", g.slots.join(" ")).expect(TAKES_ALL);
        for digest in g.texts.keys() {
            writeln!(names, "{name} {digest}").expect(TAKES_ALL);
            let text = shown(&made[digest]);
            let program = program_of(&text, sha256(text.as_bytes())).expect("its own head");
            writeln!(programs, "{name} {program:?}").expect(TAKES_ALL);
        }
    }
    // An incomplete list has another name, so that nobody builds a server of it.
    let whole = gave.values().all(|g| g.refused.is_empty());
    let list = if whole { "names" } else { "names-incomplete" };
    std::fs::write(folder.join(list), names).expect("the names");
    std::fs::write(folder.join("slots"), slots).expect("the slots");
    std::fs::write(folder.join("programs"), programs).expect("the programs");
}

/// Asks the two conditions on a text's lines of each of these modules, and of a planted fault for
/// each condition. Prints `LINES <digest>` for each text that is not refused.
fn ask_the_lines(made: &BTreeMap<String, Module>) {
    let mut planted = [None, None];
    for (digest, asked) in made {
        let module: &Module = asked;
        let said = refused_by_its_lines(module);
        assert!(said.is_empty(), "text {digest}: {said:?}");
        println!("LINES {digest}");
        let inputs: &[Type] = &module.inputs;
        let mut at = inputs.len();
        for line in &module.steps {
            let step: &Instruction = line;
            if planted[0].is_none() && matches!(step.op, Operation::Clamp { .. }) {
                let mut other = module.clone();
                // The clamp's result is given to the host as well: a second reader.
                other.outputs.push(Val(u32::try_from(at).expect("a value")));
                planted[0] = Some(refused_by_its_lines(&other));
            }
            let sum = matches!(step.op, Operation::Binary(BinaryOperation::Add));
            if planted[1].is_none() && sum && step.results[0].element == Element::I32 {
                // The same sum once more behind all others, where no line reads it, and it names
                // another type than it gives.
                let (mut other, mut more) = (module.clone(), step.clone());
                more.results[0].element = Element::I64;
                other.steps.push(more);
                planted[1] = Some(refused_by_its_lines(&other));
            }
            let results: &[Type] = &step.results;
            at += results.len();
        }
    }
    let [readers, runs] = planted;
    if let Some(said) = readers {
        let is = |r: &TextRefusal| matches!(r, TextRefusal::Readers(_));
        assert!(said.iter().any(is), "two readers of a clamp: {said:?}");
        println!("LINES PLANTED two readers of a clamp: refused as Readers");
    }
    if let Some(said) = runs {
        assert!(said.contains(&TextRefusal::NoRun), "another type: {said:?}");
        println!("LINES PLANTED a line of another type than it names: refused as NoRun");
    }
}

fn write_modules(folder: &Path, made: &BTreeMap<String, Module>) {
    ask_the_lines(made);
    std::fs::create_dir_all(folder.join("texts")).expect("the folder of texts");
    for (digest, module) in made {
        let at = folder.join("texts").join(format!("{digest}.mlir"));
        std::fs::write(at, module.text()).expect("a text");
    }
}

/// The launches of a step plan in their order, a line each: the unit, its program, its text, and
/// the place of each parameter, `buffer+offset`. Then the arrays: place, what the buffer holds, and
/// the array.
fn order(mesh: &Mesh, plan: usize, given: &Arrays, texts: &[(usize, &str, String)]) -> String {
    let plans = &mesh.plans;
    let mut said = String::new();
    for (unit, name, digest) in texts {
        let Runs::Program(b, launch) = runs(mesh, plan, *unit) else {
            continue;
        };
        write!(said, "unit {unit} {name} {digest}").expect(TAKES_ALL);
        for (p, a) in b.params.iter().zip(&launch.args) {
            let (buffer, offset) = place(a).expect("a place");
            write!(said, " {}={}+{offset}", p.name, buffer.0).expect(TAKES_ALL);
        }
        said.push('\n');
    }
    for ((b, offset), a) in given {
        let homes = plans.plans[plan].homes.iter().filter(|h| h.2 == *b);
        let held: Vec<_> = homes.map(|h| &h.1).collect();
        writeln!(
            said,
            "array {}+{offset} {:?} {:?} {:?} {held:?}",
            b.0, a.element, a.shape, a.place
        )
        .expect(TAKES_ALL);
    }
    said
}

/// The same of a merged plan, whose launches have their pointers in the order of the text's slots,
/// and the buffers of the merged plan.
fn merged_order(
    d: &DeploymentWire,
    plan: usize,
    given: &BufferArrays,
    texts: &[(usize, String, String)],
) -> String {
    let mut said = String::new();
    for (unit, name, digest) in texts {
        write!(said, "unit {unit} {name} {digest}").expect(TAKES_ALL);
        let contract = d.plans[plan].units[*unit].contract.0 as usize;
        let launches = d.contracts[contract]
            .events
            .iter()
            .flat_map(|e| &e.launches);
        for (slot, a) in launches.flat_map(|l| &l.args).enumerate() {
            match place(a) {
                Ok((buffer, offset)) => write!(said, " {slot}={}+{offset}", buffer.0),
                Err(_) => write!(said, " {slot}=no-pointer"),
            }
            .expect(TAKES_ALL);
        }
        said.push('\n');
    }
    for a in &given.arrays {
        let ProgramArrayWire {
            element,
            shape,
            place,
        } = &a.array;
        writeln!(
            said,
            "array {}+{} {element:?} {shape:?} {place:?}",
            a.buffer.0, a.offset
        )
        .expect(TAKES_ALL);
    }
    said
}

pub(crate) fn given(arrays: impl IntoIterator<Item = (At, ProgramArrayWire)>) -> BufferArrays {
    let one = |((buffer, offset), array)| ArrayAt {
        buffer,
        offset,
        array,
    };
    BufferArrays {
        arrays: arrays.into_iter().map(one).collect(),
    }
}

/// Whether a step of so many rows, with a picture's rows or without, is written: with
/// `CORAL_MESH_STEPS`, as in `512,512p`, those that it names alone.
fn asked_for(rows: u64, with_picture: bool) -> bool {
    let own = format!("{rows}{}", if with_picture { "p" } else { "" });
    std::env::var("CORAL_MESH_STEPS").map_or(true, |all| all.split(',').any(|s| s == own))
}

/// The deployment without the units of the plans that are not written here: the encoder's, and
/// those of the steps that [`asked_for`] leaves out. A start's data check asks each unit for its
/// program.
fn only_asked_for(now: &Plans) -> DeploymentWire {
    let mut d = now.deployment.clone();
    for (own, plan) in d.plans.iter_mut().zip(&now.plans) {
        let written = match &plan.role {
            PlanRole::Serving(size) => asked_for(size.tokens, false),
            PlanRole::Using(size) => asked_for(size.tokens, true),
            PlanRole::Value(_) => false,
            _ => true,
        };
        if !written {
            own.units.clear();
        }
    }
    d
}

/// The folder of a count, if texts are asked for.
fn folder_of(count: &str) -> Option<std::path::PathBuf> {
    let folder = std::env::var_os("CORAL_MESH_TEXTS")?;
    let folder = Path::new(&folder).join(count);
    std::fs::create_dir_all(&folder).expect("the folder");
    Some(folder)
}

/// The file of the launches of plan `q`: `order-<rows>`, and where an earlier plan has as many
/// rows, `order-<rows>-of-<requests>`.
fn order_file(plans: &Plans, q: usize) -> String {
    if let PlanRole::Using(size) = &plans.plans[q].role {
        return format!("order-{}-with-picture", size.tokens);
    }
    let (rows, of) = size_named(plans, q);
    format!("order-{rows}{of}")
}

/// The rows of plan `q`, and `-of-<requests>` where an earlier plan has as many. A step with a
/// picture's rows is told from the others by its role, and has no such word.
fn size_named(plans: &Plans, q: usize) -> (u64, String) {
    if let PlanRole::Using(size) = &plans.plans[q].role {
        return (size.tokens, String::new());
    }
    let size = |p: &PlanOut| match &p.role {
        PlanRole::Serving(size) => Some(*size),
        _ => None,
    };
    let own = size(&plans.plans[q]).expect("a step");
    let mut before = plans.plans[..q].iter().filter_map(size);
    if before.any(|s| s.tokens == own.tokens) {
        (own.tokens, format!("-of-{}", own.requests))
    } else {
        (own.tokens, String::new())
    }
}

/// Counts the texts of a model's plans, prints them, and gives back what is wrong: a program that
/// has none, one that has two, since a launch names its text by the program's name, or one that
/// does not call its kernel. `kernels`: how the names of the pinned kernels begin that the programs
/// shall take.
pub fn count(mesh: &Mesh, model: &str, kernels: &[&str]) -> Vec<String> {
    let (plans, d) = (&mesh.plans, &mesh.plans.deployment);
    let shape = MeshShape { chips: 8 };
    let (arrays, outlive) = all_arrays(mesh).unwrap_or_else(|e| panic!("{e}"));
    assert!(!outlive.is_empty(), "nothing outlives a step");
    let title = format!("{model}ByRank");
    let folder = folder_of(&title);
    let calls = pinned_calls(mesh.chips, kernels).with_norms_of(mesh.norms);
    let mut wrong = vec![];
    let mut counts: BTreeMap<String, Count> = BTreeMap::new();
    let mut gave: BTreeMap<&str, Gave> = BTreeMap::new();
    // The programs that the lowering refuses.
    let mut without: BTreeSet<String> = BTreeSet::new();
    let mut made: BTreeMap<String, Module> = BTreeMap::new();
    let mut fit = Fit::of(checked(d));
    for (q, p) in d.plans.iter().enumerate() {
        let kind = match &plans.plans[q].role {
            PlanRole::Serving(b) if !asked_for(b.tokens, false) => continue,
            PlanRole::Serving(b) => format!("serving ({} rows)", b.tokens),
            PlanRole::Load => "load".into(),
            PlanRole::Update { .. } => "update".into(),
            other => panic!("a plan that nobody counts: {other:?}"),
        };
        let c = counts.entry(kind).or_default();
        let given = given(arrays[q].clone());
        let mut texts = vec![];
        for unit in 0..p.units.len() {
            let Runs::Program(b, _) = runs(mesh, q, unit) else {
                c.others += 1;
                continue;
            };
            c.programs += 1;
            let g = gave.entry(b.entry).or_default();
            g.slots = b.params.iter().map(|p| p.name).collect();
            let module = match emit(d, q as u64, unit as u64, &given, shape, &calls) {
                Ok(module) => module,
                Err(w) => {
                    without.insert(format!("{title}: {} has no text: {}", b.entry, reason(&w)));
                    *g.refused.entry(reason(&w)).or_default() += 1;
                    continue;
                }
            };
            // What a pinned kernel has inside is its own list's to say.
            let mut own = shown(&module);
            for c in &module.calls {
                own = own.replace(&c.text, "");
            }
            let without = without_its_kernel(&[b], &module, &calls);
            let why = without.map(|of| format!("no pinned kernel for its {of}"));
            // A set that is to be plain has no kernel of others in any text.
            let called = kernels.is_empty()
                && ["func.call", "custom_call"]
                    .iter()
                    .any(|c| shown(&module).contains(c));
            let why = why.or_else(|| called.then(|| "a call in a plain program".to_string()));
            if let Some(why) = why.or_else(|| unfit(operator_of(b.entry), &own)) {
                wrong.push(format!("{title}: {} unit {unit}: {why}", b.entry));
                *g.refused.entry(why).or_default() += 1;
                continue;
            }
            let text = module.text();
            let own = sha256(&text);
            let digest = hex(&own);
            *g.texts.entry(digest.clone()).or_default() += 1;
            texts.push((unit, b.entry, digest.clone()));
            // What a start reads out of the text against what the module takes and gives.
            let arrays = ProgramWire {
                text_sha256: own,
                mesh: module.chips as u32,
                takes: module.takes.clone(),
                gives: module.gives.clone(),
            };
            // The start's own writer, which is checked, writes the head that the emitter printed.
            if !check_head(&text, &arrays) {
                wrong.push(format!(
                    "{title}: {} unit {unit}: the start writes another head",
                    b.entry
                ));
            }
            let said = program_of(&shown(&module), own).map_err(|e| format!("its head: {e:?}"));
            if let Ok(said) = &said {
                fit.launches(q, unit, said.clone());
            }
            if let Err(e) = said.and_then(|said| told_apart(&said, &arrays)) {
                wrong.push(format!("{title}: {} unit {unit}: {e}", b.entry));
            }
            made.entry(digest).or_insert(module);
            c.good += 1;
        }
        if let (Some(folder), PlanRole::Serving(_)) = (&folder, &plans.plans[q].role) {
            let at = folder.join(order_file(plans, q));
            std::fs::write(at, order(mesh, q, &arrays[q], &texts)).expect("the order");
        }
        let (by_programs, _) = floats_copied(mesh, q, &arrays[q]);
        assert_eq!(by_programs, 0, "plan {q}: a program copies floats");
        assert!(
            !matches!(plans.plans[q].role, PlanRole::Serving(_)) || c.programs > 0,
            "plan {q}: no unit has a program"
        );
    }
    let mut said = format!(
        "LAYOUT {title}: {} arrays that outlive a step\n",
        outlive.len()
    );
    for (name, g) in &gave {
        for (digest, n) in &g.texts {
            writeln!(said, "  {name} | {n} units | {digest}").expect(TAKES_ALL);
        }
        for (why, n) in &g.refused {
            writeln!(said, "  {name} | {n} units | REFUSED {why}").expect(TAKES_ALL);
        }
        if g.texts.len() > 1 {
            wrong.push(format!("{title}: {name} has {} texts", g.texts.len()));
        }
    }
    // The load plan has no program: what it fills has the arrays that the serving plans give to
    // what outlives a step.
    let load = plans
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Load));
    let (_, uploads) = floats_copied(mesh, load.expect("a load plan"), &outlive);
    writeln!(
        said,
        "  the load copies {uploads} arrays of floats from the host"
    )
    .expect(TAKES_ALL);
    let good = gave
        .values()
        .filter(|g| !g.texts.is_empty() && g.refused.is_empty())
        .count();
    let mut line = format!("COUNT {title}:");
    for (kind, c) in &counts {
        write!(line, " {} of {} {kind} units,", c.good, c.programs).expect(TAKES_ALL);
    }
    write!(
        line,
        " {good} of {} programs, {} different texts; without a program:",
        gave.len(),
        made.len()
    )
    .expect(TAKES_ALL);
    for (kind, c) in &counts {
        write!(line, " {} {kind},", c.others).expect(TAKES_ALL);
    }
    println!("{said}{}", line.trim_end_matches(','));
    // A start asks whole plans: where a program has no text there is nothing to ask.
    if without.is_empty() {
        let (line, misfits) = fit.verdict();
        println!("{title}: {line}");
        wrong.extend(misfits.iter().map(|w| format!("{title}: {w}")));
    } else {
        println!(
            "{title}: FIT not asked: {} programs have no text",
            without.len()
        );
    }
    wrong.extend(without);
    if let Some(folder) = folder {
        write_texts(&folder, &gave, &made);
    }
    wrong
}

/// The call of one program for the launches of the units that became one.
fn one_call(all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>) -> LaunchWire {
    as_one_launch(all, inside).expect("a unit has a launch")
}

/// A model's plans with neighbouring units merged, each as far as `far` says, and how each came
/// about.
pub fn merged(plans: Plans, far: HowFar<'_>) -> (Plans, Vec<PlanMerged>) {
    let now = merge(plans, far, &one_call).unwrap_or_else(|e| panic!("not merged: {e:?}"));
    (now.plans, now.how)
}

/// The rows of the plans' table of codecs whose numbers are made of an element, as a scale kept by
/// itself, a number between two bounds and a weight in codes are. For a table without one the check
/// of a text takes for granted of the table what it did before it knew of such rows
/// (`lemma_without_made_rows` of the emitter).
pub fn rows_of_made_numbers(plans: &Plans) -> Vec<String> {
    let codecs = &plans.deployment.policy.codecs;
    assert!(!codecs.is_empty(), "no table");
    let bounds = |r: &_| byte_bounds(r).is_some() || word_bounds(r).is_some();
    let made = codecs
        .iter()
        .filter(|r| bounds(r) || is_power_format(r) || is_weight_format(r));
    made.map(|r| r.id.clone()).collect()
}

/// A program that a unit of a merged plan runs.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnitProgram {
    /// The name.
    name: String,
    /// What a start asks the kernel library's table for. `None`: nothing was merged with the unit,
    /// and it goes by the name of its kernel.
    question: Option<String>,
    /// The digest of the text that the lowering writes for it.
    digest: String,
}

/// The digest that a server's start takes for the program: that of its question in
/// `programs/rows.rs`, or that of its name in `launch_digests.rs`.
fn in_the_table(chips: &str, ran: &UnitProgram) -> Option<String> {
    match &ran.question {
        Some(asked) => digest_for(chips, asked),
        None => table_digest_of(&ran.name),
    }
    .map(|d| hex(&d))
}

/// The programs for which `table` has another digest than that of their text, or none.
fn others(
    all: &BTreeSet<UnitProgram>,
    table: impl Fn(&UnitProgram) -> Option<String>,
) -> Vec<(String, String)> {
    let wrong = all.iter().map(|ran| (ran, table(ran)));
    let wrong = wrong.filter(|(ran, has)| has.as_ref() != Some(&ran.digest));
    let said = wrong.map(|(ran, has)| (ran.name.clone(), format!("the table has {has:?}")));
    said.collect()
}

/// **Holds the kernel library's table to the texts**: each program that the plans run has there the
/// digest of the text that the lowering writes for it. Two faults show that it is seen: two
/// questions with their programs exchanged, and the digest of a program that runs alone changed by
/// one digit; each has to be named, and nothing else.
fn against_the_table(title: &str, chips: &str, all: &BTreeSet<UnitProgram>) -> Vec<String> {
    let in_the_table = |ran: &UnitProgram| in_the_table(chips, ran);
    let clean = others(all, in_the_table);
    let mut wrong: Vec<String> = clean
        .iter()
        .map(|(name, why)| format!("{title}: {name}: {why}"))
        .collect();
    let merged: Vec<&UnitProgram> = all.iter().filter(|r| r.question.is_some()).collect();
    let alone: Vec<&UnitProgram> = all.iter().filter(|r| r.question.is_none()).collect();
    println!(
        "TABLE {title}: {} of {} programs have the digest of their text, {} of them merged and {} alone",
        all.len() - clean.len(),
        all.len(),
        merged.len(),
        alone.len()
    );
    let mut plant =
        |what: &str, want: Vec<&UnitProgram>, table: &dyn Fn(&UnitProgram) -> Option<String>| {
            let mut want: Vec<String> = want.iter().map(|r| r.name.clone()).collect();
            want.sort();
            let mut seen: Vec<String> = others(all, table).into_iter().map(|w| w.0).collect();
            seen.sort();
            println!("  PLANTED {what}: refused {seen:?}");
            if seen != want {
                wrong.push(format!(
                    "{title}: {what}: refused {seen:?}, and not {want:?}"
                ));
            }
        };
    if let [one, two, ..] = merged[..] {
        plant(
            "two questions of the table with their programs exchanged",
            vec![one, two],
            &|r| {
                in_the_table(match r {
                    r if r == one => two,
                    r if r == two => one,
                    r => r,
                })
            },
        );
    } else {
        plant(
            "two questions of the table with their programs exchanged",
            all.iter().collect(),
            &in_the_table,
        );
    }
    if let [one, ..] = alone[..] {
        plant(
            "the digest of the one that runs alone changed",
            vec![one],
            &|r| {
                let has = in_the_table(r)?;
                let digit = if has.starts_with('0') { '1' } else { '0' };
                Some(if r == one {
                    format!("{digit}{}", &has[1..])
                } else {
                    has
                })
            },
        );
    } else {
        wrong.push(format!(
            "{title}: no program runs alone, and the longer step has one"
        ));
    }
    wrong
}

/// **Two choices of the token stand in the table each at its own question.** The programs of one
/// step size that sample, and those that take the largest logit, take the same arrays, so no check
/// of arrays sees them exchanged, and a request that draws would get the likeliest token in
/// silence. Planted for each size: the digests of the two exchanged in the table; both have to be
/// named, and nothing else.
pub fn choices_apart(
    chips: &str,
    sampled: &[(BatchBucketWire, UnitProgram)],
    greedy: &[(BatchBucketWire, UnitProgram)],
) -> Vec<String> {
    let sizes = |of: &[(BatchBucketWire, UnitProgram)]| of.iter().map(|x| x.0).collect::<Vec<_>>();
    assert_eq!(sizes(sampled), sizes(greedy), "each size has both");
    let all: BTreeSet<UnitProgram> = (sampled.iter().chain(greedy))
        .map(|x| x.1.clone())
        .collect();
    let table = |ran: &UnitProgram| in_the_table(chips, ran);
    let clean = others(&all, table);
    let mut wrong: Vec<String> = clean.iter().map(|w| format!("{}: {}", w.0, w.1)).collect();
    for ((size, one), (_, two)) in sampled.iter().zip(greedy) {
        let exchanged = |ran: &UnitProgram| {
            table(match ran {
                r if r == one => two,
                r if r == two => one,
                r => r,
            })
        };
        let said = others(&all, exchanged);
        let seen: BTreeSet<&str> = said.iter().map(|w| &w.0[..]).collect();
        println!(
            "  PLANTED the two choices of {} rows for {} requests exchanged: refused {seen:?}",
            size.tokens, size.requests
        );
        if one.digest == two.digest || seen != BTreeSet::from([&one.name[..], &two.name[..]]) {
            wrong.push(format!(
                "the two choices of {size:?} exchanged: refused {seen:?}, and not {} and {}",
                one.name, two.name
            ));
        }
    }
    println!(
        "TABLE the two choices apart: {} sizes, {} programs",
        sampled.len(),
        all.len()
    );
    wrong
}

/// How the parts of a merged unit are wired, for whoever holds its text against the chain of its
/// parts: a line `unit <name>`, one a part, `part <program> <slot>=<place> ..`, and
/// `args <place> ..`, what the merged launch is given in its order. A place is `buffer+offset`, by
/// the numbers of the plan of single units.
fn chain(
    mesh: &Mesh,
    q: usize,
    units: &[usize],
    launch: &LaunchWire,
    now: &[Option<BufferIxWire>],
) -> String {
    let mut said = String::new();
    for unit in units {
        let Runs::Program(b, own) = runs(mesh, q, *unit) else {
            continue;
        };
        write!(said, "part {}", b.entry).expect(TAKES_ALL);
        for (p, a) in b.params.iter().zip(&own.args) {
            let (buffer, offset) = place(a).expect("a place");
            write!(said, " {}={}+{offset}", p.name, buffer.0).expect(TAKES_ALL);
        }
        said.push('\n');
    }
    said.push_str("args");
    for a in &launch.args {
        let (buffer, offset) = place(a).expect("a place");
        let was = now.iter().position(|b| *b == Some(buffer));
        write!(said, " {}+{offset}", was.expect("a buffer of the old plan")).expect(TAKES_ALL);
    }
    said.push('\n');
    said
}

/// Counts the texts of the merged plans' units, and says for each what it was made of. A buffer has
/// the arrays that it has in the plan that the merged one was made of. A refusal is counted and is
/// no error. Gives back each unit without the pinned kernel that it has to call. `target`: whose
/// served programs these are, if anybody's. Where its texts are those of this tree's emitter
/// (`mesh_targets.rs`), each whose text the kernel library's table does not have is given back too
/// ([`against_the_table`]): a start asks that table alone. Those of a frozen target are others.
pub fn count_merged(
    mesh: &Mesh,
    now: &(Plans, Vec<PlanMerged>),
    model: &str,
    kernels: &[&str],
    target: Option<&str>,
) -> Vec<String> {
    counted(mesh, now, model, kernels, target).0
}

/// What the lowering makes of the first unit of a merged plan `q` that several units went into.
///
/// # Errors
/// Why it refuses the unit, in the words of [`reason`].
pub fn first_merged(
    mesh: &Mesh,
    now: &(Plans, Vec<PlanMerged>),
    q: usize,
    kernels: &[&str],
) -> Result<Module, String> {
    emitted_first_merged(mesh, now, q, kernels, emit)
}

/// What the check of a unit has against that unit's text, held against its own contract, and how
/// many attentions its body has.
///
/// # Errors
/// As [`first_merged`].
pub fn unchecked_first_merged(
    mesh: &Mesh,
    now: &(Plans, Vec<PlanMerged>),
    q: usize,
    kernels: &[&str],
) -> Result<(Vec<Unchecked>, usize), String> {
    emitted_first_merged(
        mesh,
        now,
        q,
        kernels,
        |d, plan, unit, given, shape, calls| {
            let (done, who) = emit_with_notes(d, plan, unit, given, shape, calls)?;
            let of = d.plans[plan as usize].units[unit as usize].contract;
            let contract = &d.contracts[of.0 as usize];
            let (ops, codecs) = (&d.policy.ops, &d.policy.codecs);
            let attends = |n: &&BodyNodeWire| ops[n.op as usize].id == "coral/attention";
            let attentions = contract.body.iter().filter(attends).count();
            Ok((
                unit_refusals(&done, contract, ops, codecs, &who),
                attentions,
            ))
        },
    )
}

/// The plans cut to that one unit, the module that the lowering makes of it, and where its nodes
/// are there.
///
/// # Errors
/// As [`first_merged`].
pub fn first_merged_alone(
    mesh: &Mesh,
    now: &(Plans, Vec<PlanMerged>),
    q: usize,
    kernels: &[&str],
) -> Result<(DeploymentWire, NotedModule, WhoHasWhat), String> {
    emitted_first_merged(mesh, now, q, kernels, |d, plan, unit, given, shape, all| {
        let (made, who) = emit_with_notes(d, plan, unit, given, shape, all)?;
        let mut alone = d.clone();
        alone.plans = vec![alone.plans.swap_remove(plan as usize)];
        alone.plans[0].units = vec![alone.plans[0].units.swap_remove(unit as usize)];
        Ok((alone, made, who))
    })
}

/// **What the check of a unit has against each program of a merged plan**:
/// how many units it takes, and each refusal by its operator and reason, with the units and the
/// places that have it.
pub fn asked_of_the_check(
    mesh: &Mesh,
    (now, how): &(Plans, Vec<PlanMerged>),
    title: &str,
    kernels: &[&str],
) {
    let d = &now.deployment;
    let (ops, codecs) = (&d.policy.ops, &d.policy.codecs);
    let calls = pinned_calls(mesh.chips, kernels).with_norms_of(mesh.norms);
    let (arrays, _) = all_arrays(mesh).unwrap_or_else(|e| panic!("{e}"));
    let (mut units, mut taken, mut no_text) = (0, 0, 0);
    let mut why: BTreeMap<String, (BTreeSet<(usize, usize)>, usize)> = BTreeMap::new();
    let mut nodes: BTreeMap<String, usize> = BTreeMap::new();
    let mut called: BTreeMap<String, usize> = BTreeMap::new();
    for (q, p) in d.plans.iter().enumerate() {
        let PlanRole::Serving(size) = &now.plans[q].role else {
            continue;
        };
        let number = |((b, offset), a): (At, ProgramArrayWire)| {
            Some(((how[q].buffers[b.0 as usize]?, offset), a))
        };
        let given = given(arrays[q].clone().into_iter().filter_map(number));
        for unit in 0..p.units.len() {
            let mut parts = how[q].now_in.iter().enumerate();
            let runs_one =
                parts.any(|(u, now)| *now == unit && matches!(runs(mesh, q, u), Runs::Program(..)));
            if !runs_one {
                continue;
            }
            units += 1;
            let contract = &d.contracts[p.units[unit].contract.0 as usize];
            let op = |b: usize| ops[contract.body[b].op as usize].id.clone();
            for b in 0..contract.body.len() {
                *nodes.entry(op(b)).or_default() += 1;
            }
            let of = (q as u64, unit as u64);
            let made = emit_with_notes(d, of.0, of.1, &given, MeshShape { chips: 8 }, &calls);
            let said = match made {
                Err(e) => {
                    no_text += 1;
                    vec![format!("NO TEXT: {}", reason(&e))]
                }
                Ok((done, who)) => {
                    let text = hex(&sha256(shown(done.module()).as_bytes()));
                    println!("CHECK {title}: TEXT plan {q} unit {unit} {text}");
                    for c in &done.module().calls {
                        *called.entry(c.name.clone()).or_default() += 1;
                    }
                    let all = unit_refusals(&done, contract, ops, codecs, &who);
                    all.iter()
                        .map(|u| match u {
                            Unchecked::Node(b, why) => format!("node {}: {why}", op(*b)),
                            Unchecked::Output(_, why) => format!("output: {why}"),
                            Unchecked::Rest(_, why) => format!("rest of a result: {why}"),
                            other => format!("{other:?}"),
                        })
                        .collect()
                }
            };
            println!(
                "CHECK {title} {} rows, plan {q} unit {unit}: {} nodes, {} refusals",
                size.tokens,
                contract.body.len(),
                said.len()
            );
            taken += usize::from(said.is_empty());
            for one in said {
                let at = why.entry(one).or_default();
                at.0.insert((q, unit));
                at.1 += 1;
            }
        }
    }
    println!("CHECK {title}: TAKEN {taken} of {units} units, {no_text} without a text");
    for (op, n) in nodes {
        println!("CHECK {title}: OPERATOR {n} nodes of {op}");
    }
    for (name, n) in called {
        println!("CHECK {title}: KERNEL {name} in {n} units");
    }
    for (one, (at, places)) in why {
        println!(
            "CHECK {title}: REFUSED {} units, {places} places: {one}",
            at.len()
        );
    }
}

/// [`first_merged`] by a lowering that hands over more than the text.
fn emitted_first_merged<R>(
    mesh: &Mesh,
    (now, how): &(Plans, Vec<PlanMerged>),
    q: usize,
    kernels: &[&str],
    made: impl FnOnce(
        &DeploymentWire,
        u64,
        u64,
        &BufferArrays,
        MeshShape,
        &PinnedCalls,
    ) -> Result<R, EmitError>,
) -> Result<R, String> {
    let (arrays, _) = all_arrays(mesh)?;
    let number = |((b, offset), a): (At, ProgramArrayWire)| {
        Some(((how[q].buffers[b.0 as usize]?, offset), a))
    };
    let given = given(arrays[q].clone().into_iter().filter_map(number));
    let units = now.deployment.plans[q].units.len();
    let several = |u: &usize| how[q].now_in.iter().filter(|now| *now == u).count() > 1;
    let unit = (0..units).find(several).ok_or("nothing was merged")?;
    let calls = pinned_calls(mesh.chips, kernels).with_norms_of(mesh.norms);
    let shape = MeshShape { chips: 8 };
    let made = made(
        &now.deployment,
        q as u64,
        unit as u64,
        &given,
        shape,
        &calls,
    );
    made.map_err(|w| reason(&w))
}

/// [`count_merged`], and of each step size the program that chooses its tokens: the last one that
/// the step runs.
pub fn counted(
    mesh: &Mesh,
    (now, how): &(Plans, Vec<PlanMerged>),
    model: &str,
    kernels: &[&str],
    target: Option<&str>,
) -> (Vec<String>, Vec<(BatchBucketWire, UnitProgram)>) {
    let served = target.is_some_and(|name| {
        let of = mesh_targets::target(name).unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(
            of.chips, mesh.chips,
            "{name}: these plans are for other chips"
        );
        of.asks_this_tree().unwrap_or_else(|why| panic!("{why}"))
    });
    let d = &now.deployment;
    let shape = MeshShape { chips: 8 };
    let title = format!("{model}MergedByRank");
    let mut choose = vec![];
    let calls = pinned_calls(mesh.chips, kernels).with_norms_of(mesh.norms);
    let mut line = format!("COUNT {title}:");
    let (mut said, mut wrong) = (String::new(), vec![]);
    let mut programs_said = String::new();
    let mut parts_said = BTreeSet::new();
    let (mut names, mut rows) = (BTreeSet::new(), BTreeSet::new());
    // Every unit's program with the question that a start asks for that unit: units that ask the
    // same and run the same stand here once.
    let mut programs_run: BTreeSet<UnitProgram> = BTreeSet::new();
    let mut chains: BTreeMap<String, String> = BTreeMap::new();
    let mut contracts: BTreeMap<String, String> = BTreeMap::new();
    let mut units = 0;
    let mut made: BTreeMap<String, Module> = BTreeMap::new();
    let mut fit = Fit::of(checked(&only_asked_for(now)));
    // What outlives a step has one array in all plans.
    let (arrays, _) = all_arrays(mesh).unwrap_or_else(|e| panic!("{e}"));
    for (q, p) in d.plans.iter().enumerate() {
        let (PlanRole::Serving(size) | PlanRole::Using(size)) = &now.plans[q].role else {
            continue;
        };
        let with = matches!(now.plans[q].role, PlanRole::Using(_));
        if !asked_for(size.tokens, with) {
            continue;
        }
        let was = arrays[q].clone();
        let number = |((b, offset), a): (At, ProgramArrayWire)| {
            Some(((how[q].buffers[b.0 as usize]?, offset), a))
        };
        let given = given(was.into_iter().filter_map(number));
        let (mut good, mut programs) = (0, 0);
        let mut last = None;
        let mut texts = vec![];
        // The units, by their text or refusal and what they were made of.
        let mut gave: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        for unit in 0..p.units.len() {
            let parts = how[q]
                .now_in
                .iter()
                .enumerate()
                .filter(|(_, now)| **now == unit);
            let parts: Vec<&'static Binary> = parts
                .filter_map(|(u, _)| match runs(mesh, q, u) {
                    Runs::Program(b, _) => Some(b),
                    Runs::NoProgram => None,
                })
                .collect();
            if parts.is_empty() {
                continue;
            }
            programs += 1;
            let answer = match emit(d, q as u64, unit as u64, &given, shape, &calls) {
                Ok(module) => {
                    good += 1;
                    if let Some(of) = without_its_kernel(&parts, &module, &calls) {
                        wrong.push(format!(
                            "{title}: {} rows, unit {unit}: no pinned kernel for its {of}",
                            size.tokens
                        ));
                    }
                    let text = module.text();
                    let own = sha256(&text);
                    let wire = program_of(&shown(&module), own).expect("its own head");
                    let digest = hex(&own);
                    let arrays = ProgramWire {
                        text_sha256: own,
                        mesh: module.chips as u32,
                        takes: module.takes.clone(),
                        gives: module.gives.clone(),
                    };
                    let mut faults: Vec<String> =
                        told_apart(&wire, &arrays).err().into_iter().collect();
                    // The start's own writer, which is checked, writes the head that the emitter
                    // printed.
                    if !check_head(&text, &arrays) {
                        faults.push("the start writes another head".into());
                    }
                    // A server's start takes a program's arrays from the vendor's table, by the
                    // text's digest.
                    let of_table = TpuVendor::<crate::Chips>::wire_of(&text, &own);
                    if served && of_table.as_ref() != Some(&wire) {
                        faults.push("the vendor's table says other arrays".into());
                    }
                    // What a pinned kernel has inside is its own list's to say.
                    let mut without = shown(&module);
                    for c in &module.calls {
                        without = without.replace(&c.text, "");
                    }
                    faults.extend(unfit("merged", &without));
                    let at = format!("{title}: {} rows, unit {unit}", size.tokens);
                    wrong.extend(faults.iter().map(|why| format!("{at}: {why}")));
                    let contract = p.units[unit].contract.0 as usize;
                    let join = now.origins[contract].as_ref().and_then(|o| o.join.as_ref());
                    if join.is_some() {
                        fit.launches_merged(q, unit, wire.clone());
                    } else {
                        fit.launches(q, unit, wire.clone());
                    }
                    // A merged program goes by its text: equal units of two layers, sizes or models
                    // have one. A unit that nothing was merged with runs the program of its kernel,
                    // under that name.
                    let name = match join {
                        Some(_) => format!("merged_{}", &digest[..12]),
                        None => parts[0].entry.to_string(),
                    };
                    if names.insert(format!("{name} {digest}\n")) {
                        writeln!(programs_said, "{name} {wire:?}").expect(TAKES_ALL);
                    }
                    let question = join.map(|join| {
                        let asked = question_of(join, p.frame.buffers.len() as u64);
                        asked.expect("fixed places")
                    });
                    if let Some(asked) = &question {
                        rows.insert(format!("{name} {digest} {asked}\n"));
                    }
                    units += 1;
                    let launch = &d.contracts[contract].events[0].launches[0];
                    let in_it = (how[q].now_in.iter().enumerate()).filter(|(_, now)| **now == unit);
                    let of: Vec<usize> = in_it.map(|(u, _)| u).collect();
                    chains
                        .entry(name.clone())
                        .or_insert_with(|| chain(mesh, q, &of, launch, &how[q].buffers));
                    texts.push((unit, name.clone(), digest.clone()));
                    if folder_of(&title).is_some() {
                        let c = &d.contracts[contract];
                        let bound = &p.units[unit].binding.inputs;
                        let of = contracts.entry(size_named(now, q).1).or_default();
                        *of += &mesh_contracts::lines(&d.policy.ops, (size.tokens, unit), c, bound);
                    }
                    let ran = UnitProgram {
                        name,
                        question,
                        digest: digest.clone(),
                    };
                    last = Some(ran.clone());
                    programs_run.insert(ran);
                    made.entry(digest.clone()).or_insert(module);
                    digest
                }
                Err(w) => format!("REFUSED {}", reason(&w)),
            };
            let of: Vec<&str> = parts.iter().map(|b| stem(b)).collect();
            gave.entry((answer, of.join(" "))).or_default().push(unit);
        }
        assert!(programs > 0, "plan {q}: no unit has a program");
        choose.extend(last.map(|ran| (*size, ran)));
        if let Some(folder) = folder_of(&title) {
            let at = folder.join(order_file(now, q));
            std::fs::write(at, merged_order(d, q, &given, &texts)).expect("the order");
        }
        for ((answer, of), units) in &gave {
            parts_said.insert(format!("{answer} {of}\n"));
            writeln!(
                said,
                "  {of} | {} units from {} on, {} rows | {answer}",
                units.len(),
                units[0],
                size.tokens
            )
            .expect(TAKES_ALL);
        }
        write!(
            line,
            " {good} of {programs} programs ({} rows),",
            size.tokens
        )
        .expect(TAKES_ALL);
    }
    println!("{said}{line} {} different texts", made.len());
    let (mut before, mut rounded) = (0, 0);
    for m in made.values() {
        let (sums, others) = norms_of_sums(m);
        (before, rounded) = (before + sums, rounded + others);
    }
    println!(
        "NORMS {title}: {before} read a sum before its rounding, {rounded} one that was rounded"
    );
    let amiss = match mesh.norms {
        NormInput::BeforeRounding => rounded,
        NormInput::AsStored => before,
    };
    // A step has norms of sums, so a count of none has seen nothing.
    if amiss > 0 || before + rounded == 0 {
        wrong.push(format!(
            "{title}: {amiss} of {} norms of a sum read it in another way than the target says",
            before + rounded
        ));
    }
    // The texts stand before the faults are planted, whatever these say.
    if let Some(folder) = folder_of(&title) {
        write_modules(&folder, &made);
        let names: String = names.into_iter().collect();
        std::fs::write(folder.join("names"), names).expect("the names");
        std::fs::write(folder.join("programs"), programs_said).expect("the programs");
        let parts: String = parts_said.into_iter().collect();
        std::fs::write(folder.join("parts"), parts).expect("the parts");
        let chains: String = (chains.iter().map(|(n, c)| format!("unit {n}\n{c}"))).collect();
        std::fs::write(folder.join("chains"), chains).expect("the chains");
        for (of, said) in contracts {
            let at = folder.join(format!("contracts{of}"));
            std::fs::write(at, said).expect("the contracts");
        }
        // What `programs/rows.rs` of the kernel library is written from.
        let rows: String = rows.into_iter().collect();
        std::fs::write(folder.join("rows"), rows).expect("the rows");
    }
    let (line, misfits) = fit.verdict();
    println!("{title}: {line}");
    wrong.extend(misfits.iter().map(|w| format!("{title}: {w}")));
    if served {
        println!("TABLE {title}: {units} units, each asked for its own program");
        wrong.extend(against_the_table(&title, mesh.chips, &programs_run));
    }
    (wrong, choose)
}
