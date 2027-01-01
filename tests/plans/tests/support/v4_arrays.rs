//! The arrays under the pointers of V4's launches, by the names of the programs' parameters and the
//! sizes that each program names, as `coral_kernel_tpu::binaries::ranks::slots` says them. Numbers
//! that are only moved, kept or handed on lie as their bits, and weights that are computed on as
//! numbers.
use coral_kernel_tpu::binaries::ALL;
use coral_kernel_tpu::declared::all_codes;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays};
use coral_plan_schema::binary::{Binary, BinaryParam, BinaryParamKind};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire};
use std::collections::BTreeMap;

/// The program that a launch names by its digest.
pub fn program(l: &LaunchWire) -> Option<&'static Binary> {
    let name = all_codes().find(|c| c.1[..] == l.digest[..])?.0;
    let all = ALL.iter().flat_map(|l| l.iter()).copied();
    all.into_iter().find(|b| b.entry == name)
}

/// A parameter's name without its chip, and the chip: a digit behind a letter or behind the second
/// store's name. `closed_4` and `table_2` are there once.
pub fn slot_of(name: &str) -> (&str, Option<u32>) {
    let own = name.trim_end_matches(|c: char| c.is_ascii_digit());
    let each = own.ends_with(|c: char| c.is_ascii_alphabetic()) || own.ends_with("_2_");
    match name[own.len()..].parse() {
        Ok(chip) if each => (own, Some(chip)),
        _ => (name, None),
    }
}

/// The shape of the array under parameter `name` of `b`, without its chip.
fn shape(b: &Binary, name: &str) -> Result<Vec<u64>, String> {
    let has = |n: &str| b.consts.iter().find(|c| c.0 == n).map(|c| c.1 as u64);
    let missing = std::cell::Cell::new(None);
    let n = |n: &'static str| {
        has(n).unwrap_or_else(|| {
            missing.set(Some(n));
            1
        })
    };
    let is = |what: &str| b.entry.contains(what);
    let rows = n("ROWS");
    let row = |w: u64| vec![rows, w];
    let weights = || n("COPIES") * (2 + n("COPIES"));
    let (entries, mixing, experts) = (is("entry_row"), is("_mix_"), is("_experts_"));
    let each = || n("PAGE") / n("BLOCK");
    // Turned numbers lie two positions in a row, where a page has as many.
    let turned = |pages: u64, positions: u64| match positions * n("TURNED") {
        all if all % 128 == 0 => vec![pages, all / 128, 128],
        // A page of one entry, or an entry of one number, has no side for it: an array with a side
        // of 1 lies turned round on a chip, and each reader would lay all of it anew.
        _ if positions == 1 => vec![pages, n("TURNED")],
        _ => vec![pages, positions, n("TURNED")],
    };
    let coded = |pages: u64, positions: u64| match positions {
        1 => vec![pages, 512],
        _ => vec![pages, positions, 512],
    };
    let made = match name {
        "tok" | "leaf" | "has" | "src" | "seat" | "closed" | "closed_4" | "closed_128"
        | "slots" | "slots_2" | "pick_rows" | "pos" => vec![rows],
        "last" => vec![n("KEPT")],
        "starts" => vec![n("REQUESTS") + 1],
        "listed" => vec![n("REQUESTS")],
        "which" => vec![rows.div_ceil(n("BLOCK")) + n("REQUESTS")],
        "group_start" => vec![n("GROUPS")],
        "single" => vec![n("SINGLES")],
        "words" => row(7),
        "table" if is("embed") => vec![n("VOCAB"), n("WIDTH")],
        "table" if is("route_named") => vec![n("VOCAB"), 2 * n("TOP_K")],
        "table" => vec![n("REQUESTS"), n("TABLE_ROW")],
        "table_2" => vec![n("REQUESTS"), 40_960 / n("PAGE")],
        "turns" => vec![
            n("TABLE_ROWS"),
            has("TURNED").or(has("PAIRS").map(|p| 2 * p)).unwrap_or(64),
        ],
        "out" if is("heads") => vec![rows],
        "out" if is("embed") => row(n("WIDTH")),
        "x" | "out" if experts => row(n("HIDDEN")),
        "x" if is("picked") => vec![n("OF_ROWS"), n("K")],
        "x" if is("turned_back") => vec![rows, n("HEADS"), n("STAYS") + 2 * n("PAIRS")],
        "x" if has("WIDTH").is_some() => row(n("WIDTH")),
        "x" => row(has("GROUPS").unwrap_or(1) * n("K")),
        "k" => row(n("K")),
        "w" if has("K").is_some() => vec![has("GROUPS").unwrap_or(1) * n("N"), n("K")],
        "w" => vec![n("WIDTH")],
        "scale" if is("_mix_last") => vec![1],
        "scale" if mixing => vec![n("SCALES")],
        "scale" => vec![
            has("GROUPS").unwrap_or(1) * n("N") / n("BLOCK"),
            n("K") / n("BLOCK"),
        ],
        "y" if is("turned_back") => vec![rows, n("HEADS"), n("STAYS") + 2 * n("PAIRS")],
        "y" if has("WIDTH").is_some() => row(n("WIDTH")),
        "y" if has("N").is_some() => row(has("GROUPS").unwrap_or(1) * n("N")),
        "y" => row(n("K")),
        "gate" | "up" => row(n("WIDTH")),
        "q" | "query" if is("queries") => vec![rows, n("HEADS"), n("STAYS") + 2 * n("PAIRS")],
        "q" if is("choice") => vec![rows, n("HEADS"), n("WIDTH")],
        "q" | "out" => vec![rows, n("HEADS"), n("STAYS") + n("TURNED")],
        "sink" => vec![n("HEADS")],
        "row" => row(n("STAYS") + n("TURNED")),
        "coded" if entries => coded(n("ENTRY_PAGES"), each()),
        "coded" => vec![n("PAGES"), n("PAGE"), 512],
        "turned" if entries => turned(n("ENTRY_PAGES"), each()),
        "turned" => turned(n("PAGES"), n("PAGE")),
        "entries" => coded(n("ENTRY_PAGES"), each()),
        "entry_turned" => turned(n("ENTRY_PAGES"), each()),
        "index" if is("choice") => vec![n("PAGES"), n("EACH"), n("WIDTH")],
        "index" => vec![n("ENTRY_PAGES"), each(), n("CODES")],
        "index_scales" if is("choice") => vec![n("PAGES"), n("EACH")],
        "index_scales" => vec![n("ENTRY_PAGES"), each()],
        "values" | "gates" => row(n("WIDTH")),
        "values_2_" | "gates_2_" => row(n("INDEX")),
        "places" => vec![n("BLOCK"), n("WIDTH")],
        "places_2_" => vec![n("BLOCK"), n("INDEX")],
        "raw" if entries => vec![n("PAGES"), n("PAGE"), n("ROW")],
        "raw" => vec![
            n("PAGES"),
            n("PAGE"),
            // With the zeros that fill a row, where its contract says how long one is.
            has("ROW").unwrap_or_else(|| 2 * (n("WIDTH") + has("INDEX").unwrap_or(0))),
        ],
        "taken" => row(n("TRUTHS")),
        "told" => row(8 * n("PLACES") / 32),
        "weight" if is("choice") => row(n("HEADS")),
        // The norm is of the entry itself: a block of 4 has twice as many values, and half of them
        // are the block's before.
        "weight" if entries => vec![has("CODES").unwrap_or_else(|| n("STAYS") + n("TURNED"))],
        "weight" => vec![n("WIDTH")],
        "copies" | "old" | "new" => row(n("COPIES") * n("WIDTH")),
        "matrix" if is("_mix_last") => vec![n("COPIES"), n("COPIES") * n("WIDTH")],
        "matrix" => vec![weights(), n("COPIES") * n("WIDTH")],
        "base" if is("_mix_last") => vec![n("COPIES")],
        "base" => vec![weights()],
        "post" | "old_post" => row(n("COPIES")),
        "comb" | "old_comb" => row(n("COPIES") * n("COPIES")),
        "logits" => row(n("EXPERTS")),
        "bias" => vec![n("EXPERTS")],
        "weights" | "shares" | "ids" => row(n("TOP_K")),
        "gate_up" => vec![n("COUNT"), 2, n("INNER"), n("HIDDEN") / 2],
        "gate_up_scales" => vec![n("COUNT"), 2, n("INNER"), n("HIDDEN") / n("CODES")],
        "down" => vec![n("COUNT"), n("HIDDEN"), n("INNER") / 2],
        "down_scales" => vec![n("COUNT"), n("HIDDEN"), n("INNER") / n("CODES")],
        "shared_row" => row(n("SHARED")),
        "shared_down" => vec![n("HIDDEN"), n("SHARED")],
        "shared_scale" => vec![n("HIDDEN") / 128, n("SHARED") / 128],
        _ => return Err(format!("{}: no array is known for {name}", b.entry)),
    };
    match missing.get() {
        None => Ok(made),
        Some(of) => Err(format!("{}: {name} without {of}", b.entry)),
    }
}

/// What the array under parameter `name` of `b` has: a weight the numbers, and all else the bits.
fn element(b: &Binary, name: &str, p: &BinaryParam) -> Result<ElementWire, String> {
    let BinaryParamKind::PtrTo(f) = p.kind else {
        return Err(format!("{}: {name} is no address", b.entry));
    };
    let weight = match name {
        "w" | "turns" | "sink" | "places" | "places_2_" | "matrix" | "scale" | "base" | "bias"
        | "shared_scale" => true,
        "weight" => !b.entry.contains("choice"),
        _ => false,
    };
    // The experts of each word: a chip has no integers of 64 bits, so the table lies in halves.
    if (name, b.entry.contains("route_named")) == ("table", true) {
        return Ok(ElementWire::I32);
    }
    Ok(match (f.name(), weight) {
        ("bf16", true) => ElementWire::Bf16,
        ("bf16", false) => ElementWire::U16,
        ("f32", true) => ElementWire::F32,
        ("f32", false) => ElementWire::U32,
        ("fp8_e4m3", _) => ElementWire::F8E4M3Fn,
        ("u8", _) => ElementWire::U8,
        ("u32", _) => ElementWire::U32,
        ("i32", _) => ElementWire::I32,
        ("i64", _) => ElementWire::I64,
        (other, _) => return Err(format!("{}: {name} of {other}", b.entry)),
    })
}

/// The arrays of the launch of `unit`.
pub fn arrays(d: &DeploymentWire, plan: usize, unit: usize) -> Result<BufferArrays, String> {
    let c = &d.contracts[d.plans[plan].units[unit].contract.0 as usize];
    let launch = &c.events[0].launches[0];
    let b = program(launch).ok_or("a launch of no program")?;
    let mut all = vec![];
    for (a, p) in launch.args.iter().zip(b.params) {
        let ArgWire::Ptr { buffer, offset } = a else {
            continue;
        };
        let (own, chip) = slot_of(p.name);
        let array = ProgramArrayWire {
            element: element(b, own, p)?,
            shape: shape(b, own)?,
            place: chip.map_or(ProgramPlaceWire::Whole, ProgramPlaceWire::OnChip),
        };
        all.push(ArrayAt {
            buffer: BufferIxWire(buffer.0),
            offset: offset.linear.constant as u64,
            array,
        });
    }
    Ok(BufferArrays { arrays: all })
}

/// The tables by which the ports of `c` find their members and that no program is given: how long
/// the requests are, where their lists and windows begin, what they had before the step. They lie
/// one behind the other in a buffer of the step's words, and each is an array of its own, as
/// `mesh_texts.rs` has them of a served plan. `given` are the arrays that the programs have.
pub fn tables_beside(c: &ContractWire, given: &[ArrayAt], size: BatchBucketWire) -> Vec<ArrayAt> {
    let holds = |b: BufferIxWire, at: u64| {
        given.iter().filter(|a| a.buffer == b).any(|a| {
            let width = match a.array.element {
                ElementWire::I32 | ElementWire::U32 | ElementWire::F32 => 4,
                ElementWire::I64 => 8,
                ElementWire::Bf16 | ElementWire::U16 => 2,
                _ => 1,
            };
            (a.offset..a.offset + a.array.shape.iter().product::<u64>() * width).contains(&at)
        })
    };
    let mut all: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for p in &c.inputs {
        let pin = p.pin.iter().flat_map(|p| &p.guards);
        let sums = p.view.guards.iter().chain([&p.members]).chain(pin);
        for (_, w) in sums.flat_map(|a| &a.words) {
            let at = w.index.constant * w.kind.width() as i64;
            let at = u64::try_from(at).expect("a place in the buffer");
            if holds(w.buffer, at) {
                continue;
            }
            assert_eq!(w.kind, WordKindWire::I32, "a table of other numbers");
            let by_row = w.index.terms == [(1, VarWire::Dim(0))];
            let many = if by_row { size.tokens } else { size.requests };
            all.insert((w.buffer.0, at), many);
        }
    }
    // A table with a word a row that the launch's facts alone name: the first row of a row's group.
    for f in c.events.iter().flat_map(|e| &e.int_pre) {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = f
        else {
            continue;
        };
        if bounds.first() != Some(&c.items.linear) {
            continue;
        }
        for (_, w) in guards.iter().chain([conclusion]).flat_map(|a| &a.words) {
            let at = w.index.constant * w.kind.width() as i64;
            let at = u64::try_from(at).expect("a place in the buffer");
            let by_row = w.index.terms == [(1, VarWire::Dim(0))] && w.kind == WordKindWire::I32;
            if by_row && !holds(w.buffer, at) {
                all.insert((w.buffer.0, at), size.tokens);
            }
        }
    }
    let one = |((b, offset), many)| ArrayAt {
        buffer: BufferIxWire(b),
        offset,
        array: ProgramArrayWire {
            element: ElementWire::I32,
            shape: vec![many],
            place: ProgramPlaceWire::Whole,
        },
    };
    all.into_iter().map(one).collect()
}
