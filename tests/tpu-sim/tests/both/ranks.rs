//! **Faults between the ranks of a model with experts, planted in a plan, in a program's data or in
//! its text**: what no model's name stands in. The file that takes them in says whose [`Model`] it
//! is, what its start is given, and of which numbers a row's scores are ([`SCORES`]).
use super::looks::{exchanged, refused, renamed, TURN};
use super::{Model, GIVEN, SCORES};
use coral_plan_schema::data::{ArgWire, ContractWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramPlaceWire::OnChip;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramResultWire, ProgramWire};
use coral_tpu_sim::chips::{said as chips_said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for, Running};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted, CHIPS};

/// The words of an answer.
pub const WORDS: usize = 6;

/// The two ranks that are exchanged.
pub const RANKS: [u32; 2] = [3, 5];

/// An array by its numbers and its shape.
pub type Kind = (ElementWire, &'static [u64]);

/// Whether `a` is the array `of` on chip `chip`.
pub fn is(a: &ProgramArrayWire, of: Kind, chip: u32) -> bool {
    (a.element, &a.shape[..], a.place) == (of.0, of.1, OnChip(chip))
}

/// The merged program that a contract launches.
pub fn program(c: &ContractWire) -> Option<&'static Emitted> {
    let mut launches = c.events.iter().flat_map(|e| &e.launches);
    let digest = &launches.next()?.digest;
    let mut merged = all_of::<Model>().iter().filter(|p| !p.asked.is_empty());
    merged.find(|p| p.sha256[..] == **digest)
}

/// Says of the plan that the two ranks have each other's array `of`, in every place of the first
/// merged unit that takes it.
pub fn exchanged_in_the_plan(what: &str, of: Kind) -> String {
    refused::<Model>(&GIVEN, &format!("in the plan: {what}"), |c| {
        let mut all = c.plan.contracts.iter_mut();
        let one = all.find_map(|c| {
            let wire = &program(c)?.wire;
            let args = &c.events[0].launches[0].args;
            let on = |chip| {
                let t = wire.takes.iter().find(|t| is(&t.array, of, chip))?;
                match &args[t.slot as usize] {
                    ArgWire::Ptr { buffer, .. } => Some(*buffer),
                    _ => None,
                }
            };
            let pair: (BufferIxWire, BufferIxWire) = (on(RANKS[0])?, on(RANKS[1])?);
            Some((c, pair))
        });
        let (c, (a, b)) = one.expect("a merged unit takes it");
        renamed(c, &exchanged(a, b));
    })
}

/// The data of `p` in which the first arrays `of` of the two ranks lie on each other's chip, as
/// they come in and as they go back in place.
pub fn places_exchanged(p: &Emitted, of: Kind) -> (ProgramWire, String) {
    let (mut wire, text) = EmittedPrograms::of(p);
    let at = |chip| wire.takes.iter().position(|t| is(&t.array, of, chip));
    let (Some(a), Some(b)) = (at(RANKS[0]), at(RANKS[1])) else {
        return (wire, text);
    };
    for (at, to) in [(a, RANKS[1]), (b, RANKS[0])] {
        wire.takes[at].array.place = OnChip(to);
        let mut back = wire.gives.iter_mut();
        if let Some(g) = back.find(|g| g.into == ProgramResultWire::InPlace(at as u32)) {
            g.array.place = OnChip(to);
        }
    }
    (wire, text)
}

/// `text` with `new` for each `name` that stands in it as a whole word.
pub fn with_name(text: &str, name: &str, new: &str) -> String {
    let mut parts = text.split(name);
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let longer = part.starts_with(|c: char| c.is_ascii_digit());
        out.push_str(if longer { name } else { new });
        out.push_str(part);
    }
    out
}

/// Lines that make `%{name}is`, which is true on chip `chip` alone, in the dimensions `shape`.
pub fn on_chip(name: &str, chip: u32, shape: &str) -> String {
    let own = format!("tensor<{shape}xi32>");
    [
        format!("  %{name}r = \"stablehlo.replica_id\"() : () -> tensor<ui32>"),
        format!("  %{name}n = \"stablehlo.convert\"(%{name}r) : (tensor<ui32>) -> tensor<i32>"),
        format!("  %{name}a = \"stablehlo.broadcast_in_dim\"(%{name}n) <{{broadcast_dimensions = array<i64>}}> : (tensor<i32>) -> {own}"),
        format!("  %{name}c = \"stablehlo.constant\"() <{{value = dense<{chip}> : {own}}}> : () -> {own}"),
        format!("  %{name}is = \"stablehlo.compare\"(%{name}a, %{name}c) <{{comparison_direction = #stablehlo<comparison_direction EQ>}}> : ({own}, {own}) -> tensor<{shape}xi1>"),
        String::new(),
    ]
    .join("\n")
}

/// The line that makes `%{name}`: `yes` where `%{name}is` holds, and `no` elsewhere.
pub fn chosen(name: &str, shape: &str, element: &str, yes: &str, no: &str) -> String {
    let of = format!("tensor<{shape}x{element}>");
    format!("  %{name} = \"stablehlo.select\"(%{name}is, {yes}, {no}) : (tensor<{shape}xi1>, {of}, {of}) -> {of}\n")
}

/// Every line of `text` by which each chip gets the scores of all ranks: where it ends, the scores'
/// name and their dimensions. Each choice of experts begins with one.
pub fn choices(text: &str) -> Vec<(usize, String, String)> {
    let mut at = 0;
    let mut found = vec![];
    for line in text.split_inclusive('\n') {
        at += line.len();
        if let Some((name, rest)) = line.split_once(" = \"stablehlo.all_gather\"(") {
            let shape = rest.rsplit_once("-> tensor<").expect("its type").1;
            let shape = shape.trim_end().strip_suffix(&format!("x16x{SCORES}>"));
            if let Some(rows) = shape {
                found.push((at, name.trim().to_string(), format!("{rows}x16")));
            }
        }
    }
    found
}

/// The program `p` in which chip 3 does not keep to what chip 0 gives all chips behind each choice:
/// the first value of `element` that is given, three numbers a row. In its place it has what
/// `lines` make as `%{name}m`, of the value's name and type. The value comes out of a sum of its
/// own, or, on v6e, as its own numbers out of one sum that has the choice and its shares.
pub fn keeps_its_own(
    p: &Emitted,
    element: &str,
    lines: impl Fn(&str, &str, &str) -> String,
) -> (ProgramWire, String) {
    let (wire, mut text) = EmittedPrograms::of(p);
    for (n, (at, _, shape)) in choices(&text).into_iter().enumerate().rev() {
        let rows = shape.strip_suffix("x16").expect("rows of scores");
        let (shape, name) = (format!("{rows}x3"), format!("p{n}"));
        let of = format!("tensor<{shape}x{element}>");
        let end_of = |end: String| text[at..].find(&end).map(|i| at + i + end.len());
        let behind_sum = end_of(format!("  }}) : ({of}) -> {of}\n"));
        let out_of_one = end_of(format!(") : (tensor<{shape}xui32>) -> {of}\n"));
        let to = behind_sum.into_iter().chain(out_of_one).min();
        let to = to.expect("the value is given to all");
        let sum = "\"stablehlo.all_reduce\"(";
        let given = text[..to].rfind(sum).expect("by a sum over the chips");
        assert!(given > at, "the sum stands behind the choice");
        // The value's line is that of the sum if it comes out of its own, else the last one.
        let inside = if behind_sum == Some(to) {
            given
        } else {
            to - 1
        };
        let line = text[..inside].rfind('\n').expect("a line before it") + 1;
        let value = text[line..].split_once(" = ").expect("its name").0.trim();
        let value = value.to_string();
        let (before, behind) = text.split_at(to);
        text = [
            before,
            &on_chip(&name, 3, &shape),
            &lines(&name, &value, &of),
            &chosen(&name, &shape, element, &format!("%{name}m"), &value),
            &with_name(behind, &value, &format!("%{name}")),
        ]
        .concat();
    }
    (wire, text)
}

/// Where the first line of the program's body begins.
pub fn body(text: &str) -> usize {
    text.find("  %v0 = ").expect("its first line")
}

/// A server on chips with the programs `P`, and a prompt that may be asked.
pub fn asked<P: Programs>(name: &'static str) -> (Running, Sure) {
    let right = (0..2_000)
        .find_map(|s| Sure::by::<Model>(prompt(s, 9), WORDS).ok())
        .expect("a prompt that may be asked");
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{name}: {e:#?}"));
    (server, right)
}

/// Holds that the comparison of the copies ends the first run in which the fault of `P` shows.
pub fn copies_differ<P: Programs>(name: &'static str, chip: u32) {
    assert!(chip < CHIPS);
    let _turn = TURN.lock();
    let (server, right) = asked::<P>(name);
    let reply = server.ask(&right.prompt, WORDS);
    reached::<Model, P>();
    let said = chips_said::<P>().all();
    println!("{name}: {said:#?}");
    assert_eq!(reply.words(), None, "{}", reply.0);
    let says = format!("has to be the same on all chips, and it is another one on chip {chip},");
    assert!(said.iter().any(|l| l.contains(&says)), "{said:#?}");
}
