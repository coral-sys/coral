//! **Whole steps that do one thing otherwise**, by a change of the program's text on all chips: its
//! arrays and its data stay right, so no look before the launch can tell.
use crate::texts::Emitted;
use coral_plan_schema::program::ProgramPlaceWire::OnChip;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire};
use std::collections::BTreeMap;

/// `line` with `new` for the name `old` where it stands as a whole word.
#[must_use]
pub fn with_name(line: &str, old: &str, new: &str) -> String {
    let mut parts = line.split(old);
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let longer = part.starts_with(|c: char| c.is_ascii_digit());
        out.push_str(if longer { old } else { new });
        out.push_str(part);
    }
    out
}

/// What a line makes, and the first thing that it makes it from.
fn made_from(line: &str) -> Option<(&str, &str)> {
    let (made, rest) = line.trim().split_once(" = ")?;
    let first = rest.split_once("\"(")?.1.split([',', ')']).next()?;
    Some((made, first))
}

/// A kind of array that outlives a step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lasting {
    /// Keys and values.
    Pool,
    /// The inputs that a recurrent layer keeps.
    Inputs,
    /// The memory of one.
    Memory,
}

/// What a planted program does otherwise.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Otherwise {
    /// Whatever reads a pool behind its store takes it as it came in: a row sees none of its step.
    ReadsBefore,
    /// The first array of this kind leaves the program as it came in: one layer's store is left
    /// out.
    KeepsNothing(Lasting),
    /// Whatever reads a pool behind its store takes, on chip 0, that of chip 4.
    ReadsAnotherRank,
    /// The first two entries of this table are exchanged: of `slots` two rows lie in each other's
    /// place, of `to` two requests' states.
    Exchanged(&'static str),
    /// The first entry of this table stands in the second place too.
    Twice(&'static str),
    /// No row of a recurrent step goes on from the row before it: each starts from the stored
    /// memory.
    StartsAgain,
    /// A request that is longer than this and goes on from a state writes its next one where that
    /// one stands: as if the state that is kept for others had been set aside one launch late.
    SetAsideLate(i64),
    /// A piece goes on from what its request's own unit has, whatever that is: nobody brought back
    /// the state of the place where it begins, and one that begins a text does not begin from
    /// nothing.
    LeftAsItWas {
        /// So it is with a request that is longer than this behind its piece.
        beyond: i64,
        /// Or with every request of a step that has such a one.
        by_step: bool,
    },
}

/// The arguments of a chip that `p` takes for good and that are of the kind `of`, by their names.
fn lasting(p: &Emitted, of: Lasting) -> Vec<String> {
    let on_chip_0 = |a: &ProgramArrayWire| !matches!(a.place, OnChip(c) if c != 0);
    let own = p.wire.takes.iter().filter(|t| on_chip_0(&t.array));
    let memory = |a: &ProgramArrayWire| a.element == ElementWire::U32 && a.shape.len() == 4;
    // A row of kept inputs may be cut into tiles, which is one axis more. So many has a pool of
    // latents too, and inputs are kept beside a memory alone.
    let beside_memory = own.clone().any(|t| t.donated && memory(&t.array));
    let is = |a: &ProgramArrayWire| match (of, a.element, a.shape.len()) {
        (Lasting::Pool, ElementWire::U16, 5) => true,
        (Lasting::Pool, ElementWire::U16, 4) => !beside_memory,
        (Lasting::Inputs, ElementWire::U16, 3 | 4) => beside_memory,
        (Lasting::Memory, _, _) => memory(a),
        _ => false,
    };
    let all = own.enumerate().filter(|(_, t)| t.donated && is(&t.array));
    all.map(|(at, _)| format!("%arg{at}")).collect()
}

/// The type of the argument `name`, as the head of `text` has it.
fn type_of(text: &str, name: &str) -> String {
    let from = text.find(&format!("{name}: ")).expect("the argument") + name.len() + 2;
    text[from..]
        .split_once('>')
        .expect("its type")
        .0
        .to_string()
        + ">"
}

/// `text` with the first two entries of its argument `at` exchanged wherever it is read; `twice`:
/// with the first in both places.
fn instead(text: &str, at: usize, twice: bool) -> (String, usize) {
    let name = format!("%arg{at}");
    let of = type_of(text, &name);
    let (rows, element) = of["tensor<".len()..of.len() - 1]
        .split_once('x')
        .expect("a list");
    let part = |n: u64| format!("tensor<{n}x{element}>");
    let slice = |made: &str, from: u64, to: u64| {
        format!("  {made} = \"stablehlo.slice\"({name}) <{{start_indices = array<i64: {from}>, limit_indices = array<i64: {to}>, strides = array<i64: 1>}}> : ({of}) -> {}\n", part(to - from))
    };
    let n: u64 = rows.parse().expect("a length");
    let begins = text.find("  %v0 = ").expect("its first line");
    let (head, lines) = text.split_at(begins);
    let new = with_name(lines, &name, "%exchanged");
    let changed = lines
        .lines()
        .zip(new.lines())
        .filter(|(a, b)| a != b)
        .count();
    let made = [
        slice("%second", 1, 2),
        slice("%first", 0, 1),
        slice("%others", 2, n),
        format!("  %exchanged = \"stablehlo.concatenate\"({}, %first, %others) <{{dimension = 0 : i64}}> : ({}, {}, {}) -> {of}\n", if twice { "%first" } else { "%second" }, part(1), part(1), part(n - 2)),
    ];
    (format!("{head}{}{new}", made.concat()), changed)
}

/// `text` with a table `to` in which a request of more than `beyond` positions that has a state
/// writes into the unit that it reads. `at`: the arguments `to`, `from`, `has` and `lens`.
fn set_aside_late(text: &str, [to, from, has, lens]: [usize; 4], beyond: i64) -> (String, usize) {
    let [to, from, has, lens] = [to, from, has, lens].map(|at| format!("%arg{at}"));
    let [of, each] = [&to, &lens].map(|name| type_of(text, name));
    assert_eq!(
        [&from, &has].map(|name| type_of(text, name)),
        [of.clone(), of.clone()]
    );
    let rows = each.strip_prefix("tensor<").and_then(|t| t.split_once('x'));
    let n: u64 = rows.and_then(|x| x.0.parse().ok()).expect("a length");
    let is = format!("tensor<{n}xi1>");
    let all = |made: &str, n: i64, t: &str| {
        format!("  {made} = \"stablehlo.constant\"() <{{value = dense<{n}> : {t}}}> : () -> {t}\n")
    };
    let above = |made: &str, a: &str, b: &str, t: &str| {
        format!("  {made} = \"stablehlo.compare\"({a}, {b}) <{{comparison_direction = #stablehlo<comparison_direction GT>}}> : ({t}, {t}) -> {is}\n")
    };
    let made = [
        all("%beyond", beyond, &each),
        all("%nothing", 0, &of),
        above("%is_long", &lens, "%beyond", &each),
        above("%goes_on", &has, "%nothing", &of),
        format!("  %is_late = \"stablehlo.and\"(%is_long, %goes_on) : ({is}, {is}) -> {is}\n"),
        format!(
            "  %late = \"stablehlo.select\"(%is_late, {from}, {to}) : ({is}, {of}, {of}) -> {of}\n"
        ),
    ];
    let begins = text.find("  %v0 = ").expect("its first line");
    let (head, lines) = text.split_at(begins);
    let new = with_name(lines, &to, "%late");
    let differ = lines.lines().zip(new.lines()).filter(|(a, b)| a != b);
    let changed = differ.count();
    (format!("{head}{}{new}", made.concat()), changed)
}

/// `text` in which a request that is longer than `beyond`, or each of a step that has such a one if
/// `by_step`, goes on from the unit that it writes, and always from a state. `at`: the arguments
/// `to`, `from`, `has` and `lens`.
fn left_as_it_was(text: &str, at: [usize; 4], beyond: i64, by_step: bool) -> (String, usize) {
    let [to, from, has, lens] = at.map(|at| format!("%arg{at}"));
    let [of, each] = [&to, &lens].map(|name| type_of(text, name));
    assert_eq!(
        [&from, &has].map(|name| type_of(text, name)),
        [of.clone(), of.clone()]
    );
    let rows = each.strip_prefix("tensor<").and_then(|t| t.split_once('x'));
    let n: u64 = rows.and_then(|x| x.0.parse().ok()).expect("a length");
    let is = format!("tensor<{n}xi1>");
    let all = |made: &str, n: i64, t: &str| {
        format!("  {made} = \"stablehlo.constant\"() <{{value = dense<{n}> : {t}}}> : () -> {t}\n")
    };
    let pick = |made: &str, a: &str, b: &str| {
        format!(
            "  {made} = \"stablehlo.select\"(%is_long, {a}, {b}) : ({is}, {of}, {of}) -> {of}\n"
        )
    };
    let number = each.split_once('x').map(|x| format!("tensor<{}", x.1));
    let number = number.expect("the type of one length");
    let longest = [
        format!("  %none_yet = \"stablehlo.constant\"() <{{value = dense<0> : {number}}}> : () -> {number}\n"),
        format!("  %longest = \"stablehlo.reduce\"({lens}, %none_yet) <{{dimensions = array<i64: 0>}}> ({{\n  ^bb0(%a: {number}, %b: {number}):\n    %c = \"stablehlo.maximum\"(%a, %b) : ({number}, {number}) -> {number}\n    \"stablehlo.return\"(%c) : ({number}) -> ()\n  }}) : ({each}, {number}) -> {number}\n"),
        format!("  %of_the_step = \"stablehlo.broadcast_in_dim\"(%longest) <{{broadcast_dimensions = array<i64>}}> : ({number}) -> {each}\n"),
    ]
    .concat();
    let whose = if by_step { "%of_the_step" } else { &*lens };
    let made = [
        if by_step { longest } else { String::new() },
        all("%beyond", beyond, &each),
        all("%a_state", 1, &of),
        format!("  %is_long = \"stablehlo.compare\"({whose}, %beyond) <{{comparison_direction = #stablehlo<comparison_direction GT>}}> : ({each}, {each}) -> {is}\n"),
        pick("%left", &to, &from),
        pick("%always", "%a_state", &has),
    ];
    let begins = text.find("  %v0 = ").expect("its first line");
    let (head, lines) = text.split_at(begins);
    let new = with_name(&with_name(lines, &from, "%left"), &has, "%always");
    let differ = lines.lines().zip(new.lines()).filter(|(a, b)| a != b);
    let changed = differ.count();
    (format!("{head}{}{new}", made.concat()), changed)
}

/// `text` in which a row of a recurrent step takes no other row for one of its request's: of the
/// two numbers of a pair it asks whether they are the same, in the place of their requests.
fn starts_again(text: &str) -> (String, usize) {
    let square = |line: &str, way: &str| {
        let rows = line
            .rsplit_once("-> tensor<")
            .and_then(|x| x.1.split_once('x'));
        rows.is_some_and(|(n, _)| {
            line.contains(&format!("comparison_direction {way}>"))
                && line.ends_with(&format!(
                    ": (tensor<{n}x{n}xi32>, tensor<{n}x{n}xi32>) -> tensor<{n}x{n}xi1>"
                ))
        })
    };
    let two = |line: &str| {
        let inside = line.split_once("\"(").expect("operands").1;
        inside.split_once(')').expect("their end").0.to_string()
    };
    let (mut pair, mut changed, mut out) = (None, 0, String::new());
    for line in text.lines() {
        if square(line, "LT") {
            pair = Some(two(line));
        }
        match &pair {
            Some(numbers) if square(line, "EQ") => {
                out.push_str(&line.replacen(&two(line), numbers, 1));
                changed += 1;
            }
            _ => out.push_str(line),
        }
        out.push('\n');
    }
    (out, changed)
}

/// Lines that make `%{made}`: `own` on every chip but chip 0, and there what chip 4 has of it. Its
/// type is `of`, of whole numbers.
fn of_chip_4(made: &str, own: &str, of: &str) -> String {
    let (shape, element) = of["tensor<".len()..of.len() - 1]
        .rsplit_once('x')
        .expect("an array");
    let is = format!("tensor<{shape}xi1>");
    let numbers = format!("tensor<{shape}xui32>");
    let on = |name: &str, chip: u32| {
        [
            format!("  %{made}{name}c = \"stablehlo.constant\"() <{{value = dense<{chip}> : {numbers}}}> : () -> {numbers}\n"),
            format!("  %{made}{name} = \"stablehlo.compare\"(%{made}w, %{made}{name}c) <{{comparison_direction = #stablehlo<comparison_direction EQ>}}> : ({numbers}, {numbers}) -> {is}\n"),
        ]
        .concat()
    };
    let one = format!("tensor<{element}>");
    [
        format!("  %{made}r = \"stablehlo.replica_id\"() : () -> tensor<ui32>\n"),
        format!("  %{made}w = \"stablehlo.broadcast_in_dim\"(%{made}r) <{{broadcast_dimensions = array<i64>}}> : (tensor<ui32>) -> {numbers}\n"),
        on("four", 4),
        on("zero", 0),
        format!("  %{made}n = \"stablehlo.constant\"() <{{value = dense<0> : {of}}}> : () -> {of}\n"),
        format!("  %{made}o = \"stablehlo.select\"(%{made}four, {own}, %{made}n) : ({is}, {of}, {of}) -> {of}\n"),
        format!("  %{made}a = \"stablehlo.all_reduce\"(%{made}o) <{{replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>}}> ({{\n  ^bb0(%a: {one}, %b: {one}):\n    %c = \"stablehlo.add\"(%a, %b) : ({one}, {one}) -> {one}\n    \"stablehlo.return\"(%c) : ({one}) -> ()\n  }}) : ({of}) -> {of}\n"),
        format!("  %{made} = \"stablehlo.select\"(%{made}zero, %{made}a, {own}) : ({is}, {of}, {of}) -> {of}\n"),
    ]
    .concat()
}

/// The text of `p` with that fault, and how many of its lines have it.
///
/// A store writes into an array as it came in, or into one shaped flat, and then shapes it back.
/// What reads it and what leaves the program take the last of these.
#[must_use]
pub fn planted(p: &Emitted, how: Otherwise) -> (String, usize) {
    match how {
        Otherwise::Exchanged(table) | Otherwise::Twice(table) => {
            return match p.tables.iter().find(|t| t.0 == table) {
                Some((_, at)) => instead(&p.text, *at, how == Otherwise::Twice(table)),
                None => (p.text.clone(), 0),
            };
        }
        Otherwise::StartsAgain => return starts_again(&p.text),
        Otherwise::SetAsideLate(beyond) => {
            let at = |name| p.tables.iter().find(|t| t.0 == name).map(|t| t.1);
            return match (at("to"), at("from"), at("has"), at("lens")) {
                (Some(to), Some(from), Some(has), Some(lens)) => {
                    set_aside_late(&p.text, [to, from, has, lens], beyond)
                }
                _ => (p.text.clone(), 0),
            };
        }
        Otherwise::LeftAsItWas { beyond, by_step } => {
            let at = |name| p.tables.iter().find(|t| t.0 == name).map(|t| t.1);
            return match (at("to"), at("from"), at("has"), at("lens")) {
                (Some(to), Some(from), Some(has), Some(lens)) => {
                    left_as_it_was(&p.text, [to, from, has, lens], beyond, by_step)
                }
                _ => (p.text.clone(), 0),
            };
        }
        _ => {}
    }
    let kind = match how {
        Otherwise::KeepsNothing(kind) => kind,
        _ => Lasting::Pool,
    };
    let all = lasting(p, kind);
    let mut came_in: BTreeMap<String, String> =
        all.iter().map(|a| (a.clone(), a.clone())).collect();
    // Written into, and what a reader takes: each with the argument that it was.
    let mut written: BTreeMap<String, String> = BTreeMap::new();
    let mut back: BTreeMap<String, String> = BTreeMap::new();
    let mut others: BTreeMap<String, String> = BTreeMap::new();
    let (mut out, mut changed, mut open) = (String::new(), 0, None::<String>);
    for line in p.text.split_inclusive('\n') {
        // The lines behind a store that is several lines long are its own.
        if let Some(name) = &open {
            out.push_str(line);
            if line.starts_with("  })") {
                let made: &String = name;
                if how == Otherwise::ReadsAnotherRank && back.contains_key(made) {
                    let new = format!("rank{}", others.len());
                    out.push_str(&of_chip_4(&new, made, &type_of(&p.text, &back[made])));
                    others.insert(made.clone(), format!("%{new}"));
                }
                open = None;
            }
            continue;
        }
        if let Some((made, first)) = made_from(line) {
            let is = |op: &str| line.contains(&format!("\"stablehlo.{op}\"("));
            let (old, new) = (came_in.get(first).cloned(), written.get(first).cloned());
            if let (true, Some(array)) = (is("scatter"), old.clone().or(new.clone())) {
                if all.iter().any(|a| a == first) {
                    back.insert(made.to_string(), array.clone());
                }
                written.insert(made.to_string(), array);
                out.push_str(line);
                open = (!line.trim_end().ends_with('>')).then(|| made.to_string());
                continue;
            }
            if let (true, Some(array)) = (is("reshape"), new) {
                out.push_str(line);
                if how == Otherwise::ReadsAnotherRank {
                    let new = format!("rank{}", others.len());
                    out.push_str(&of_chip_4(&new, made, &type_of(&p.text, &array)));
                    others.insert(made.to_string(), format!("%{new}"));
                }
                back.insert(made.to_string(), array);
                continue;
            }
            if let (true, Some(array)) = (is("reshape"), old) {
                came_in.insert(made.to_string(), array);
            }
        }
        let leaves = line.contains("func.return") || line.trim_start().starts_with("return ");
        let mut now = line.to_string();
        for (name, array) in &back {
            now = match how {
                Otherwise::ReadsBefore if !leaves => with_name(&now, name, array),
                Otherwise::ReadsAnotherRank if !leaves => with_name(&now, name, &others[name]),
                Otherwise::KeepsNothing(_) if leaves && Some(array) == all.first() => {
                    with_name(&now, name, array)
                }
                _ => now,
            };
        }
        changed += usize::from(now != line);
        out.push_str(&now);
    }
    (out, changed)
}

/// Whether `p` is a whole step: only there does something read a pool that the program has stored.
#[must_use]
pub fn is_whole(p: &Emitted) -> bool {
    planted(p, Otherwise::ReadsBefore).1 > 0
}
