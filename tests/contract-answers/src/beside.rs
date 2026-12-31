//! **What a contract says beside its declaration** ([`said`]), which a catalog's entry is made of
//! (`coral_plan_schema::contract_entry::EntryVariant`): how each operation is done, stored or
//! gathered; which output copies which operation's value; the table that names the items; the keys
//! of ports; the formats; and which text it is. The calls are `beside/asks.rs`, which
//! `contract-scaffold sync` writes.
use coral_plan_schema::binary::{Binary, BinaryFormat, FORMATS};
use coral_plan_schema::contract_entry::EntryKey;
use coral_plan_schema::data::AffineWire;
use std::collections::BTreeSet;

/// Gives the text of all that at a row and its sizes, when it is called: a contract that is only
/// looked at says no text. None: the row or the sizes are refused at the look.
type Asks = fn(u64, &[i64]) -> Option<Told>;

/// A text that is made when somebody reads it.
type Told = Box<dyn FnOnce() -> String>;

/// All that a contract says to a plan that proposes it, as text, where the plan's numbers count
/// from the first argument on; or the reason of its refusal. None: the row or the sizes are none.
type Proposes = fn(u64, u64, &[i64]) -> Option<Result<String, String>>;

/// A contract's name, the function that asks a row of it, the one that asks it as a plan does, and
/// the one that gives what its text says for all rows.
type Beside = (&'static str, Asks, Proposes, fn() -> String);

/// The key of a port as a catalog's entry has it.
fn key((port, group, index): (usize, Option<AffineWire>, AffineWire)) -> EntryKey {
    EntryKey { port, group, index }
}

/// Asks each of them of a variant. One that the contract refuses to say stands there with its
/// reason.
macro_rules! said {
    ($variant:expr) => {{
        let v = $variant.ok()?;
        Some(Box::new(move || format!(
            "BesideWire {{ ops: {:?}, copies: {:?}, keyed: {:?}, keys: {:?}, formats: {:?}, once: {:?}, origin: {:?} }}",
            v.ops(),
            v.copies(),
            v.keyed(),
            v.keys().map(|all| all.into_iter().map($crate::beside::key).collect::<Vec<_>>()),
            v.formats().map(|all| $crate::beside::brought(&all)),
            v.once(),
            v.origin()
        )))
    }};
}

/// All of a variant, its facts in the order of a start; or why it, or its contract, is refused.
macro_rules! proposed {
    ($variant:expr) => {{
        Some(match $variant {
            Err(why) => Err(format!("{why:?}")),
            Ok(v) => match v.contract() {
                Err(why) => Err(format!("{why:?}")),
                Ok(contract) => Ok(format!(
                    "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                    ::coral_plan_schema::normal::normal(contract),
                    v.entries(),
                    v.ops(),
                    v.buffers(),
                    v.bytes(),
                    v.places(),
                    v.masked(),
                    v.once(),
                    v.copies(),
                    v.keyed(),
                    v.keys()
                        .map(|all| all.into_iter().map($crate::beside::key).collect::<Vec<_>>()),
                    v.origin()
                )),
            },
        })
    }};
}

/// The formats of `all` that are not of the one list of formats, each once. Who reads a contract's
/// formats looks a number up in that list first and among these after it (`plan_numbers::codecs`),
/// so one of the list that stands here too, or twice, says nothing. The formats of the views
/// themselves are held by the declaration, `codecs`.
fn brought(all: &[BinaryFormat]) -> Vec<String> {
    let own = all.iter().filter(|f| !FORMATS.contains(f));
    let own: BTreeSet<String> = own.map(|f| format!("{f:?}")).collect();
    own.into_iter().collect()
}

/// What the text at a path says for all of its rows: its name, the builds that each row names, and
/// those that each row launches.
macro_rules! text {
    ($($path:ident)::+) => {{
        use $($path)::+::{LAUNCHES, TEXT};
        // A start asks each named build by itself, so their order and a second naming say nothing.
        // The launched ones have a place: a catalog takes the build of a variant's launch by its
        // number.
        let named: ::std::collections::BTreeSet<_> = TEXT
            .builds
            .iter()
            .map(|b| (b.said, b.each, $crate::beside::entries(b.all)))
            .collect();
        let launched: Vec<_> = LAUNCHES.iter().map(|row| $crate::beside::entries(row)).collect();
        format!(
            "TextWire {{ name: {:?}, named: {named:?}, launched: {launched:?} }}",
            TEXT.name
        )
    }};
}

/// The names of builds.
fn entries(all: &[&Binary]) -> Vec<&'static str> {
    all.iter().map(|b| b.entry).collect()
}

/// The size `at` of `args`, as a launch takes it.
fn size(args: &[i64], at: usize) -> Option<usize> {
    usize::try_from(*args.get(at)?).ok()
}

// Behind the macros above, which it uses.
mod asks;
use asks::BESIDE;

/// What the contract `name` says beside its declaration.
///
/// # Errors
/// The contract is not among those of the generated calls.
pub fn said(name: &str, row: u64, args: &[i64]) -> Result<Option<String>, String> {
    let of = BESIDE.iter().find(|b| b.0 == name);
    let of = of.ok_or_else(|| format!("{name} has no function that asks it"))?;
    Ok((of.1)(row, args).map(|told| told()))
}

/// Whether the contract `name` has `row` at `args` at a look, which says nothing of its text: what
/// a catalog asks. A size that it refuses here is refused in every other question.
pub fn is_offered(name: &str, row: u64, args: &[i64]) -> bool {
    let of = BESIDE.iter().find(|b| b.0 == name);
    of.is_some_and(|of| (of.1)(row, args).is_some())
}

/// What the text of the contract `name` says for all of its rows.
pub fn text(name: &str) -> Option<String> {
    BESIDE.iter().find(|b| b.0 == name).map(|b| (b.3)())
}

/// What the contract `name` says of `row` at `args` to a plan whose numbers count from `from` on,
/// or why it refuses. None: there is no such contract, row or size.
pub fn proposed(name: &str, from: u64, row: u64, args: &[i64]) -> Option<Result<String, String>> {
    let of = BESIDE.iter().find(|b| b.0 == name)?;
    (of.2)(from, row, args)
}

/// Why the contract `name` refuses `row` at `args`. None: it does not, or has no reason to give, as
/// for a size that no launch takes.
pub fn why(name: &str, row: u64, args: &[i64]) -> Option<String> {
    proposed(name, 0, row, args)?.err()
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::binary::BinaryTensorElem;

    /// One of the list says nothing, however often; one that only looks like it, and one of another
    /// crate, stay.
    #[test]
    fn a_format_of_another_crate_is_held_and_one_of_the_list_is_not() {
        let own = BinaryFormat::new(
            "own",
            8,
            Some(BinaryTensorElem::U8),
            Some("other/own"),
            None,
        );
        assert_eq!(brought(&FORMATS), Vec::<String>::new());
        assert_eq!(
            brought(&[FORMATS[1], own, FORMATS[1], own]),
            [format!("{own:?}")]
        );
    }
}
