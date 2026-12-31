//! **What each processor notes for itself** ([`Maps`]). FlashInfer's rule for a prompt writes
//! tensor maps at the place of the processor that a block runs on, and that block alone loads and
//! stores by them. The buffers are scratch that the launch may write, and no result goes by them,
//! so no other question of the memory check looks there: a wrong note shows only if a wrong result
//! comes of it.
//!
//! The question: after the unit each map is the run's fill as before, or it is stored, with the
//! address that the launch is given for its kind, the end of one of its runs less 1 as the length,
//! the bytes after as they were, and all else the same in every stored map of the kind after every
//! fill. And maps of each kind are stored where a run ends inside a block, and none where no run
//! does.
//!
//! Not seen: which processor has a map, and whose of the runs' ends stands in it.
use super::memory::{after_each_fill, Unit, R};
use super::ranges::Span;
use crate::home::{Maps, MAP};

/// The question's name: what a log's lines about it begin with. A line that a check caught
/// something closes the open question of the same name.
pub const NOTES: &str = "the notes by processor";
/// Said where the step stores no map, so that another step of the contract has to answer.
pub const NONE_DUE: &str =
    "the notes by processor: no run of this step ends inside a block, and none was stored";
/// Said where the rule tells each fault planted in made-up maps. It has another name: it closes
/// nothing, since no launch's map was looked at.
pub const PLANTED: &str = "a planted note: maps with a wrong word, address or length are told, one that reaches behind the last run's end among them";

/// Said where a launch stored maps, `stored` in all runs, and each is right.
#[must_use]
pub fn right(stored: usize) -> String {
    format!("{NOTES}: {stored} stored maps are the launch's own, each with the end of a run")
}

/// One buffer of such maps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Notes {
    pub name: String,
    pub at: Span,
    /// Of each kind of map the addresses that the unit's launches are given.
    pub own: Vec<Vec<u64>>,
    /// The row at which the first of the step's runs begins.
    pub from: u32,
    /// The ends of the step's runs, of those that have rows.
    pub ends: Vec<u32>,
}

/// What was found: every fault by its place, and how many maps were stored in all runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    pub faults: Vec<String>,
    pub stored: usize,
}

impl Notes {
    /// Whether a run ends inside a block, so that maps are stored.
    #[must_use]
    pub fn is_due(&self) -> bool {
        Maps {
            start: &[],
            from: self.from,
            ends: &self.ends,
            own: &self.own,
            stays: &[],
        }
        .is_due()
    }

    /// **The rule on made-up maps in this buffer**, among them one with a length that reaches after
    /// the last run's end ([`Maps::too_far`]): every planted fault has to be found.
    ///
    /// # Errors
    /// One was not.
    pub fn planted(&self) -> R<()> {
        let bytes = usize::try_from(self.at.bytes).map_err(|e| format!("{}: {e}", self.name))?;
        let (start, stays) = (vec![0x7b; bytes], vec![true; bytes / MAP]);
        let maps = Maps {
            start: &start,
            from: self.from,
            ends: &self.ends,
            own: &self.own,
            stays: &stays,
        };
        let too_far = maps
            .too_far()
            .filter(|e| !self.ends.contains(e))
            .ok_or("no end behind the last run's")?;
        maps.planted(&[too_far])
    }
}

/// **Asks the notes `all` of the unit `u`**, after each of the check's fills.
///
/// # Errors
/// What the engine gives.
pub fn ask<U: Unit>(u: &mut U, all: &[Notes]) -> R<Found> {
    let mut found = Found::default();
    let mut first: Vec<Vec<Option<Vec<u8>>>> =
        all.iter().map(|x| vec![None; x.own.len()]).collect();
    let at: Vec<Span> = all.iter().map(|x| x.at).collect();
    after_each_fill(u, &at, &mut |fill, stands| {
        for ((x, first), is) in all.iter().zip(&mut first).zip(stands) {
            let mut fault = |what: String| {
                found.faults.push(format!(
                    "{NOTES}: {}, filled with {fill:#04x}: {what}",
                    x.name
                ))
            };
            let (start, stays) = (vec![fill; is.len()], vec![true; is.len() / MAP]);
            let maps = Maps {
                start: &start,
                from: x.from,
                ends: &x.ends,
                own: &x.own,
                stays: &stays,
            };
            if let Some(b) = maps.unlike([is, is]) {
                let map: Vec<u8> = is.iter().skip(b / MAP * MAP).take(MAP).copied().collect();
                fault(format!(
                    "byte {} of map {} is neither as it was nor the launch's: {map:02x?}",
                    b % MAP,
                    b / MAP
                ));
                continue;
            }
            for (kind, (first, now)) in first.iter_mut().zip(maps.of_kinds(is)).enumerate() {
                match now {
                    None if x.is_due() => fault(format!(
                        "no map of kind {kind}, and a run ends inside a block"
                    )),
                    None => {}
                    Some(_) if !x.is_due() => fault(format!(
                        "a map of kind {kind}, and no run ends inside a block"
                    )),
                    Some(now) if *first.get_or_insert_with(|| now.clone()) != now => {
                        fault(format!(
                            "a map of kind {kind} is another one than behind the first fill"
                        ));
                    }
                    Some(_) => {}
                }
            }
            found.stored += maps.stored(is);
        }
        Ok(())
    })?;
    Ok(found)
}
