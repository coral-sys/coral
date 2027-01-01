//! **Which tables and numbers a contract's facts speak by, that no value of the program is**
//! (`beside_of`): how long the requests are, how many blocks each had closed before the step, and
//! which number of the launch counts the live pages.
//!
//! It is a hint, and promises nothing: [`super::asked::check_entries_asked`] holds all of it
//! against the facts, and refuses what is wrong by its name.
use super::super::bytes::named::Lies;
use super::super::paged::window::word_by;
use super::asked::AskedBeside;
use super::EntriesSeen;
use crate::builder::same_element;
use crate::compose::formats::bytes;
use crate::ir::Element;
use coral_plan_schema::data::{AffineWire, AssertWire, VarWire, WordKindWire, WordWire};
use vstd::prelude::*;

verus! {

/// The word is one of this table, **by its buffer and by its place there**: all tables of a unit
/// may lie in one buffer, one behind the other, so a word of another one has the same buffer. Its
/// index counts from the table's first word on, whatever else is added to it.
fn is_word_of(w: &WordWire, of: &Lies) -> bool {
    let element = match w.kind {
        WordKindWire::I32 => Element::I32,
        WordKindWire::I64 => Element::I64,
        _ => return false,
    };
    w.buffer.0 == of.buffer.0 && same_element(element, of.element) && w.index.constant.checked_mul(
        bytes(element) as i64,
    ) == Some(of.first)
}

/// The sum is a number less one word of this table: the sum's numbers.
fn less_one_word<'a>(a: &'a AffineWire, of: &Lies) -> Option<&'a [(i64, VarWire)]> {
    if a.words.len() == 1 && a.words[0].0 == -1 && is_word_of(&a.words[0].1, of) {
        Some(a.linear.terms.as_slice())
    } else {
        None
    }
}

/// The one number of the launch among them, if it is there once.
fn one_number(terms: &[(i64, VarWire)]) -> Option<u64> {
    let mut found = None;
    let mut i: usize = 0;
    while i < terms.len()
        decreases terms.len() - i,
    {
        if let (1, VarWire::Param(p)) = &terms[i] {
            if found.is_some() {
                return None;
            }
            found = Some(p.0);
        }
        i += 1;
    }
    found
}

/// **The tables and numbers that stand beside those of the entries**, for blocks of `block`
/// positions, by the facts in the form in which the contracts write them: of each live request, its
/// length less its rows here less `block` times its blocks before; of each word of the lists, that
/// it is below the live pages; and of each word of the closed blocks past the live rows, that it is
/// none.
#[allow(clippy::ptr_arg, reason = "the finder is given the facts as its checks are")]
pub(crate) fn beside_of(facts: &Vec<AssertWire>, t: &EntriesSeen, block: u64) -> Option<
    AskedBeside,
> {
    if block == 0 || block > i32::MAX as u64 {
        return None;
    }
    let less = -(block as i64);
    let (mut of_requests, mut pages, mut rows) = (None, None, None);
    let mut k: usize = 0;
    while k < facts.len()
        decreases facts.len() - k,
    {
        if let AssertWire::AllHold { bounds, conclusion, .. } = &facts[k] {
            if let (Some(lens), Some(before)) = (
                word_by(conclusion, (1, 0), &t.starts),
                word_by(conclusion, (less, 0), &t.starts),
            ) {
                if conclusion.words.len() == 4 {
                    of_requests = Some((lens, before));
                }
            }
            if let Some(terms) = less_one_word(conclusion, &t.table) {
                if let Some(p) = one_number(terms) {
                    pages = Some(p);
                }
            }
            if less_one_word(conclusion, &t.closed).is_some() && bounds.len() == 1
                && bounds[0].constant > 0 {
                rows = Some(bounds[0].constant as u64);
            }
        }
        k += 1;
    }
    let (lens, before) = of_requests?;
    Some(AskedBeside { lens, pages: pages?, before, block, rows: rows? })
}

} // verus!
