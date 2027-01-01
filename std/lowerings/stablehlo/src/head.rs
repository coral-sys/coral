//! **The head of a text: what its program takes and gives, said by the text itself.** Two programs
//! may compute the same on each chip and have other arrays, one result whole and the other cut;
//! their texts differ by their heads alone, and so do their digests. Whoever has the text has the
//! program's [`ProgramWire`], read here; nobody writes it beside the text.
//!
//! The head is comment lines in front of the module, so no compiler sees it:
//!
//! ```text
//! // coral program 1
//! // mesh 8
//! // takes slot 0 ui16 [32, 2048] whole
//! // takes slot 1 bf16 [256, 2048] cut 0 into 8
//! // takes slot 2 ui16 [2048, 128, 2, 8, 128] cut 3 into 8 donated
//! // gives slot 3 ui16 [32, 256] cut 1 into 8
//! // gives in place of 2 ui16 [2048, 128, 2, 8, 128] cut 3 into 8
//! // end of head
//! ```
//!
//! The arguments stand in the program's order, then the results. `in place of 2` is the third
//! argument. An array that lies on one chip has `on 5`. A head has one form: what is read is
//! written again and compared.
use crate::ir::{Element, Module};
use crate::layout::{border, MeshShape};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::lemma_right_chips;
use crate::text::{element, opening};
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
    ProgramWire,
};
use coral_plan_program_head::with_head;
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{head, made_of, said_by, text_says};
use vstd::prelude::*;

const FIRST: &str = "// coral program 1\n";
const LAST: &str = "// end of head\n";

const ELEMENTS: [Element; 11] = [
    Element::Bool,
    Element::I8,
    Element::I32,
    Element::I64,
    Element::U8,
    Element::U16,
    Element::U32,
    Element::F8E4M3Fn,
    Element::Bf16,
    Element::F16,
    Element::F32,
];

/// Why a text does not say what its program takes and gives.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum HeadFault {
    /// It does not begin with a head, or the head does not end.
    None,
    /// This line of the head, from 1, is none that a head has, or not in its place or form.
    Line(usize),
    /// No program can take and give the arrays of the head: what the builder says of them.
    Arrays(String),
    /// The arrays of the head are not those of `@main` on one chip: their number, types or order,
    /// which of them are given for good, or the number of chips.
    Main,
}

verus! {

impl Module {
    /// `own` is this module's data: its chips, what it takes and what it gives.
    // verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
    pub open spec fn has_data(self, own: ProgramWire) -> bool {
        own.mesh == self.chips && own.takes@ == self.takes@ && own.gives@ == self.gives@
    }

    // verus-lint: allow(bytes): a text is bytes, as its digest takes them
    /// **The first lines of `text` say this module's data.**
    #[verifier::opaque]
    pub open spec fn says(self, text: Seq<u8>) -> bool {
        exists|own: ProgramWire| #[trigger] self.has_data(own) && text_says(text, own)
    }

    /// The data made of the module's own chips and lists. No digest is among what a head says.
    // verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
    pub open spec fn own_data(self) -> ProgramWire {
        ProgramWire {
            text_sha256: arbitrary(),
            mesh: self.chips as u32,
            takes: self.takes,
            gives: self.gives,
        }
    }

    // verus-lint: allow(bytes): a text is bytes, as its digest takes them
    /// The head of this module's own data, with `rest` behind it.
    pub(crate) fn behind_head(&self, rest: &[u8]) -> (r: Vec<u8>)
        requires
            self.chips <= u32::MAX,
        ensures
            r@ == head(said_by(self.own_data()), rest@),
    {
        let mesh = self.chips as u32;
        let text = with_head(mesh, self.takes.as_slice(), self.gives.as_slice(), rest);
        proof {
            assert(made_of(self.own_data(), mesh, self.takes@, self.gives@));
            assert(text_says(text@, self.own_data()));
        }
        text
    }

    // verus-lint: allow(bytes): a text is bytes, as its digest takes them
    /// **The text that says this module's own data first, and goes on with `rest`.** A module that
    /// [`crate::builder::ModuleBuilder::finish`] returned is right. The condition stands in the
    /// promise, since plain code calls this.
    pub(crate) fn headed(&self, rest: &[u8]) -> (r: Vec<u8>)
        ensures
            self.right() ==> {
                &&& self.has_data(self.own_data()) && text_says(r@, self.own_data())
                &&& self.says(r@)
            },
    {
        let most = u32::MAX;
        // More chips than that has no right module.
        let mesh = if self.chips <= most as u64 {
            self.chips as u32
        } else {
            most
        };
        let text = with_head(mesh, self.takes.as_slice(), self.gives.as_slice(), rest);
        proof {
            if self.right() {
                reveal(Module::says);
                lemma_right_chips(*self);
                assert(made_of(self.own_data(), mesh, self.takes@, self.gives@));
                assert(self.has_data(self.own_data()));
            }
        }
        text
    }
}

} // verus!
fn read_array(said: &str) -> Option<ProgramArrayWire> {
    let (word, said) = said.split_once(" [")?;
    let (lengths, place) = said.split_once("] ")?;
    let lengths = lengths.split(", ").filter(|n| !n.is_empty());
    let place = if let Some(chip) = place.strip_prefix("on ") {
        ProgramPlaceWire::OnChip(chip.parse().ok()?)
    } else if let Some(cut) = place.strip_prefix("cut ") {
        let (axis, parts) = cut.split_once(" into ")?;
        ProgramPlaceWire::Cut {
            axis: axis.parse().ok()?,
            parts: parts.parse().ok()?,
        }
    } else {
        ProgramPlaceWire::Whole
    };
    Some(ProgramArrayWire {
        element: ELEMENTS.into_iter().find(|e| element(*e) == word)?,
        shape: lengths.map(|n| n.parse().ok()).collect::<Option<_>>()?,
        place,
    })
}

fn read_takes(said: &str) -> Option<ProgramTakesWire> {
    let (slot, said) = said.strip_prefix("slot ")?.split_once(' ')?;
    let kept = said.strip_suffix(" donated");
    Some(ProgramTakesWire {
        slot: slot.parse().ok()?,
        array: read_array(kept.unwrap_or(said))?,
        donated: kept.is_some(),
    })
}

fn read_gives(said: &str) -> Option<ProgramGivesWire> {
    let (into, said) = if let Some(said) = said.strip_prefix("in place of ") {
        let (argument, said) = said.split_once(' ')?;
        (ProgramResultWire::InPlace(argument.parse().ok()?), said)
    } else {
        let (slot, said) = said.strip_prefix("slot ")?.split_once(' ')?;
        (ProgramResultWire::Fresh(slot.parse().ok()?), said)
    };
    Some(ProgramGivesWire {
        into,
        array: read_array(said)?,
    })
}

/// A text as its head and the module behind it, which is what the compiler reads; `None` where it
/// has no head.
#[must_use]
pub fn split_head(text: &str) -> Option<(&str, &str)> {
    let end = text.strip_prefix(FIRST)?.find(LAST)?;
    Some(text.split_at(FIRST.len() + end + LAST.len()))
}

/// What the program of `text` takes and gives, by its head. `text_sha256` is the digest of the
/// whole text, the head too.
///
/// # Errors
/// A text without a head, one whose head is not as [`crate::Module::text`] writes it, and one whose
/// head does not agree with its `@main`.
pub fn program_of(text: &str, text_sha256: [u8; 32]) -> Result<ProgramWire, HeadFault> {
    let (head, module) = split_head(text).ok_or(HeadFault::None)?;
    let (mut mesh, mut takes, mut gives) = (None, vec![], vec![]);
    let lines = head.lines().count();
    for (at, line) in (1..).zip(head.lines()).take(lines - 1).skip(1) {
        let fault = HeadFault::Line(at);
        if at == 2 {
            let said = line.strip_prefix("// mesh ").and_then(|n| n.parse().ok());
            mesh = Some(said.ok_or(fault)?);
        } else if let Some(said) = line.strip_prefix("// takes ").filter(|_| gives.is_empty()) {
            takes.push(read_takes(said).ok_or(fault)?);
        } else {
            let said = line.strip_prefix("// gives ").and_then(read_gives);
            gives.push(said.ok_or(fault)?);
        }
    }
    let mesh: u32 = mesh.ok_or(HeadFault::Line(2))?;
    let again = with_head(mesh, &takes, &gives, &[]);
    if again != head.as_bytes() {
        let same = again.iter().zip(head.as_bytes());
        let same = same.take_while(|(a, b)| a == b);
        let lines = same.filter(|(a, _)| **a == b'\n').count();
        return Err(HeadFault::Line(lines + 1));
    }
    let chips = u64::from(mesh);
    let one_chip = border(MeshShape { chips }, &takes, &gives);
    let one_chip = one_chip.map_err(|why| HeadFault::Arrays(format!("{why:?}")))?;
    if !module.starts_with(&opening(
        chips,
        &one_chip.inputs,
        &one_chip.outputs,
        &one_chip.in_place,
    )) {
        return Err(HeadFault::Main);
    }
    Ok(ProgramWire {
        text_sha256,
        mesh,
        takes,
        gives,
    })
}
