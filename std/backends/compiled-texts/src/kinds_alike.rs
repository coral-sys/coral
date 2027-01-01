//! **Every chip takes the same kinds of arrays, in the same order** (`takes_alike`). A compiled
//! file takes one list of kinds, whichever chip runs it, and the belief that a program's data name
//! that list (`all_kinds_true`, assumption `xla-program-kinds`) says so of each chip. A program
//! whose arguments lie on one chip each could name one list on chip 0 and another on chip 1; of
//! such a program the belief is false, and a theorem under it says nothing. So whoever shows that
//! the belief can hold has to look, and [`has_takes_alike`] does.
#[cfg(verus_keep_ghost)]
use crate::witness::files_differ;
use coral_backend_compiled_fit::plans::is_same_element;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{calls::*, kinds::*};
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use crate::whole_plan::table_of;
use vstd::prelude::*;

verus! {

/// What the program takes on chip `c`, by its data.
pub closed spec fn taken_on(wire: ProgramWire, c: int) -> Seq<ArrayKind> {
    kinds_on(taken_ports(wire), c, wire.takes@.len() as int)
}

/// The chips of the program's mesh take the same.
#[verifier::opaque]
pub open spec fn takes_alike(wire: ProgramWire) -> bool {
    forall|c: int| 0 <= c < wire.mesh ==> #[trigger] taken_on(wire, c) == taken_on(wire, 0)
}

/// Whether two arrays are of one kind, wherever they lie.
fn is_same_kind(a: &ProgramArrayWire, b: &ProgramArrayWire) -> (r: bool)
    ensures
        r ==> kind_of(*a) == kind_of(*b),
{
    if !is_same_element(a.element, b.element) || a.shape.len() != b.shape.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.shape.len()
        invariant
            i <= a.shape@.len() && a.shape@.len() == b.shape@.len(),
            forall|j: int| 0 <= j < i ==> a.shape@[j] == b.shape@[j],
        decreases a.shape@.len() - i,
    {
        if a.shape[i] != b.shape[i] {
            return false;
        }
        i += 1;
    }
    assert(a.shape@ =~= b.shape@);
    true
}

/// The arguments that lie on chip `c`, in their order.
fn those_taken(wire: &ProgramWire, c: u32) -> (r: Vec<usize>)
    requires
        c < wire.mesh,
    ensures
        r@.len() == taken_on(*wire, c as int).len(),
        forall|i: int|
            0 <= i < r@.len() ==> r@[i] < wire.takes@.len() && kind_of(
                wire.takes@[#[trigger] r@[i] as int].array,
            ) == taken_on(*wire, c as int)[i],
{
    let ghost ports = taken_ports(*wire);
    let mut r: Vec<usize> = Vec::new();
    let mut n: usize = 0;
    while n < wire.takes.len()
        invariant
            n <= wire.takes@.len() && c < wire.mesh && ports == taken_ports(*wire),
            r@.len() == kinds_on(ports, c as int, n as int).len(),
            forall|i: int|
                0 <= i < r@.len() ==> r@[i] < wire.takes@.len() && kind_of(
                    wire.takes@[#[trigger] r@[i] as int].array,
                ) == kinds_on(ports, c as int, n as int)[i],
        decreases wire.takes@.len() - n,
    {
        let here = match wire.takes[n].array.place {
            ProgramPlaceWire::OnChip(k) => k == c,
            ProgramPlaceWire::Whole => true,
            ProgramPlaceWire::Cut { .. } => false,
        };
        assert(ports[n as int].chips.contains(c as int) == here);
        assert(ports[n as int].kind == kind_of(wire.takes@[n as int].array));
        if here {
            r.push(n);
        }
        n += 1;
    }
    r
}

/// Whether they do.
pub fn has_takes_alike(wire: &ProgramWire) -> (r: bool)
    ensures
        r ==> takes_alike(*wire),
{
    if wire.mesh == 0 {
        proof {
            reveal(takes_alike);
        }
        return true;
    }
    let first = those_taken(wire, 0);
    let mut c: u32 = 1;
    while c < wire.mesh
        invariant
            1 <= c <= wire.mesh,
            first@.len() == taken_on(*wire, 0).len(),
            forall|i: int|
                0 <= i < first@.len() ==> first@[i] < wire.takes@.len() && kind_of(
                    wire.takes@[#[trigger] first@[i] as int].array,
                ) == taken_on(*wire, 0)[i],
            forall|k: int| 0 <= k < c ==> #[trigger] taken_on(*wire, k) == taken_on(*wire, 0),
        decreases wire.mesh - c,
    {
        let own = those_taken(wire, c);
        if own.len() != first.len() {
            return false;
        }
        let mut i: usize = 0;
        while i < own.len()
            invariant
                i <= own@.len() && own@.len() == first@.len(),
                own@.len() == taken_on(*wire, c as int).len(),
                first@.len() == taken_on(*wire, 0).len(),
                forall|j: int|
                    0 <= j < first@.len() ==> first@[j] < wire.takes@.len() && kind_of(
                        wire.takes@[#[trigger] first@[j] as int].array,
                    ) == taken_on(*wire, 0)[j],
                forall|j: int|
                    0 <= j < own@.len() ==> own@[j] < wire.takes@.len() && kind_of(
                        wire.takes@[#[trigger] own@[j] as int].array,
                    ) == taken_on(*wire, c as int)[j],
                forall|j: int|
                    0 <= j < i ==> #[trigger] taken_on(*wire, c as int)[j] == taken_on(*wire, 0)[j],
            decreases own@.len() - i,
        {
            if !is_same_kind(&wire.takes[own[i]].array, &wire.takes[first[i]].array) {
                return false;
            }
            i += 1;
        }
        assert(taken_on(*wire, c as int) =~= taken_on(*wire, 0));
        c += 1;
    }
    proof {
        reveal(takes_alike);
    }
    true
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// What the last of the first `n` programs that has this file takes on a chip, by its data.
spec fn kinds_of_file(files: Seq<(ProgramWire, Seq<u8>)>, file: Seq<u8>, n: int) -> Seq<ArrayKind>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else if files[n - 1].1 == file {
        taken_on(files[n - 1].0, 0)
    } else {
        kinds_of_file(files, file, n - 1)
    }
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// What a file takes on a chip, by the data of its program.
pub closed spec fn kinds_meant(files: Seq<(ProgramWire, Seq<u8>)>) -> spec_fn(Seq<u8>) -> Seq<
    ArrayKind,
> {
    |file: Seq<u8>| kinds_of_file(files, file, files.len() as int)
}

/// No other program has the file of program `k`, so the kinds are its own.
proof fn lemma_kinds_of_file(files: Seq<(ProgramWire, Seq<u8>)>, k: int, n: int)
    requires
        files_differ(files) && 0 <= k < n <= files.len(),
    ensures
        kinds_of_file(files, files[k].1, n) == taken_on(files[k].0, 0),
    decreases n,
{
    if files[n - 1].1 == files[k].1 {
        assert(n - 1 == k) by {
            reveal(files_differ);
        }
    } else {
        lemma_kinds_of_file(files, k, n - 1);
    }
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **So there is one list of kinds for each file, and the data of every program name it.**
pub proof fn lemma_kinds_meant(files: Seq<(ProgramWire, Seq<u8>)>)
    requires
        files_differ(files),
        forall|k: int| 0 <= k < files.len() ==> takes_alike((#[trigger] files[k]).0),
    ensures
        all_kinds_true(table_of(files), kinds_meant(files)),
{
    let (table, file_takes) = (table_of(files), kinds_meant(files));
    assert forall|k: int| 0 <= k < table.len() implies kinds_true(
        #[trigger] table[k],
        file_takes,
    ) by {
        let (p, wire) = (table[k], files[k].0);
        assert(p == data_of(wire, files[k].1));
        lemma_kinds_of_file(files, k, files.len() as int);
        assert forall|c: int| 0 <= c < p.chips implies #[trigger] kinds_on(
            p.takes,
            c,
            p.takes.len() as int,
        ) == file_takes(p.file) by {
            reveal(takes_alike);
            assert(taken_on(wire, c) == taken_on(wire, 0));
        }
        reveal(kinds_true);
    }
    reveal(all_kinds_true);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::has_takes_alike;
    use coral_plan_schema::program::{
        ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire, ProgramWire,
    };

    /// A program for two chips that takes these arrays: its elements, its length, its place.
    fn takes(of: &[(ElementWire, u64, ProgramPlaceWire)]) -> ProgramWire {
        let one = |(slot, (element, n, place)): (u32, &(ElementWire, u64, ProgramPlaceWire))| {
            let (element, shape, place) = (*element, vec![*n], *place);
            let array = ProgramArrayWire {
                element,
                shape,
                place,
            };
            ProgramTakesWire {
                slot,
                array,
                donated: false,
            }
        };
        ProgramWire {
            text_sha256: [0; 32],
            mesh: 2,
            takes: (0..).zip(of).map(one).collect(),
            gives: Vec::new(),
        }
    }

    /// An array of each chip's own and one for both are taken alike; another length, another
    /// format, another order, or an array that one chip alone has, are seen.
    #[test]
    fn a_chip_that_takes_other_kinds_is_seen() {
        use ElementWire::{Bf16, I32, U16};
        use ProgramPlaceWire::{OnChip, Whole};
        let alike = [
            (I32, 4, Whole),
            (Bf16, 8, OnChip(0)),
            (Bf16, 8, OnChip(1)),
            (U16, 6, OnChip(1)),
            (U16, 6, OnChip(0)),
        ];
        assert!(has_takes_alike(&takes(&alike)));
        let (mut longer, mut other, mut turned) = (alike, alike, alike);
        longer[2].1 = 9;
        other[2].0 = U16;
        turned[3].2 = OnChip(0);
        turned[1].2 = OnChip(1);
        turned[2].2 = OnChip(0);
        turned[4].2 = OnChip(1);
        assert!(has_takes_alike(&takes(&turned)), "both have both, in order");
        turned.swap(2, 3);
        assert!(!has_takes_alike(&takes(&turned)), "chip 0 has them turned");
        for not in [longer, other] {
            assert!(!has_takes_alike(&takes(&not)));
        }
        assert!(!has_takes_alike(&takes(&alike[..4])));
    }
}
