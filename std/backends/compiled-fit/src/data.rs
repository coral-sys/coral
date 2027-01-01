//! **What a program's data says, in the words of the proofs** (`data_of`): one port for each value
//! that it takes or gives, with the slot that points to it, its kind, its bytes and the chips that
//! have it.
//!
//! A value that is cut over the chips inside a program has no such words, nor has a result that
//! lies on several chips. A program with one can run, and nothing is claimed of it (`has_ports`).
#[cfg(verus_keep_ghost)]
use crate::copies::whole_number;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::{ProgramArrayWire, ProgramResultWire};
use vstd::prelude::*;

verus! {

/// What the whole array is.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn kind_of(a: ProgramArrayWire) -> ArrayKind {
    ArrayKind {
        element: format_of(a.element).0,
        width: format_of(a.element).1,
        dims: a.shape@.map_values(|n: u64| n as nat),
    }
}

/// The chips that have all of a value, of `mesh` chips. A value that is cut is on none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn chips_of(place: ProgramPlaceWire, mesh: int) -> ISet<int> {
    match place {
        ProgramPlaceWire::OnChip(chip) => iset![chip as int],
        ProgramPlaceWire::Whole => ISet::new(|c: int| 0 <= c < mesh),
        ProgramPlaceWire::Cut { .. } => ISet::empty(),
    }
}

/// The port of array `a` under slot `nth`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn port_of(nth: int, a: ProgramArrayWire, mesh: int) -> ProgramPort {
    ProgramPort {
        slot: nth,
        kind: kind_of(a),
        len: size_of(kind_of(a)),
        chips: chips_of(a.place, mesh),
    }
}

/// The slot that points to result `r`: one that comes back in place lies where its argument lay.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn slot_of_result(wire: ProgramWire, r: int) -> int {
    match wire.gives@[r].into {
        ProgramResultWire::InPlace(argument) => wire.takes@[argument as int].slot as int,
        ProgramResultWire::Fresh(slot) => slot as int,
    }
}

/// The argument in whose place result `r` comes back.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn argument_of(wire: ProgramWire, r: int) -> Option<int> {
    match wire.gives@[r].into {
        ProgramResultWire::InPlace(argument) => Some(argument as int),
        ProgramResultWire::Fresh(_) => None,
    }
}

/// The arguments of a program, each a port under its pointer.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn taken_ports(wire: ProgramWire) -> Seq<ProgramPort> {
    let port = |i: int| port_of(wire.takes@[i].slot as int, wire.takes@[i].array, wire.mesh as int);
    Seq::new(wire.takes@.len(), port)
}

/// The results of a program, each a port under its pointer.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn given_ports(wire: ProgramWire) -> Seq<ProgramPort> {
    let port = |r: int| port_of(slot_of_result(wire, r), wire.gives@[r].array, wire.mesh as int);
    Seq::new(wire.gives@.len(), port)
}

/// **The program of `wire`, compiled to the file with the digest `file`.**
// verus-lint: allow(bytes, no-new-open-spec): a file is named by the bytes of its digest
pub open spec fn data_of(wire: ProgramWire, file: Seq<u8>) -> ProgramData {
    let in_place = Seq::new(wire.gives@.len(), |r: int| argument_of(wire, r));
    ProgramData {
        text: wire.text_sha256@,
        file,
        chips: wire.mesh as int,
        takes: taken_ports(wire),
        gives: given_ports(wire),
        in_place,
    }
}

/// **The results in place are what the start asks**: each names an argument that is taken for good
/// and is the same kind of array on the same chips, its elements are whole numbers, and no two come
/// back in one. A chip changes bits of floats that nobody wrote (assumption `xla-untouched-bytes`).
#[verifier::opaque]
pub open spec fn in_place_right(wire: ProgramWire) -> bool {
    &&& forall|r: int|
        #![trigger wire.gives@[r]]
        0 <= r < wire.gives@.len() ==> (argument_of(wire, r) matches Some(i) ==> i
            < wire.takes@.len() && wire.takes@[i].donated && kind_of(wire.takes@[i].array)
            == kind_of(wire.gives@[r].array) && wire.takes@[i].array.place
            == wire.gives@[r].array.place && whole_number(wire.gives@[r].array.element))
    &&& forall|r: int, r2: int|
        #![trigger wire.gives@[r], wire.gives@[r2]]
        0 <= r < r2 < wire.gives@.len() && argument_of(wire, r) is Some ==> argument_of(wire, r)
            != argument_of(wire, r2)
}

/// A value that lies whole on each chip that has it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_whole(place: ProgramPlaceWire) -> bool {
    !(place is Cut)
}

/// A value that lies on one chip of `mesh`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn on_one_chip(place: ProgramPlaceWire, mesh: int) -> bool {
    place is OnChip || (place is Whole && mesh <= 1)
}

/// **The program has a port for each of its values**, each result lies on one chip, and there is a
/// chip.
#[verifier::opaque]
pub open spec fn ported(wire: ProgramWire) -> bool {
    &&& 0 < wire.mesh
    &&& forall|i: int|
        0 <= i < wire.takes@.len() ==> is_whole((#[trigger] wire.takes@[i]).array.place)
    &&& forall|r: int|
        0 <= r < wire.gives@.len() ==> on_one_chip(
            (#[trigger] wire.gives@[r]).array.place,
            wire.mesh as int,
        )
}

/// Such a program has what the claim asks of each program of a table.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
pub proof fn lemma_ported(wire: ProgramWire, file: Seq<u8>)
    requires
        ported(wire),
    ensures
        one_chip_each(data_of(wire, file)) && 0 < data_of(wire, file).chips,
{
    reveal(ported);
    reveal(one_chip_each);
    let p = data_of(wire, file);
    assert forall|r: int, c: int, c2: int|
        0 <= r < p.gives.len() && #[trigger] p.gives[r].chips.contains(c)
            && #[trigger] p.gives[r].chips.contains(c2) implies c == c2 by {
        assert(on_one_chip(wire.gives@[r].array.place, wire.mesh as int));
    }
}

/// Whether each value of the program has a port, and each result lies on one chip. With a no the
/// program may run, and the claim does not speak of it.
pub fn has_ports(wire: &ProgramWire) -> (r: bool)
    ensures
        r == ported(*wire),
{
    proof {
        reveal(ported);
    }
    if wire.mesh == 0 {
        return false;
    }
    let mut i: usize = 0;
    while i < wire.takes.len()
        invariant
            i <= wire.takes@.len(),
            forall|k: int| 0 <= k < i ==> is_whole((#[trigger] wire.takes@[k]).array.place),
        decreases wire.takes@.len() - i,
    {
        if let ProgramPlaceWire::Cut { .. } = wire.takes[i].array.place {
            assert(!is_whole(wire.takes@[i as int].array.place));
            proof {
                reveal(ported);
            }
            return false;
        }
        i += 1;
    }
    let mut r: usize = 0;
    while r < wire.gives.len()
        invariant
            r <= wire.gives@.len(),
            forall|k: int|
                0 <= k < r ==> on_one_chip(
                    (#[trigger] wire.gives@[k]).array.place,
                    wire.mesh as int,
                ),
        decreases wire.gives@.len() - r,
    {
        let one = match wire.gives[r].array.place {
            ProgramPlaceWire::OnChip(_) => true,
            ProgramPlaceWire::Whole => wire.mesh <= 1,
            ProgramPlaceWire::Cut { .. } => false,
        };
        if !one {
            assert(!on_one_chip(wire.gives@[r as int].array.place, wire.mesh as int));
            proof {
                reveal(ported);
            }
            return false;
        }
        r += 1;
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::program::{
        ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramResultWire, ProgramTakesWire,
    };

    fn program(mesh: u32, takes: ProgramPlaceWire, gives: ProgramPlaceWire) -> ProgramWire {
        let array = |place| ProgramArrayWire {
            element: ElementWire::Bf16,
            shape: vec![8],
            place,
        };
        ProgramWire {
            text_sha256: [7; 32],
            mesh,
            takes: vec![ProgramTakesWire {
                slot: 0,
                array: array(takes),
                donated: false,
            }],
            gives: vec![ProgramGivesWire {
                into: ProgramResultWire::Fresh(1),
                array: array(gives),
            }],
        }
    }

    #[test]
    fn a_cut_value_or_a_result_on_several_chips_has_no_port() {
        use ProgramPlaceWire::{Cut, OnChip, Whole};
        let cut = Cut { axis: 0, parts: 4 };
        assert!(has_ports(&program(4, Whole, OnChip(3))));
        assert!(has_ports(&program(1, Whole, Whole)));
        assert!(!has_ports(&program(0, Whole, OnChip(0))));
        assert!(!has_ports(&program(4, cut, OnChip(3))));
        assert!(!has_ports(&program(4, Whole, cut)));
        assert!(!has_ports(&program(4, Whole, Whole)));
    }
}
