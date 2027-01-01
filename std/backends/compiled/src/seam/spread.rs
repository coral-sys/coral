//! **Which chips have a value.** Each chip that has it has all of its bytes.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::{chips_of, is_whole};
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire};
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// Chip `chip` stands in the list.
#[verifier::opaque]
pub(crate) open spec fn listed(chips: Seq<(usize, Arc<Vec<u8>>)>, chip: int) -> bool {
    exists|k: int| 0 <= k < chips.len() && (#[trigger] chips[k]).0 == chip
}

/// **The value `all`, dealt to the chips below `mesh`**: each that has it is in the list once, by
/// the chips, with all of its bytes. A value that is cut over the chips is on none.
#[verifier::opaque]
pub(crate) open spec fn dealt_whole(
    w: ProgramArrayWire,
    mesh: int,
    all: Seq<u8>,
    chips: Seq<(usize, Arc<Vec<u8>>)>,
) -> bool {
    &&& forall|k: int|
        0 <= k < chips.len() ==> (#[trigger] chips[k]).0 < mesh && chips_of(w.place, mesh).contains(
            chips[k].0 as int,
        ) && (*chips[k].1)@ == all
    &&& forall|j: int, k: int|
        0 <= j < k < chips.len() ==> (#[trigger] chips[j]).0 < (#[trigger] chips[k]).0
    &&& forall|chip: int|
        0 <= chip < mesh && #[trigger] chips_of(w.place, mesh).contains(chip) ==> listed(
            chips,
            chip,
        )
}

/// Chip `chip` has the value, all of it, however many chips there are.
spec fn has_it(w: ProgramArrayWire, chip: int) -> bool {
    match w.place {
        ProgramPlaceWire::Whole => true,
        ProgramPlaceWire::OnChip(own) => own == chip,
        ProgramPlaceWire::Cut { .. } => false,
    }
}

/// The value, dealt to the first `upto` chips.
#[verifier::opaque]
spec fn dealt_to(
    w: ProgramArrayWire,
    upto: int,
    all: Seq<u8>,
    chips: Seq<(usize, Arc<Vec<u8>>)>,
) -> bool {
    &&& forall|k: int|
        0 <= k < chips.len() ==> (#[trigger] chips[k]).0 < upto && has_it(w, chips[k].0 as int) && (
        *chips[k].1)@ == all
    &&& forall|j: int, k: int|
        0 <= j < k < chips.len() ==> (#[trigger] chips[j]).0 < (#[trigger] chips[k]).0
    &&& forall|chip: int| 0 <= chip < upto && #[trigger] has_it(w, chip) ==> listed(chips, chip)
}

/// The two words for a chip that has a value say the same of the chips that there are.
proof fn lemma_has_it(w: ProgramArrayWire, mesh: int)
    ensures
        forall|chip: int|
            0 <= chip < mesh ==> #[trigger] has_it(w, chip) == chips_of(w.place, mesh).contains(
                chip,
            ),
        forall|chip: int|
            0 <= chip < mesh ==> has_it(w, chip) == #[trigger] chips_of(w.place, mesh).contains(
                chip,
            ),
{
}

/// Whether chip `chip` has the value.
fn is_on(array: &ProgramArrayWire, chip: usize) -> (r: bool)
    ensures
        r == has_it(*array, chip as int),
{
    match array.place {
        ProgramPlaceWire::Whole => true,
        ProgramPlaceWire::OnChip(own) => own as usize == chip,
        ProgramPlaceWire::Cut { .. } => false,
    }
}

/// One more chip, which has all of the value or nothing.
proof fn lemma_next_chip(
    w: ProgramArrayWire,
    chip: usize,
    all: Seq<u8>,
    chips: Seq<(usize, Arc<Vec<u8>>)>,
    own: Arc<Vec<u8>>,
)
    requires
        dealt_to(w, chip as int, all, chips),
        (*own)@ == all,
    ensures
        has_it(w, chip as int) ==> dealt_to(w, chip + 1, all, chips.push((chip, own))),
        !has_it(w, chip as int) ==> dealt_to(w, chip + 1, all, chips),
{
    reveal(dealt_to);
    reveal(listed);
    if has_it(w, chip as int) {
        let more = chips.push((chip, own));
        assert forall|c: int| 0 <= c < chip + 1 && #[trigger] has_it(w, c) implies listed(
            more,
            c,
        ) by {
            if c == chip {
                assert(more[chips.len() as int].0 == c);
            } else {
                assert(listed(chips, c));
                let k = choose|k: int| 0 <= k < chips.len() && (#[trigger] chips[k]).0 == c;
                assert(more[k].0 == c);
            }
        }
    }
}

/// The value `all` for each chip that has it, all in the same memory.
pub(super) fn deal(array: &ProgramArrayWire, mesh: usize, all: Vec<u8>) -> (r: Vec<
    (usize, Arc<Vec<u8>>),
>)
    ensures
        dealt_whole(*array, mesh as int, all@, r@),
{
    let ghost value = all@;
    let all = Arc::new(all);
    let mut dealt: Vec<(usize, Arc<Vec<u8>>)> = Vec::new();
    let mut chip: usize = 0;
    proof {
        reveal(dealt_to);
    }
    while chip < mesh
        invariant
            chip <= mesh,
            (*all)@ == value,
            dealt_to(*array, chip as int, value, dealt@),
        decreases mesh - chip,
    {
        proof {
            lemma_next_chip(*array, chip, value, dealt@, all);
        }
        if is_on(array, chip) {
            dealt.push((chip, Arc::clone(&all)));
        }
        chip += 1;
    }
    proof {
        lemma_has_it(*array, mesh as int);
        reveal(dealt_whole);
    }
    dealt
}

/// The first chip that has the value, all of it. `None` of a value that is cut: no chip has that.
pub(super) fn reader(array: &ProgramArrayWire, mesh: usize) -> (r: Option<usize>)
    ensures
        r matches Some(chip) ==> chip < mesh && chips_of(array.place, mesh as int).contains(
            chip as int,
        ),
{
    let chip = match array.place {
        ProgramPlaceWire::Whole => 0,
        ProgramPlaceWire::OnChip(own) => own as usize,
        ProgramPlaceWire::Cut { .. } => return None,
    };
    if chip < mesh {
        Some(chip)
    } else {
        None
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::lies::{refusal, type_on};
    use super::*;
    use coral_plan_schema::program::ElementWire;

    fn array(shape: &[u64], place: ProgramPlaceWire) -> ProgramArrayWire {
        ProgramArrayWire {
            element: ElementWire::Bf16,
            shape: shape.to_vec(),
            place,
        }
    }

    const CUT: ProgramPlaceWire = ProgramPlaceWire::Cut { axis: 0, parts: 2 };

    #[test]
    fn whole_values_share_one_memory_and_one_chip_has_its_own() {
        let whole = deal(&array(&[3], ProgramPlaceWire::Whole), 8, vec![7; 6]);
        assert_eq!(whole.len(), 8);
        assert!(whole.iter().all(|(_, own)| Arc::ptr_eq(own, &whole[0].1)));
        let of = array(&[3], ProgramPlaceWire::OnChip(5));
        let one = deal(&of, 8, vec![7; 6]);
        assert_eq!(one.iter().map(|(c, _)| *c).collect::<Vec<_>>(), [5]);
        assert_eq!(type_on(&of, 4), None);
        assert_eq!(deal(&array(&[4], CUT), 2, vec![7; 8]), []);
    }

    #[test]
    fn a_whole_value_is_read_from_the_first_chip_that_has_it_and_a_cut_one_from_none() {
        let first = |place, mesh| reader(&array(&[4], place), mesh);
        assert_eq!(first(ProgramPlaceWire::Whole, 8), Some(0));
        assert_eq!(first(ProgramPlaceWire::OnChip(5), 8), Some(5));
        assert_eq!(first(ProgramPlaceWire::OnChip(5), 4), None);
        assert_eq!(first(CUT, 4), None);
    }

    #[test]
    fn a_value_that_cannot_lie_there_is_refused_by_its_reason() {
        let cases = [
            (array(&[0, 2], ProgramPlaceWire::Whole), "no bytes"),
            (array(&[u64::MAX], ProgramPlaceWire::Whole), "does not fit"),
            (
                array(&[4], ProgramPlaceWire::OnChip(4)),
                "an array on chip 4",
            ),
            (array(&[4], CUT), "cut over the chips"),
        ];
        for (of, why) in cases {
            let said = refusal(&of, 4).expect("a refusal").to_string();
            assert!(said.contains(why), "{said}");
        }
    }
}
