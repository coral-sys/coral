//! **A buffer that is dealt to the chips** (`dealt`): its arrays lie end to end, one on each chip,
//! in the chips' order and of one length. So lies a pool whose pages each chip has a run of.
use crate::bytes::length_of;
#[cfg(verus_keep_ghost)]
use crate::chips::read_by;
use crate::chips::is_read_by;
use crate::copies::is_slot_in;
#[cfg(verus_keep_ghost)]
use crate::copies::slot_in;
#[cfg(verus_keep_ghost)]
use crate::data::kind_of;
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::size_of;
use coral_plan_analysis::box_ranges::*;
use coral_plan_ir::data::*;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramWire};
use vstd::prelude::*;

verus! {

/// **Part `k` of buffer `b` is an array of chip `k`.** It begins where the part before it ends, the
/// first one at the buffer's first byte, and is as long as the first. `at` says which argument each
/// part is and where it lies.
#[verifier::opaque]
pub open spec fn part_right(
    w: ProgramWire,
    l: LaunchData,
    b: u64,
    at: Seq<(usize, ArrayPlace)>,
    k: int,
) -> bool {
    let (i, p) = at[k];
    &&& i < w.takes@.len() && w.takes@[i as int].array.place == ProgramPlaceWire::OnChip(k as u32)
    &&& slot_in(l, w.takes@[i as int].slot as int, b)
    &&& points_to(l, w.takes@[i as int].slot as int, p) && p.buffer == b
    &&& p.len == size_of(kind_of(w.takes@[i as int].array)) && p.len == at[0].1.len && 0 < p.len
    &&& p.from == if k == 0 {
        0
    } else {
        at[k - 1].1.from + at[k - 1].1.len
    }
}

/// Argument `i` is one of the parts.
#[verifier::opaque]
pub open spec fn is_part(at: Seq<(usize, ArrayPlace)>, i: int) -> bool {
    exists|k: int| 0 <= k < at.len() && (#[trigger] at[k]).0 == i
}

/// **A part of `len` bytes is a whole number of the pages in which cell `c` finds its numbers.** A
/// page is what the contract multiplies the word of a table by, so no size stands here a second
/// time. A cell that goes by no word names no page, and its buffer is no pool of them.
#[verifier::opaque]
pub open spec fn whole_pages(c: CellData, len: int) -> bool {
    &&& 0 < c.offset.words@.len()
    &&& forall|x: int|
        0 <= x < c.offset.words@.len() ==> 0 < (#[trigger] c.offset.words@[x]).0 && len
            % c.offset.words@[x].0 as int == 0
}

/// **Every number of view `v` lies in the page that its table's word names**: one word stands in
/// its place, and the rest of the place, with the number's own bytes, lies from the page's first
/// byte to its last, at every point of the view and for all the plan's numbers. So page `p` of the
/// table is the bytes from `p` pages on, and a part that is whole pages cuts none of them in two.
#[verifier::opaque]
pub open spec fn rows_paged(f: FrameData, v: ViewData) -> bool {
    forall|j: int|
        0 <= j < v.cells@.len() ==> (#[trigger] v.cells@[j]).offset.words@.len() == 1 && lies_in(
            f,
            linears_den(v.bounds@),
            v.cells@[j],
            v.cells@[j].offset.words@[0].0 as int,
        )
}

/// **View `v` takes its numbers from buffer `b` alone, whose parts are `at`**, one for each chip
/// and each a whole number of pages, in one of which each number lies; no other array of that
/// buffer is taken, and every word that says which numbers they are lies on all chips.
#[verifier::opaque]
pub open spec fn dealt_as(
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    v: ViewData,
    b: u64,
    at: Seq<(usize, ArrayPlace)>,
) -> bool {
    &&& 0 < v.cells@.len() && forall|j: int|
        0 <= j < v.cells@.len() ==> (#[trigger] v.cells@[j]).buffer.0 == b
    &&& at.len() == w.mesh && forall|k: int|
        0 <= k < at.len() ==> #[trigger] part_right(w, l, b, at, k)
    &&& 0 < at.len() && forall|j: int|
        0 <= j < v.cells@.len() ==> whole_pages(#[trigger] v.cells@[j], at[0].1.len as int)
    &&& rows_paged(f, v)
    &&& forall|i: int|
        0 <= i < w.takes@.len() && read_by(l, (#[trigger] w.takes@[i]).slot as int, v) ==> {
            if slot_in(l, w.takes@[i].slot as int, b) {
                is_part(at, i)
            } else {
                w.takes@[i].array.place is Whole
            }
        }
}

/// **The numbers of view `v` lie in a buffer that is dealt to the chips** (`dealt_as`).
#[verifier::opaque]
pub open spec fn dealt(f: FrameData, w: ProgramWire, l: LaunchData, v: ViewData) -> bool {
    exists|b: u64, at: Seq<(usize, ArrayPlace)>| #[trigger] dealt_as(f, w, l, v, b, at)
}

/// The array of chip `k` that begins at byte `from` of buffer `b`. `None`: it takes none.
fn find_part(w: &ProgramWire, l: &LaunchData, b: u64, k: u32, from: i128) -> (r: Option<
    (usize, ArrayPlace),
>)
    ensures
        r matches Some((i, p)) ==> {
            &&& i < w.takes@.len() && w.takes@[i as int].array.place == ProgramPlaceWire::OnChip(k)
            &&& slot_in(*l, w.takes@[i as int].slot as int, b)
            &&& points_to(*l, w.takes@[i as int].slot as int, p) && p.buffer == b
            &&& p.len == size_of(kind_of(w.takes@[i as int].array)) && 0 < p.len && p.from == from
        },
{
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
        decreases w.takes@.len() - i,
    {
        let t = &w.takes[i];
        let here = match t.array.place {
            ProgramPlaceWire::OnChip(chip) => chip == k,
            _ => false,
        };
        if here && is_slot_in(l, t.slot, b) {
            if let Some(len) = length_of(&t.array) {
                if let Some(p) = find_place(l, t.slot, len) {
                    if p.buffer == b && 0 < p.len && p.from as i128 == from {
                        return Some((i, p));
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// The parts of buffer `b`, one for each chip. `None`: a chip has none that lies right.
fn find_parts(w: &ProgramWire, l: &LaunchData, b: u64) -> (r: Option<Vec<(usize, ArrayPlace)>>)
    ensures
        r matches Some(at) ==> at@.len() == w.mesh && forall|k: int|
            0 <= k < at@.len() ==> #[trigger] part_right(*w, *l, b, at@, k),
{
    let mut at: Vec<(usize, ArrayPlace)> = Vec::new();
    let mut from: i128 = 0;
    let mut k: u32 = 0;
    while k < w.mesh
        invariant
            k == at@.len() && k <= w.mesh,
            from == if k == 0 {
                0
            } else {
                at@[k - 1].1.from + at@[k - 1].1.len
            },
            forall|j: int| 0 <= j < k ==> #[trigger] part_right(*w, *l, b, at@, j),
        decreases w.mesh - k,
    {
        let (i, p) = find_part(w, l, b, k, from)?;
        if k > 0 && p.len != at[0].1.len {
            return None;
        }
        from = p.from as i128 + p.len as i128;
        let ghost was = at@;
        at.push((i, p));
        proof {
            reveal(part_right);
            assert forall|j: int| 0 <= j <= k implies #[trigger] part_right(*w, *l, b, at@, j) by {
                assert(at@[0].1 == if k == 0 {
                    p
                } else {
                    was[0].1
                });
                if j < k {
                    assert(part_right(*w, *l, b, was, j));
                    assert(at@[j] == was[j]);
                }
            }
        }
        k += 1;
    }
    Some(at)
}

/// `is_part`, decided.
fn is_one_of(at: &Vec<(usize, ArrayPlace)>, i: usize) -> (r: bool)
    ensures
        r == is_part(at@, i as int),
{
    proof {
        reveal(is_part);
    }
    let mut k: usize = 0;
    while k < at.len()
        invariant
            k <= at@.len(),
            forall|j: int| 0 <= j < k ==> (#[trigger] at@[j]).0 != i,
        decreases at@.len() - k,
    {
        if at[k].0 == i {
            proof {
                reveal(is_part);
                assert(at@[k as int].0 == i);
            }
            return true;
        }
        k += 1;
    }
    false
}

/// `whole_pages`, soundly.
#[allow(clippy::manual_is_multiple_of, reason = "Verus reads the remainder")]
fn has_whole_pages(c: &CellData, len: u64) -> (r: bool)
    ensures
        r ==> whole_pages(*c, len as int),
{
    if c.offset.words.is_empty() {
        return false;
    }
    let mut x: usize = 0;
    while x < c.offset.words.len()
        invariant
            x <= c.offset.words@.len(),
            forall|y: int|
                0 <= y < x ==> 0 < (#[trigger] c.offset.words@[y]).0 && len as int
                    % c.offset.words@[y].0 as int == 0,
        decreases c.offset.words@.len() - x,
    {
        let page = c.offset.words[x].0;
        if page <= 0 || len % (page as u64) != 0 {
            return false;
        }
        x += 1;
    }
    proof {
        reveal(whole_pages);
    }
    true
}

/// `rows_paged`, soundly.
pub(crate) fn has_rows_paged(f: &FrameData, v: &ViewData) -> (r: bool)
    ensures
        r ==> rows_paged(*f, *v),
{
    let mut j: usize = 0;
    while j < v.cells.len()
        invariant
            j <= v.cells@.len(),
            forall|i: int|
                0 <= i < j ==> (#[trigger] v.cells@[i]).offset.words@.len() == 1 && lies_in(
                    *f,
                    linears_den(v.bounds@),
                    v.cells@[i],
                    v.cells@[i].offset.words@[0].0 as int,
                ),
        decreases v.cells@.len() - j,
    {
        let c = &v.cells[j];
        if c.offset.words.len() != 1 || !check_cell_in_prefix(
            f,
            &v.bounds,
            c,
            c.offset.words[0].0 as i128,
        ) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(rows_paged);
    }
    true
}

/// Whether the chips have the parts of the buffer of `v`, and a page of it lies on two of them: the
/// reason of a refusal, and nothing is promised of it.
pub(crate) fn cuts_a_page(f: &FrameData, w: &ProgramWire, l: &LaunchData, v: &ViewData) -> (r:
    bool) {
    if v.cells.is_empty() || v.cells[0].offset.words.is_empty() {
        return false;
    }
    match find_parts(w, l, v.cells[0].buffer.0) {
        Some(at) => !at.is_empty() && (!has_whole_pages(&v.cells[0], at[0].1.len)
            || !has_rows_paged(f, v)),
        None => false,
    }
}

/// `dealt`, soundly. `paged` says whether the numbers of `v` lie in their pages.
pub(crate) fn is_dealt(
    f: Ghost<FrameData>,
    paged: bool,
    w: &ProgramWire,
    l: &LaunchData,
    v: &ViewData,
) -> (r: bool)
    requires
        paged ==> rows_paged(f@, *v),
    ensures
        r ==> dealt(f@, *w, *l, *v),
{
    if !paged || v.cells.is_empty() {
        return false;
    }
    let b = v.cells[0].buffer.0;
    let mut j: usize = 0;
    while j < v.cells.len()
        invariant
            j <= v.cells@.len(),
            forall|i: int| 0 <= i < j ==> (#[trigger] v.cells@[i]).buffer.0 == b,
        decreases v.cells@.len() - j,
    {
        if v.cells[j].buffer.0 != b {
            return false;
        }
        j += 1;
    }
    let Some(at) = find_parts(w, l, b) else {
        return false;
    };
    if at.is_empty() {
        return false;
    }
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len() && 0 < at@.len(),
            forall|i: int| 0 <= i < c ==> whole_pages(#[trigger] v.cells@[i], at@[0].1.len as int),
        decreases v.cells@.len() - c,
    {
        if !has_whole_pages(&v.cells[c], at[0].1.len) {
            return false;
        }
        c += 1;
    }
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|n: int|
                0 <= n < i && read_by(*l, (#[trigger] w.takes@[n]).slot as int, *v) ==> {
                    if slot_in(*l, w.takes@[n].slot as int, b) {
                        is_part(at@, n)
                    } else {
                        w.takes@[n].array.place is Whole
                    }
                },
        decreases w.takes@.len() - i,
    {
        let t = &w.takes[i];
        if is_read_by(l, t.slot, v) {
            let right = if is_slot_in(l, t.slot, b) {
                is_one_of(&at, i)
            } else {
                matches!(t.array.place, ProgramPlaceWire::Whole)
            };
            if !right {
                return false;
            }
        }
        i += 1;
    }
    proof {
        reveal(dealt);
        reveal(dealt_as);
        assert(dealt_as(f@, *w, *l, *v, b, at@));
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_ir::ids::BufferIx;
    use coral_spec::model::value::WordKindData;

    /// The pages of a pool, of `page` bytes, that a word of a table names.
    fn cell(page: i64) -> CellData {
        let number = |constant| LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        };
        let word = WordData {
            buffer: BufferIx(1),
            index: number(0),
            kind: WordKindData::I32,
        };
        CellData {
            buffer: BufferIx(0),
            offset: AffineData {
                linear: number(0),
                words: vec![(page, word)],
            },
            width: 2,
        }
    }

    /// **Of ten pages eight chips have one and a quarter each**, all of one length and end to end.
    /// Of sixteen each has two.
    #[test]
    fn ten_pages_are_not_dealt_to_eight_chips() {
        const PAGE: u64 = 64;
        let each = |pages: u64| pages * PAGE / 8;
        assert!(has_whole_pages(&cell(PAGE as i64), each(16)));
        assert!(!has_whole_pages(&cell(PAGE as i64), each(10)));
        assert!(!has_whole_pages(&cell(0), each(16)) && !has_whole_pages(&cell(-64), each(16)));
        let mut none = cell(1);
        none.offset.words.clear();
        assert!(!has_whole_pages(&none, each(16)));
    }
}
