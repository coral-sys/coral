//! Rows that name pages by a list of numbers. Page 0 belongs to no request: a padding row names it,
//! so what such a row writes harms nobody.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The page of each row: rows 0 and 1 are live, on pages 1 and 3; rows 2 and 3 are padding. Page 2
/// is another request's.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn page_list() -> Seq<u8> {
    seq![1u8, 3, 0, 0]
}

/// The page number of the row that a point names, as a word of buffer 2.
pub(crate) open spec fn page_word() -> Word {
    Word {
        buffer: BufferId(2),
        index: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        kind: WordKind::U8,
    }
}

/// The two bytes of the page of the row that a point names.
pub(crate) open spec fn page_cell() -> Cell {
    Cell {
        buffer: BufferId(0),
        offset: Affine { linear: linear(0), words: seq![(2int, page_word())] },
        dtype: DType { width: 2 },
    }
}

/// Each of the four rows writes its page.
pub(crate) open spec fn each_rows_page() -> View {
    View { rank: 1, bounds: seq![linear(4)], ..at_origin(Seq::empty(), seq![page_cell()]) }
}

/// Program 5's event: each row writes the page that the list names for it.
pub(crate) open spec fn writes_named_pages() -> AtomicEvent {
    event(5, 3, seq![read(0, 0, 8), read(2, 0, 4)], seq![each_rows_page()])
}

/// The list of pages lies on the device beside the kept table.
pub(crate) open spec fn before() -> Seq<Laid> {
    seq![kept(), array(1024, page_list())]
}

/// Row `i`'s cell starts at its page.
proof fn lemma_row(i: int)
    requires
        0 <= i < 4,
    ensures
        cell_addr(mem_of(before()), places(), seq![i], page_cell()) == Some(
            byte(2 * page_list()[i]),
        ),
{
    let (m, a, pt) = (mem_of(before()), places(), seq![i]);
    let at = byte(1024 + i);
    lemma_two_arrays(kept(), array(1024, page_list()), at);
    assert(covers(array(1024, page_list()), at));
    assert(m.bytes.contains_key(at) && m.bytes[at] == page_list()[i]);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    assert(word_addr(a, pt, page_word()) == Some(at));
    assert(addr_plus(at, 0) == at);
    assert(read_bytes(m, at, 1) is Some);
    assert(word_value(m, a, pt, page_word()) == Some(page_list()[i] as int));
}

/// **The rows write pages 1, 3 and 0**, and no byte of page 2.
pub(crate) proof fn lemma_named_pages(x: Addr)
    ensures
        views_write_bytes(mem_of(before()), places(), writes_named_pages().writes).contains(x)
            <==> x.device == chip() && 0 <= x.offset < 8 && !(4 <= x.offset < 6),
{
    let (m, a, v) = (mem_of(before()), places(), each_rows_page());
    lemma_one_write(m, a, v);
    lemma_row(0);
    lemma_row(1);
    lemma_row(2);
    lemma_row(3);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    let named = x.device == chip() && 0 <= x.offset < 8 && !(4 <= x.offset < 6);
    if view_write_bytes(m, a, v).contains(x) {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, a, v, pt) && cells_bytes(m, a, pt, v.write_units).contains(x);
        assert(eval_linear(a, pt, v.bounds[0]) == Some(4int));
        assert(pt =~= seq![pt[0]]);
        assert(pt[0] == 0 || pt[0] == 1 || pt[0] == 2 || pt[0] == 3);
    }
    if named {
        let i = if x.offset < 2 {
            2int
        } else if x.offset < 4 {
            0int
        } else {
            1int
        };
        let pt = seq![i];
        assert(eval_linear(a, pt, v.bounds[0]) == Some(4int));
        assert(point_ok(m, a, v, pt));
        assert(cell_bytes(m, a, pt, v.write_units[0]).contains(x));
        assert(cells_bytes(m, a, pt, v.write_units).contains(x));
    }
}

/// The live rows wrote pages 1 and 3, and the padding rows page `padding`.
pub(crate) open spec fn padding_wrote(padding: nat) -> ProgramRun {
    let bytes = seq![10u8, 11, 92, 93, 14, 15, 96, 97].update(2 * padding as int, 77);
    gave(before(), in_place(array(0, bytes), 0))
}

/// **A padding row that writes a live page** is refused by `program_ok`: no row of the list names
/// that page. A padding row that writes page 0 is taken.
pub(crate) proof fn padding_on_a_live_page_is_refused()
    ensures
        !program_ok(writes_named_pages(), places(), padding_wrote(2)),
        handed_over(padding_wrote(0)),
        program_ok(writes_named_pages(), places(), padding_wrote(0)),
{
    let (bad, good) = (padding_wrote(2), padding_wrote(0));
    let writes = views_write_bytes(mem_of(before()), places(), writes_named_pages().writes);
    lemma_program(writes_named_pages(), before(), bad.gives[0]);
    lemma_program(writes_named_pages(), before(), good.gives[0]);
    reveal(result_keeps);
    lemma_named_pages(byte(4));
    assert(covers(bad.gives[0].array, byte(4)) && byte_at(bad.gives[0].array, byte(4)) == 77);
    assert(!result_keeps(before(), bad.gives[0], writes));
    assert forall|x: Addr| #[trigger]
        covers(good.gives[0].array, x) && !writes.contains(x) implies byte_at(
        good.gives[0].array,
        x,
    ) == byte_at(before()[0], x) by {
        lemma_named_pages(x);
    }
    assert(result_keeps(before(), good.gives[0], writes));
    assert forall|x: Addr| covers(good.before[0], x) implies #[trigger] newest(good.before, x)
        == Some(0int) by {
        lemma_two_arrays(kept(), array(1024, page_list()), x);
    }
    lemma_in_place(before(), good.gives[0].array, 0);
}

} // verus!
