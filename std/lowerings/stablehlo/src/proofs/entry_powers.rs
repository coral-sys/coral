//! **A port whose bytes name powers of two, over the first entries of a request**
//! (`lemma_powers_shown`): what it shows is what the program's array of bytes names at the same
//! places. Where the numbers are the bits of a float, [`super::entries_shown`] says it; the layout
//! is the same, and only how a byte is a number is another: the scales of DeepSeek-V4's entries
//! are bytes, and `2^(byte - 127)` is what each stands for.
#[cfg(verus_keep_ghost)]
use super::{
    array_places::*,
    compose::*,
    entries_shown::*,
    first_entries::*,
    last_rows::{in_line, lemma_line_inside, lemma_on_its_page},
    lists::*,
    pages_shown::*,
    paged_port::{power_known, word_of, RequestOf},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*,
    num::*,
    ops::*,
    readings::{reads_by, CellReading},
    unit::*,
    wire::*,
    RunStart,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Scalar};
use vstd::prelude::*;

verus! {

/// **The first `many` entries of a row's request**, the run's bytes of each as the powers that they
/// name.
pub(crate) open spec fn powers_list(
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    who: RequestOf,
    many: FirstRow,
) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        {
            let all = entries_of(
                ((v.array)(w), x.wide),
                ((v.lists)(w), t.page, c),
                who(w, i),
                (0, many(w, i)),
            );
            Seq::new(
                all.len(),
                |j: int| numbers_at(x.many, |e: int| power_known(all[j].get(x.first + e))),
            )
        }
}

/// A byte that the contract reads as a number names that power of two.
proof fn lemma_power_read(u: Lowered, (r, n): (ProgramLaunch, int), (a, codec): (ArrayIn, CodecId))
    requires
        a.element is U8 && reads_by(u.rd, codec, CellReading::Power),
        element_bytes(r.m0, a.begins(r.args), a.element, n) matches Some(b) && (u.rd.codecs.decode)(
            codec,
            0,
            seq![b],
        ) is Finite,
    ensures
        power_known(number_in(a, u, r, n)) == HloNum::Real(
            (u.rd.codecs.decode)(
                codec,
                0,
                seq![element_bytes(r.m0, a.begins(r.args), a.element, n)->0],
            )->Finite_0,
        ),
{
    let b = element_bytes(r.m0, a.begins(r.args), a.element, n)->0;
    let (bytes, own) = (seq![b], CellReading::Power);
    assert(b.len() == width(a.element));
    assert(own.cells() =~= seq![Element::U8]);
    let xs = Seq::new(1, |k: int| element_of(u.rd, own.cells()[k], bytes[k]));
    assert((u.rd.codecs.decode)(codec, 0, bytes) == own.number(xs)) by {
        reveal(reads_by);
        assert forall|k: int| 0 <= k < bytes.len() implies (#[trigger] bytes[k]).len() == width(
            own.cells()[k],
        ) by {}
    }
    assert(xs[0] == element_of(u.rd, Element::U8, b));
}

/// What a list has to be for a layout: of each item so many members as the port shows, and of each
/// the powers that the array's bytes name at the places of the layout.
#[verifier::opaque]
pub(crate) open spec fn lists_the_powers(
    u: Lowered,
    (s, a): (PagesShown, ArrayIn),
    who: RequestOf,
    (l, c): (ListMeaning, int),
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let (w, q) = (u.start(r), who(u.start(r), i));
            &&& l(w, c, i).len() == s.many(r.m0, r.args, i, q)
            &&& forall|j: int|
                0 <= j < l(w, c, i).len() ==> (#[trigger] l(w, c, i)[j]).len() == s.dim
            &&& forall|j: int, e: int|
                0 <= j < l(w, c, i).len() && 0 <= e < s.dim ==> #[trigger] l(w, c, i)[j].get(e)
                    == power_known(
                    number_in(
                        a,
                        u,
                        r,
                        (s.place)(r.m0, r.args, (q, (s.from)(r.m0, r.args, i, q) + j, e)),
                    ),
                )
        }
}

/// One item's list.
proof fn lemma_item_powers(
    u: Lowered,
    p: nat,
    (s, a): (PagesShown, ArrayIn),
    who: RequestOf,
    (l, c): (ListMeaning, int),
    (r, i): (ProgramLaunch, int),
    of: Element,
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && shows_pages(u.k.inputs[p as int], s),
        a == read_as(s, Element::U8) && s.width == width(Element::U8) && float_format(of),
        reads_by(u.rd, s.codec, CellReading::Power),
        rows_are(u, s, who) && lists_the_powers(u, (s, a), who, (l, c)),
        u.happened(r) && u.item(r, i),
    ensures
        is_list(of, l(u.start(r), c, i)),
        item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0[p as int] == list_of(
            l(u.start(r), c, i),
        ),
{
    let (w, m, args, port, cx) = (u.start(r), r.m0, r.args, u.k.inputs[p as int], u.sem.codecs);
    let (q, mine) = (who(w, i), l(w, c, i));
    reveal(rows_are);
    reveal(lists_the_powers);
    let shown = port_tensors(cx, m, args, port, i);
    assert(shown is Some);
    assert(member_count(m, args, port, i) == s.many(m, args, i, q) && forall|j: int| #[trigger]
        member_len(args, port.view, i, j) == s.dim) by {
        reveal(shows_pages);
    }
    assert(shown->0.len() == mine.len());
    assert forall|j: int| 0 <= j < mine.len() implies (#[trigger] shown->0[j]).len() == s.dim by {
        assert(member_tensor(cx, m, args, port, i, j) is Some);
    }
    assert forall|j: int, e: int|
        0 <= j < mine.len() && 0 <= e < s.dim implies #[trigger] mine[j].get(e) == HloNum::Real(
        shown->0[j][e],
    ) by {
        lemma_number_read(u.rd, (m, args), port, (s, Element::U8), (i, q), (j, e));
        assert(member_tensor(cx, m, args, port, i, j) is Some);
        assert(elem_at(cx, m, args, port, i, j, e) matches Some(Scalar::Finite(_)));
        let n = (s.place)(m, args, (q, (s.from)(m, args, i, q) + j, e));
        lemma_power_read(u, (r, n), (a, s.codec));
    }
    assert(is_list(of, mine)) by {
        reveal(is_list);
    }
    assert forall|j: int| 0 <= j < mine.len() implies list_of(mine)[j] == shown->0[j] by {
        reveal(list_of);
        assert(mine[j].len() == s.dim);
        assert forall|e: int| 0 <= e < s.dim implies list_of(mine)[j][e] == shown->0[j][e] by {
            assert(mine[j].get(e) == HloNum::Real(shown->0[j][e]));
        }
        assert(list_of(mine)[j] =~= shown->0[j]);
    }
    assert(list_of(mine) =~= shown->0) by {
        reveal(list_of);
    }
}

/// **The port's members are the powers that the program's bytes name** (`port_lists`).
pub(crate) proof fn lemma_powers_shown(
    u: Lowered,
    p: nat,
    (s, a): (PagesShown, ArrayIn),
    who: RequestOf,
    (l, c): (ListMeaning, int),
    of: Element,
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && shows_pages(u.k.inputs[p as int], s),
        a == read_as(s, Element::U8) && s.width == width(Element::U8) && float_format(of),
        reads_by(u.rd, s.codec, CellReading::Power),
        rows_are(u, s, who) && lists_the_powers(u, (s, a), who, (l, c)),
    ensures
        u.port_lists(p as int, c, of, l),
{
    reveal(Lowered::port_lists);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let mine = l(u.start(r), c, i);
        is_list(of, mine) && item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0[p as int]
            == list_of(mine)
    } by {
        lemma_item_powers(u, p, (s, a), who, (l, c), (r, i), of);
    }
}

/// A byte of entry `j` of a row's list stands at the place of the layout.
pub(crate) proof fn lemma_power_placed(
    u: Lowered,
    (t, x, codec): (EntryTables, EntryRun, CodecId),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    (who, many): (RequestOf, FirstRow),
    (r, i, j, e): (ProgramLaunch, int, int, int),
)
    requires
        holds_entries(u, (t, x), v, c, (shape, rows)) && entries_fit((t, x), shape),
        rows_are(u, t.shown(x, codec), who) && u.happened(r) && u.item(r, i) && 0 <= i < rows,
        0 <= j < many(u.start(r), i) <= word_of(t.closed, r.m0, r.args, i) && 0 <= e < x.many,
    ensures
        powers_list((t, x), v, who, many)(u.start(r), c, i)[j].get(e) == power_known(
            number_in(
                x.array,
                u,
                r,
                x.place(t.page_of(r.m0, r.args, who(u.start(r), i), j) * t.page + j % t.page, e),
            ),
        ),
{
    reveal(entries_of);
    let (w, q, m, args) = (u.start(r), who(u.start(r), i), r.m0, r.args);
    lemma_row_reads(u, (t, x, codec), v, c, (shape, rows), who, (r, i));
    lemma_entry_words(u, (t, x), v, c, (shape, rows), (r, i), (q, j));
    let page = t.page_of(m, args, q, j);
    assert(0 <= page < t.pages);
    reveal(entries_fit);
    lemma_on_its_page(j, t.listed, t.page);
    lemma_line_inside(page, j % t.page, t.pages, t.page);
    let line = page * t.page + j % t.page;
    let of = ((v.lists)(w), t.page, c);
    let all = entries_of(((v.array)(w), x.wide), of, q, (0, many(w, i)));
    assert(entry_line(((v.lists)(w), c), t.page, (q, 0 + j)) == line);
    assert(0 <= x.first + e < x.wide) by {
        reveal(run_fits);
    }
    assert(all[j].get(x.first + e) == ((v.array)(w).at)(
        c,
        in_line(shape, x.wide, line, x.first + e),
    ));
    assert(numbers_of(v.array, u, x.array, c, shape, |i: HloIndex| flat(shape, i))) by {
        reveal(holds_entries);
    }
    lemma_run_kept(u, x, v.array, c, (shape, t.pages * t.page), r, (line, e));
}

} // verus!
