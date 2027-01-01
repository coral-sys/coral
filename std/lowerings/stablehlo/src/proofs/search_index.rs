//! **What memory has of an index is what the scores ask of it** (`lemma_index_read`): where the
//! program's arrays are the numbers of the launch's, and the launch's tables are right, the entries
//! of a row's closed blocks, as the contract lists them, lie in the program's arrays where its own
//! list names them, and read as the contract's numbers (`search_list::index_has`).
//!
//! The codes are bytes of FP8 and the scales the bits of f32 numbers, as the store of the entries
//! leaves them.
#[cfg(verus_keep_ghost)]
use super::{
    array_places::*,
    compose::*,
    entries_shown::*,
    first_entries::*,
    indices::lemma_two,
    last_rows::*,
    paged_port::*,
    rows::*,
    search_entries::*,
    search_list::*,
    store::{lemma_flat_one, lemma_patterns},
};
#[cfg(verus_keep_ghost)]
use crate::checked::read_lines::run_of_lines;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, num::*, ops::*};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

use super::{
    array_places::ArrayIn,
    entries_shown::EntryTables,
    paged_port::RequestOf,
    search_entries::{IndexArrays, IndexSizes},
};

verus! {

/// An index, as the launch and the program have it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct IndexLies {
    /// The sizes.
    pub z: IndexSizes,
    /// Rows that the program reads for.
    pub rows: u64,
    /// The tables of the launch.
    pub tables: EntryTables,
    /// The codes and the scales.
    pub arrays: (ArrayIn, ArrayIn),
    /// The program's values for them.
    pub index: IndexArrays,
    /// And for how many entries each row may read.
    pub closed: HloMeaning,
    /// Each row's text, by the program's starts.
    pub who: RequestOf,
}

impl IndexLies {
    /// The run of codes that an entry has.
    pub(crate) open spec fn codes(self) -> EntryRun {
        EntryRun {
            array: self.arrays.0,
            of: Element::F8E4M3Fn,
            wide: self.z.width as int,
            first: 0,
            many: self.z.width as nat,
        }
    }

    /// Its one scale.
    pub(crate) open spec fn scales(self) -> EntryRun {
        EntryRun { array: self.arrays.1, of: Element::F32, wide: 1, first: 0, many: 1 }
    }

    /// The program's arrays for the codes, and for the scales.
    pub(crate) open spec fn values(self, codes: bool) -> EntryValues {
        EntryValues {
            array: if codes {
                self.index.codes
            } else {
                self.index.scales
            },
            lists: self.index.lists,
            closed: self.closed,
        }
    }

    /// The codes that the contract lists.
    pub(crate) open spec fn listed_codes(self) -> ListMeaning {
        entries_list((self.tables, self.codes()), self.values(true), self.who)
    }

    /// The scales that it lists.
    pub(crate) open spec fn listed_scales(self) -> ListMeaning {
        entries_list((self.tables, self.scales()), self.values(false), self.who)
    }

    /// The sizes are the tables', and the types those that the texts read.
    pub(crate) open spec fn fits(self) -> bool {
        let (z, t) = (self.z, self.tables);
        &&& z.fit() && 0 < z.texts && t.requests == z.texts && t.listed == z.pages * z.parts
        &&& t.pages == z.stored && t.page == z.each
        &&& t.table.element is I32 && t.closed.element is I32 && t.starts.element is I32
        &&& self.index.kept == (Element::U8, Element::U32) && self.arrays.0.element is U8
            && self.arrays.1.element is U32
    }

    /// The program's arrays are the launch's, on chip `c`.
    pub(crate) open spec fn lies(self, u: Lowered, c: int) -> bool {
        let (z, t) = (self.z, self.tables);
        &&& holds_entries(
            u,
            (t, self.codes()),
            self.values(true),
            c,
            (seq![z.stored, z.each, z.width], self.rows),
        )
        &&& holds_entries(
            u,
            (t, self.scales()),
            self.values(false),
            c,
            (seq![z.stored, z.each], self.rows),
        )
    }
}

/// An integer that memory has is the element of the array there. Of a type that has an integer for
/// each of its bits: a byte that is no truth value is not known to the program.
proof fn lemma_integer_there(u: Lowered, a: ArrayIn, r: ProgramLaunch, n: int)
    requires
        a.element is I32,
        element_bytes(r.m0, a.begins(r.args), a.element, n) is Some,
    ensures
        number_in(a, u, r, n) == HloNum::Int(word_of(a, r.m0, r.args, n)),
{
    lemma_patterns(a.element, element_bytes(r.m0, a.begins(r.args), a.element, n)->0);
}

/// The sizes are as the lists' lemmas ask them.
pub(crate) proof fn lemma_index_fits(x: IndexLies)
    requires
        x.fits(),
    ensures
        entries_fit((x.tables, x.codes()), seq![x.z.stored, x.z.each, x.z.width]),
        entries_fit((x.tables, x.scales()), seq![x.z.stored, x.z.each]),
{
    let z = x.z;
    reveal_with_fuel(volume, 4);
    let (two, three) = (seq![z.stored, z.each], seq![z.stored, z.each, z.width]);
    assert(three.drop_last() =~= two && two.drop_last() =~= seq![z.stored]);
    assert(seq![z.stored].drop_last() =~= Seq::<u64>::empty());
    lemma_mul_basics(z.stored as int);
    lemma_mul_basics(z.stored * z.each);
    vstd::arithmetic::mul::lemma_mul_nonnegative(z.pages as int, z.parts as int);
    reveal(entries_fit);
    reveal(run_fits);
}

/// The page that the row's list names for entry `e`, as the program and as memory has it.
proof fn lemma_page_there(u: Lowered, x: IndexLies, c: int, (r, i): (ProgramLaunch, int), e: int)
    requires
        x.fits() && x.lies(u, c) && u.happened(r) && x.tables.sound(r.m0, r.args),
        x.tables.has_row(r.m0, r.args, i, (x.who)(u.start(r), i)),
        0 <= e < x.z.pages * x.z.parts * x.z.each,
    ensures
        ({
            let (w, q) = (u.start(r), (x.who)(u.start(r), i));
            let page = told_at((x.index.lists)(w), c, (q, e / x.z.each as int));
            page is Int && 0 <= page->Int_0 < x.z.stored
        }),
{
    let (t, w, q) = (x.tables, u.start(r), (x.who)(u.start(r), i));
    let (z, p) = (x.z, e / x.z.each as int);
    lemma_on_its_page(e, z.pages * z.parts, z.each as int);
    let lists = seq![t.requests as u64, t.listed as u64];
    lemma_flat_small(lists[0], lists[1], q, p);
    assert(t.names_page(r.m0, r.args, q, p)) by {
        reveal(EntryTables::sound);
    }
    let n = q * t.listed + p;
    lemma_integer_there(u, t.table, r, n);
    assert(told_at((x.index.lists)(w), c, (q, p)) == number_in(t.table, u, r, n)) by {
        let at = |i: HloIndex| flat(lists, i);
        assert(inside(lists, seq![q, p])) by {
            reveal(inside);
        }
        assert(numbers_of(x.index.lists, u, t.table, c, lists, at)) by {
            reveal(holds_entries);
        }
        assert(at(seq![q, p]) == n);
        reveal(numbers_of);
    }
}

/// Where a line of two or of three numbers lies.
proof fn lemma_line_places(z: IndexSizes, page: int, e: int, k: int)
    requires
        z.fit() && 0 <= page < z.stored && 0 <= e && 0 <= k < z.width,
    ensures
        ({
            let (line, at) = (e % z.each as int, page * z.each + e % z.each as int);
            &&& 0 <= line < z.each
            &&& in_line(seq![z.stored, z.each, z.width], z.width as int, at, k) == seq![
                page,
                line,
                k,
            ]
            &&& in_line(seq![z.stored, z.each], 1, at, 0) == seq![page, line]
        }),
{
    let (line, at) = (e % z.each as int, page * z.each + e % z.each as int);
    vstd::arithmetic::div_mod::lemma_mod_bound(e, z.each as int);
    let (three, i) = (seq![z.stored, z.each, z.width], seq![page, line, k]);
    lemma_flat_three(three, i);
    assert(inside(three, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < 3 implies 0 <= #[trigger] i[d] < three[d] by {
            assert(d == 0 || d == 1 || d == 2);
        }
    }
    lemma_place_of(three, i);
    lemma_two(z.stored, z.each, page, line);
    lemma_mul_basics(at);
}

/// **The index has the closed entries of the row's text**, as the contract lists them, and the
/// program knows how many they are.
pub(crate) proof fn lemma_index_read(u: Lowered, x: IndexLies, c: int, (r, i): (ProgramLaunch, int))
    requires
        x.fits() && x.lies(u, c) && u.happened(r) && x.tables.sound(r.m0, r.args),
        x.tables.has_row(r.m0, r.args, i, (x.who)(u.start(r), i)) && 0 <= i < x.rows,
    ensures
        ({
            let (w, q) = (u.start(r), (x.who)(u.start(r), i));
            let (codes, scales) = ((x.listed_codes())(w, c, i), (x.listed_scales())(w, c, i));
            let of = (Element::F8E4M3Fn, Element::F32);
            &&& index_has(x.z, x.index, (w, c), q, ClosedEntries { codes, scales, of })
            &&& index_at((x.closed)(w), c, i) == HloNum::Int(codes.len() as int)
        }),
{
    reveal(entries_list);
    reveal(entries_of);
    let (t, z, w, q) = (x.tables, x.z, u.start(r), (x.who)(u.start(r), i));
    let (codes, scales) = ((x.listed_codes())(w, c, i), (x.listed_scales())(w, c, i));
    let given = ClosedEntries { codes, scales, of: (Element::F8E4M3Fn, Element::F32) };
    let n = word_of(t.closed, r.m0, r.args, i);
    assert(index_at((x.closed)(w), c, i) == HloNum::Int(n) && 0 <= n <= z.pages * z.parts * z.each)
        by {
        reveal(EntryTables::sound);
        assert(t.has_row(r.m0, r.args, i, q));
        lemma_integer_there(u, t.closed, r, i);
        lemma_flat_one(x.rows, i);
        assert(inside(seq![x.rows], seq![i])) by {
            reveal(inside);
        }
        reveal(holds_entries);
        reveal(numbers_of);
    }
    assert(codes.len() == n && scales.len() == n);
    assert((x.index.codes)(w).ty.shape == seq![z.stored, z.each, z.width] && (x.index.scales)(
        w,
    ).ty.shape == seq![z.stored, z.each]) by {
        reveal(holds_entries);
        reveal(numbers_of);
    }
    assert forall|e: int| 0 <= e < codes.len() implies #[trigger] entry_kept(
        z,
        x.index,
        (w, c),
        q,
        given,
        e,
    ) by {
        lemma_page_there(u, x, c, (r, i), e);
        let page = told_at((x.index.lists)(w), c, (q, e / z.each as int))->Int_0;
        let line = e % z.each as int;
        let (of_codes, of_scales) = ((x.index.codes)(w), (x.index.scales)(w));
        assert forall|k: int| 0 <= k < z.width implies codes[e].get(k) == rebitten(
            w.decode,
            #[trigger] number_at(of_codes, c, (page, line), k),
            Element::U8,
            Element::F8E4M3Fn,
        ) by {
            lemma_line_places(z, page, e, k);
        }
        if 0 < z.width {
            lemma_line_places(z, page, e, 0);
        } else {
            lemma_line_places(IndexSizes { width: 1, ..z }, page, e, 0);
        }
        assert(scales[e].get(0) == rebitten(
            w.decode,
            told_at(of_scales, c, (page, line)),
            Element::U32,
            Element::F32,
        ));
        reveal(converted);
    }
    reveal(index_has);
}

} // verus!
